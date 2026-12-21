"""Data loading utilities for tank inventory data.

Reads daily tank inventory records from Excel/CSV spreadsheet files and
aggregates them per tank into the dictionary format consumed by the
sequence-generation and training pipeline.
"""

from __future__ import annotations

import os

import pandas as pd

from .types import TankData

# Default column mapping from Spanish inventory spreadsheets to internal keys
DEFAULT_COLUMN_MAP: dict[str, str] = {
    'start': 'C Stock Inicial',
    'final': 'C Stock Final',
    'sales': 'Ventas',
    'theor': 'C. Stock teórico',
    'varia': 'CVariacion + Otros',
}


def get_file_data(
    station_files: list[str],
    tank_column: str = 'Tanque',
    fuel_column: str = 'Carburante',
    column_map: dict[str, str] | None = None,
    sheet_index: int = 1,
    excluded_tanks: set[str] | None = None,
    station_column: str | None = None,
    date_column: str | None = None,
    assume_same_tanks: bool = False,
) -> list[TankData]:
    """Load inventory with optional station identity and daily-date validation.

    ``station_column`` makes station/tank the identity. Without it, repeated
    tank IDs across files are rejected unless ``assume_same_tanks=True``
    explicitly asserts that the files describe the same physical tanks.
    ``date_column`` sorts records and rejects duplicate or nonconsecutive days.
    Without dates the caller must supply one correctly ordered record per day,
    with no gaps or duplicates; continuity cannot be inferred from row count.
    ``column_map`` maps start/final/sales/theor/varia to input column names.
    The returned dictionaries contain only those five daily numeric arrays.
    Missing numeric values must be imputed before sequence generation.
    """
    if column_map is None:
        column_map = DEFAULT_COLUMN_MAP
    if set(column_map) != set(DEFAULT_COLUMN_MAP):
        raise ValueError('column_map must map start, final, sales, theor and varia')
    excluded = {str(t) for t in (excluded_tanks or set())}
    frames = []
    for file_name in sorted(station_files):
        ext = os.path.splitext(file_name)[1].lower()
        if ext == '.csv':
            data = pd.read_csv(file_name)
        elif ext in ('.xls', '.xlsx', '.xlsm', '.xlsb', '.odf', '.ods', '.odt'):
            data = pd.read_excel(file_name, sheet_index)
        else:
            raise ValueError(f"Unsupported file format '{ext}'; use .csv or .xlsx")
        required = set(column_map.values()) | {tank_column, fuel_column}
        required |= {c for c in (station_column, date_column) if c is not None}
        if not required.issubset(data.columns):
            raise ValueError(f'Missing input columns: {sorted(required - set(data.columns))}')
        data = data.loc[data[tank_column].notna()].copy()
        data['_tank'] = data[tank_column].astype(str)
        data = data.loc[~data['_tank'].isin(excluded)].copy()
        if station_column and data[station_column].isna().any():
            raise ValueError('Station identity cannot be missing')
        data['_station'] = data[station_column].astype(str) if station_column else ''
        data['_source'] = file_name
        frames.append(data)
    if not frames:
        return []
    combined = pd.concat(frames, ignore_index=True)
    tanks = []
    for identity, rows in combined.groupby(['_station', '_tank'], sort=True):
        if rows[fuel_column].nunique(dropna=False) != 1 or rows[fuel_column].isna().any():
            raise ValueError(f'Conflicting fuel types or missing fuel for tank {identity}')
        if not station_column and rows['_source'].nunique() > 1 and not assume_same_tanks:
            raise ValueError('Ambiguous tank ID across files: provide station_column or assume_same_tanks=True')
        if date_column:
            dates = pd.to_datetime(rows[date_column], errors='raise')
            if dates.isna().any():
                raise ValueError('Daily dates cannot be missing')
            rows = rows.assign(_date=dates.dt.normalize()).sort_values('_date')
            if rows['_date'].duplicated().any():
                raise ValueError('Daily inventory contains duplicate dates')
            if not rows['_date'].diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
                raise ValueError('Daily inventory must contain consecutive dates; split discontinuous periods')
        tanks.append({key: pd.to_numeric(rows[col], errors='raise').tolist()
                      for key, col in column_map.items()})
    return tanks
