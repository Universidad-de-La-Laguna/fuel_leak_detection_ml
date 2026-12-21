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
) -> list[TankData]:
    """Extract tank inventory data from Excel spreadsheet files.

    Reads one or more Excel files containing daily tank inventory records,
    aggregates data per tank across files, and returns the result as a list
    of tank dictionaries suitable for use with make_seq_file().

    :param station_files: List of full paths to Excel data files
    :param tank_column: Name of the column identifying tanks
    :param fuel_column: Name of the column identifying fuel types
    :param column_map: Dictionary mapping internal keys ('start', 'final', 'sales', 'theor', 'varia')
      to spreadsheet column names. Defaults to DEFAULT_COLUMN_MAP.
    :param sheet_index: Index of the sheet to read (0-based). Default is 1 (second sheet).
    :param excluded_tanks: Set of tank identifiers to exclude, or None
    :return: List of tank dictionaries with keys: start, final, sales, theor, varia
    :raises ValueError: If a file has an unsupported extension, or if conflicting
        fuel types are found for the same tank.
    """
    if column_map is None:
        column_map = DEFAULT_COLUMN_MAP
    if excluded_tanks is None:
        excluded_tanks = set()

    tanks: dict[str, TankData] = {}
    fuels: dict[str, str] = {}

    for file_name in sorted(station_files):
        ext = os.path.splitext(file_name)[1].lower()
        if ext == '.csv':
            data = pd.read_csv(file_name)
        elif ext in ('.xls', '.xlsx', '.xlsm', '.xlsb', '.odf', '.ods', '.odt'):
            data = pd.read_excel(file_name, sheet_index)
        else:
            raise ValueError(f"Unsupported file format '{ext}' for file {file_name}. Use .csv or .xlsx")

        # sorted() gives a deterministic tank order: bare set() iteration
        # depends on PYTHONHASHSEED and changes across processes.
        for tank in sorted(set(data[tank_column]), key=str):
            if str(tank) == 'nan' or tank in excluded_tanks:
                continue

            # Get fuel type of current tank
            fuel_types = set(c for t, c in zip(data[tank_column], data[fuel_column]) if t == tank)
            if len(fuel_types) > 1:
                raise ValueError(f'Conflicting fuel types {fuel_types} for tank {tank} in file {file_name}')
            fuel_type = fuel_types.pop()

            # Collect all data
            rows: TankData = {
                key: [value for t, value in zip(data[tank_column], data[col]) if t == tank]
                for key, col in column_map.items()
            }

            tank_name = str(tank)
            if tank_name in tanks:
                if fuels[tank_name] != fuel_type:
                    raise ValueError(f'Conflicting fuel types {(fuels[tank_name], fuel_type)} for tank {tank}')
                for key, value in rows.items():
                    tanks[tank_name][key].extend(value)
            else:
                tanks[tank_name] = rows
                fuels[tank_name] = fuel_type

    return list(tanks.values())
