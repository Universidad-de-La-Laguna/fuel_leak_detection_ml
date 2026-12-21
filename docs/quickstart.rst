Quick Start
===========

Installation
------------

From source::

    git clone https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml.git
    cd fuel_leak_detection_ml
    pip install .

From PyPI (upcoming)::

    pip install fuel-leak-detection-ml


Basic Usage
-----------

1. Prepare tank data
^^^^^^^^^^^^^^^^^^^^

Each tank is a dictionary with daily inventory values::

    tank = {
        'start': [15000.0, 14800.0, ...],   # Opening stock (litres)
        'final': [14800.0, 14600.0, ...],   # Closing stock (litres)
        'sales': [200.0, 200.0, ...],       # Daily sales (litres)
        'theor': [14800.0, 14600.0, ...],   # Theoretical stock (litres)
        'varia': [-0.5, 0.3, ...],          # Variation: final - theoretical
    }
    tanks = [tank]

Or load from Excel/CSV files::

    from fuel_leak_detection_ml import get_file_data

    tanks = get_file_data(['station_data.xlsx'])

2. Generate sequences
^^^^^^^^^^^^^^^^^^^^^

::

    from fuel_leak_detection_ml import make_seq_file

    make_seq_file(tanks, 'sequences.pkl', random_state=42)

3. Train models
^^^^^^^^^^^^^^^

::

    from fuel_leak_detection_ml import train_test_splits, train_test_models, model_data

    splits = train_test_splits('sequences.pkl', 'constant', 'variation',
                                win_sizes=[5, 10, 14], random_state=42)
    train_test_models(model_data, splits, output_path='results/',
                      input_file_name='sequences.pkl',
                      leak_name='constant', char_name='variation')

4. Evaluate results
^^^^^^^^^^^^^^^^^^^

::

    from fuel_leak_detection_ml import plot_error_by_leak_day

    experiments = [{'feature': 'Variation', 'leak': 'Constant', 'exp_numbers': ['1']}]
    plot_error_by_leak_day('results/', 'experiment_', win_size=14, experiment_list=experiments)


Custom Features
---------------

You can register custom feature extraction functions::

    from fuel_leak_detection_ml import register_characteristic

    def my_feature(window):
        return [v * s for v, s in zip(window['varia'], window['sales'])]

    register_characteristic('varia_times_sales', my_feature)

    # Now use it in training
    splits = train_test_splits('sequences.pkl', 'constant', 'varia_times_sales',
                                win_sizes=[5], random_state=42)
