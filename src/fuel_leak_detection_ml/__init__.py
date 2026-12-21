"""Fuel Leak Detection ML Library.

A machine learning library for detecting fuel leaks in storage tanks
from inventory data, following the European standard UNE-EN 13160-5:2017.
"""

from .baseline import ThresholdDetector
from .data_loading import get_file_data
from .eda import (
    compute_separability_metrics,
    detect_data_quality_issues,
    plot_feature_distributions,
    plot_feature_pca,
    plot_feature_scatter,
    plot_tank_timeseries,
    sequence_balance_report,
    summary_statistics,
)
from .evaluation import (
    bootstrap_ci,
    compare_all_models,
    compare_models,
    compliance_days,
    compute_detection_delay,
    compute_sequence_detection_rate,
    leave_one_tank_out,
    pairwise_holm_correction,
    repeated_evaluation,
)
from .features import characteristics, make_filtered_agr_variation, register_characteristic
from .models import model_data
from .persistence import load_experiment_results, load_model
from .preprocessing import detect_outliers, impute_missing_values
from .sequences import load_seq_file, make_seq_file
from .training import (
    test_model,
    train_test_models,
    train_test_splits,
    training,
)
from .visualization import (
    plot_calibration_curve,
    plot_confusion_matrices,
    plot_detection_timeline,
    plot_error_by_leak_day,
    plot_feature_importance,
    plot_learning_curves,
    plot_model_comparison,
    results_to_latex,
)

__version__ = "1.1.0"

__all__ = [
    # Baseline
    "ThresholdDetector",
    # Data loading
    "get_file_data",
    # EDA
    "compute_separability_metrics",
    "detect_data_quality_issues",
    "plot_feature_distributions",
    "plot_feature_pca",
    "plot_feature_scatter",
    "plot_tank_timeseries",
    "sequence_balance_report",
    "summary_statistics",
    # Evaluation
    "bootstrap_ci",
    "compare_all_models",
    "compare_models",
    "compliance_days",
    "compute_detection_delay",
    "compute_sequence_detection_rate",
    "leave_one_tank_out",
    "pairwise_holm_correction",
    "repeated_evaluation",
    # Features
    "characteristics",
    "make_filtered_agr_variation",
    "register_characteristic",
    # Models
    "model_data",
    # Preprocessing
    "detect_outliers",
    "impute_missing_values",
    # Persistence
    "load_experiment_results",
    "load_model",
    # Sequences
    "make_seq_file",
    "load_seq_file",
    # Training
    "training",
    "train_test_splits",
    "train_test_models",
    "test_model",
    # Visualization
    "plot_calibration_curve",
    "plot_confusion_matrices",
    "plot_detection_timeline",
    "plot_error_by_leak_day",
    "plot_feature_importance",
    "plot_learning_curves",
    "plot_model_comparison",
    "results_to_latex",
]
