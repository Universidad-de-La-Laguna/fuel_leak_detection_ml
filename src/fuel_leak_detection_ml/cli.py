"""Command-line interface for fuel_leak_detection_ml.

Usage:
    fuel-leak-detect generate --input data.xlsx --output sequences.pkl
    fuel-leak-detect train --sequences sequences.pkl --leak constant --feature variation
    fuel-leak-detect evaluate --model-path results/experiment_1 --win-size 14 --model-name "Random Forest"
"""

from __future__ import annotations

import argparse
import logging


def cmd_generate(args: argparse.Namespace) -> None:
    """Generate sequence file from Excel data."""
    from .data_loading import get_file_data
    from .sequences import make_seq_file

    excluded = set(x.strip() for x in args.exclude.split(',')) if args.exclude else None
    tanks = get_file_data(args.input, excluded_tanks=excluded)
    print(f"Loaded {len(tanks)} tanks from {len(args.input)} file(s)")

    make_seq_file(
        tanks, args.output,
        leak_size=args.leak_size,
        random_state=args.seed,
    )
    print(f"Sequences written to {args.output}")


def cmd_train(args: argparse.Namespace) -> None:
    """Train models on sequence data."""
    from .models import model_data
    from .training import train_test_models, train_test_splits

    win_sizes = [int(w) for w in args.win_sizes.split(',')]

    splits = train_test_splits(
        args.sequences, args.leak, args.feature,
        win_sizes=win_sizes,
        validation_ratio=args.validation_ratio,
        random_state=args.seed,
    )
    print(f"Splits created for window sizes: {win_sizes}")

    train_test_models(
        model_data, splits,
        output_path=args.output,
        input_file_name=args.sequences,
        leak_name=args.leak,
        char_name=args.feature,
        scoring=args.scoring,
        random_state=args.seed,
    )
    print(f"Training complete. Results saved to {args.output}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a saved model."""
    from .training import test_model, train_test_splits

    win_sizes = [args.win_size]
    splits = train_test_splits(
        args.sequences, args.leak, args.feature,
        win_sizes=win_sizes,
        validation_ratio=args.validation_ratio,
        random_state=args.seed,
    )
    # SplitData: (X_train, y_train, groups, col_transform,
    #             train_bin, train_no_bin, tests_bin, tests_no_bin)
    tests_bin = splits[args.win_size][6]
    tests_no_bin = splits[args.win_size][7]

    test_model(args.model_path, args.win_size, args.model_name, tests_bin, tests_no_bin)


def main(argv: list[str] | None = None) -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog='fuel-leak-detect',
        description='Fuel Leak Detection ML Library - CLI',
    )
    parser.add_argument('-v', '--verbose', action='store_true', help='Enable verbose output (INFO level)')
    parser.add_argument('--debug', action='store_true', help='Enable debug output')

    subparsers = parser.add_subparsers(dest='command', required=True)

    # --- generate ---
    p_gen = subparsers.add_parser('generate', help='Generate sequences from Excel inventory data')
    p_gen.add_argument('--input', nargs='+', required=True, help='Excel file(s) with tank inventory data')
    p_gen.add_argument('--output', required=True, help='Output pickle file path')
    p_gen.add_argument('--leak-size', type=float, default=19.2, help='Leak size in litres/day (default: 19.2)')
    p_gen.add_argument('--exclude', default=None, help='Comma-separated tank IDs to exclude')
    p_gen.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')

    # --- train ---
    p_train = subparsers.add_parser('train', help='Train ML models on sequence data')
    p_train.add_argument('--sequences', required=True, help='Path to sequences pickle file')
    p_train.add_argument('--leak', required=True, choices=['constant', 'variable'], help='Leak type')
    p_train.add_argument('--feature', required=True, help='Feature name (variation, agr_variation, etc.)')
    p_train.add_argument('--output', required=True, help='Directory to save results')
    p_train.add_argument('--win-sizes', default='1,5,8,11,14', help='Comma-separated window sizes (default: 1,5,8,11,14)')
    p_train.add_argument('--scoring', default='roc_auc', help='Scoring metric (default: roc_auc)')
    p_train.add_argument('--validation-ratio', type=float, default=0.1, help='Validation ratio (default: 0.1)')
    p_train.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')

    # --- evaluate ---
    p_eval = subparsers.add_parser('evaluate', help='Evaluate a saved model on test data')
    p_eval.add_argument('--model-path', required=True, help='Path to experiment directory')
    p_eval.add_argument('--model-name', required=True, help='Model name (e.g., "Naive Bayes")')
    p_eval.add_argument('--win-size', type=int, required=True, help='Window size')
    p_eval.add_argument('--sequences', required=True, help='Path to sequences pickle file')
    p_eval.add_argument('--leak', required=True, choices=['constant', 'variable'], help='Leak type')
    p_eval.add_argument('--feature', required=True, help='Feature name')
    p_eval.add_argument('--validation-ratio', type=float, default=0.1, help='Validation ratio (default: 0.1)')
    p_eval.add_argument('--seed', type=int, default=None,
                        help='Random seed for the train/test split. WARNING: use the same seed '
                             '(and validation ratio) as the "train" run that produced the model; '
                             'otherwise the rebuilt test set may contain sequences the model was '
                             'trained on, silently inflating the reported performance')

    args = parser.parse_args(argv)

    # Configure logging
    level = logging.DEBUG if args.debug else (logging.INFO if args.verbose else logging.WARNING)
    logging.basicConfig(level=level, format='%(levelname)s: %(message)s')

    commands = {
        'generate': cmd_generate,
        'train': cmd_train,
        'evaluate': cmd_evaluate,
    }
    commands[args.command](args)


if __name__ == '__main__':
    main()
