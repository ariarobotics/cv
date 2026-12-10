"""PROVIDED local checks for Bonus Homework 02. Leave this file unchanged.

    python evaluate.py

Run `python hwb02.py` first to save vit.pt. The evaluator checks the transformer rules, prints the public test
accuracy and score, and saves examples of correctly read numbers and mistakes in results/predictions.png.
"""
import argparse
from pathlib import Path

import numpy as np

from hwb02_support import (accuracy_credit, check_model, count_parameters, load_module, load_numbers,
                           load_weights, number_accuracy, predict, save_predictions)

HOME = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", type=Path, default=HOME / "hwb02.py")
    parser.add_argument("--weights", type=Path, default=HOME / "vit.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    model = load_module(args.module).build_model()
    problems = check_model(model)
    if problems:
        print("Transformer check: failed")
        for p in problems:
            print(f"  - {p}")
        print("Public score: 0.00 / 0.5")
        return
    print(f"Transformer check: passed ({count_parameters(model):,} parameters)")
    if not args.weights.exists():
        print(f"{args.weights.name} not found; run python hwb02.py first.")
        return

    X_test, y_test = load_numbers()[4:]
    predicted = predict(load_weights(model, args.weights), X_test)
    acc = number_accuracy(predicted, y_test)
    digits = float(np.mean(predicted == y_test.numpy()))
    print(f"Public test: number accuracy {100 * acc:.2f}% (digit accuracy {100 * digits:.2f}%) "
          f"on {len(y_test):,} numbers")
    print(f"Public score: {0.5 * accuracy_credit(acc):.2f} / 0.5")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_predictions(args.output_dir / "predictions.png", X_test, y_test, predicted)
    print(f"Saved examples of correct numbers and mistakes in {args.output_dir}/predictions.png.")


if __name__ == "__main__":
    main()
