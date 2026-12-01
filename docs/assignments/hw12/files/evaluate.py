"""PROVIDED local checks for HW12. Leave this file unchanged.

    python evaluate.py                    # public tests: rules, test accuracy, and the training check
    python evaluate.py --skip-check       # skip the training check (faster)

Run `python hw12.py` first to save mlp.pt and cnn.pt. The evaluator also saves the misclassified
test digits of each network in results/ (or the --output-dir folder), for checking your work.
"""
import argparse
from pathlib import Path
import time

import torch

from hw12_support import (CHECK_ACCURACY, CHECK_EPOCHS, KINDS, accuracy, accuracy_credit, count_parameters,
                          load_mnist, load_module, predict, save_mistakes, train_new_network, trained_network)

HOME = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", type=Path, default=HOME / "hw12.py")
    parser.add_argument("--weights-dir", type=Path, default=HOME, help="folder with mlp.pt and cnn.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--skip-check", action="store_true", help="skip the training check")
    args = parser.parse_args()

    module = load_module(args.module)
    data = load_mnist()
    X_test, y_test = data[4], data[5]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    score, saved = 0.0, False

    print("Test accuracy (public test set, 2,000 images)")
    for kind in KINDS:
        weights = args.weights_dir / f"{kind}.pt"
        if not weights.exists():
            print(f"  {kind.upper()}: 0.00 / 1  ({weights.name} not found; run python hw12.py first)")
            continue
        try:
            model = trained_network(module, kind, weights)
            predicted = predict(model, X_test)
        except Exception as error:  # noqa: BLE001
            print(f"  {kind.upper()}: 0.00 / 1  ({type(error).__name__}: {error})")
            continue
        acc = float((predicted == y_test.numpy()).mean())
        credit = accuracy_credit(acc, kind)
        score += credit
        print(f"  {kind.upper()}: {credit:.2f} / 1  (accuracy {100 * acc:.2f}%, "
              f"{count_parameters(model):,} parameters)")
        save_mistakes(args.output_dir / f"mistakes_{kind}.png", X_test, y_test, predicted,
                      f"{kind.upper()} mistakes on the public test set (true → predicted)")
        saved = True

    if args.skip_check:
        print(f"Public score without the training check: {score:.2f} / 2.0")
    else:
        print(f"Training check (new networks, {CHECK_EPOCHS} epochs, "
              f"pass at {100 * CHECK_ACCURACY:.0f}% validation accuracy)")
        for kind in KINDS:
            torch.manual_seed(0)
            start = time.perf_counter()
            try:
                acc = accuracy(train_new_network(module, kind, data), data[2], data[3])
            except Exception as error:  # noqa: BLE001
                print(f"  {kind.upper()}: 0.0 / 0.5  ({type(error).__name__}: {error})")
                continue
            passed = acc >= CHECK_ACCURACY
            score += 0.5 * passed
            print(f"  {kind.upper()}: {0.5 * passed:.1f} / 0.5  (validation accuracy {100 * acc:.1f}%, "
                  f"{time.perf_counter() - start:.0f} s)")
        print(f"Public score: {score:.2f} / 3.0")
    if saved:
        print(f"Saved the misclassified test digits in {args.output_dir}/.")


if __name__ == "__main__":
    main()
