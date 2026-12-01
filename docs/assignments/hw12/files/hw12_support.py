"""PROVIDED: data loading, the Standardize layer, rule checks, and tests for HW12. Leave this file unchanged.

The autograder uses this same file, so `python evaluate.py` runs the same public tests as Gradescope.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA_FILE = Path(__file__).resolve().parent / "data" / "mnist_hw12.npz"
KINDS = ("mlp", "cnn")
ACCURACY_BOUNDS = {        # test accuracy for zero and for full credit; linear in between
    "mlp": (0.85, 0.965),
    "cnn": (0.90, 0.98),
}
CHECK_EPOCHS = 5           # the training check trains a new network for this many epochs ...
CHECK_ACCURACY = 0.50      # ... and passes with at least this validation accuracy

# Layer rules (see the handout)
ACTIVATIONS = (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.Sigmoid, nn.Tanh)
ALLOWED = {
    "mlp": ACTIVATIONS + (nn.Flatten, nn.Linear, nn.Dropout, nn.BatchNorm1d),
    "cnn": ACTIVATIONS + (nn.Flatten, nn.Linear, nn.Dropout, nn.BatchNorm1d,
                          nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d, nn.BatchNorm2d, nn.Dropout2d),
}
RULES = {
    "mlp": dict(linear=(2, 4), hidden=256),
    "cnn": dict(linear=(1, 2), hidden=128, conv=(1, 3), channels=64, kernel=5, params=100_000),
}


# ---------------------------------------------------------------- data

def load_mnist(path=DATA_FILE):
    """The HW12 subsets of MNIST: float32 images in [0, 1] of shape (N, 1, 28, 28) and int64 labels.

    Returns X_train, y_train (10,000), X_val, y_val (2,000), X_test, y_test (2,000).
    """
    data = np.load(path)

    def images(key):
        return torch.tensor(data[key][:, None] / 255, dtype=torch.float32)

    def labels(key):
        return torch.tensor(data[key], dtype=torch.long)

    return (images("X_train"), labels("y_train"), images("X_val"), labels("y_val"),
            images("X_test"), labels("y_test"))


class Standardize(nn.Module):
    """x' = (x - mean) / std with a fixed mean and std (not trained). Use it as the first layer.

    The mean and std are saved with the network's weights (in its state_dict).
    """

    def __init__(self, mean=0.0, std=1.0):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------- rules

def load_module(path):
    """Import a student file (e.g., hw12.py) from its path."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("hw12_submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_parameters(model):
    """Number of trained weights and biases (Standardize's mean and std are not counted)."""
    return sum(p.numel() for p in model.parameters())


def leaf_layers(model):
    """The layers of a (possibly nested) nn.Sequential, in order."""
    for m in model:
        if type(m) is nn.Sequential:
            yield from leaf_layers(m)
        else:
            yield m


def is_standardize(layer):
    return type(layer).__name__ == "Standardize" and type(layer).__module__ == __name__


def check_model(model, kind):
    """Rule violations of an MLP (kind="mlp") or CNN (kind="cnn"); an empty list if it follows the rules."""
    if type(model) is not nn.Sequential:
        return [f"build_{kind}() must return an nn.Sequential (found {type(model).__name__})"]
    rules, problems = RULES[kind], []
    layers = list(leaf_layers(model))
    for m in layers:
        if not (is_standardize(m) or type(m) in ALLOWED[kind]):
            problems.append(f"{type(m).__name__} layers are not allowed in the {kind.upper()}")
    linear = [m for m in layers if type(m) is nn.Linear]
    lo, hi = rules["linear"]
    if not lo <= len(linear) <= hi:
        problems.append(f"{len(linear)} nn.Linear layers; {lo} to {hi} allowed")
    for m in linear[:-1]:
        if m.out_features > rules["hidden"]:
            problems.append(f"a hidden layer has {m.out_features} neurons; at most {rules['hidden']} allowed")
    if linear and linear[-1].out_features != 10:
        problems.append("the last nn.Linear layer must have 10 outputs")
    if kind == "cnn":
        conv = [m for m in layers if type(m) is nn.Conv2d]
        lo, hi = rules["conv"]
        if not lo <= len(conv) <= hi:
            problems.append(f"{len(conv)} nn.Conv2d layers; {lo} to {hi} allowed")
        for m in conv:
            if m.out_channels > rules["channels"]:
                problems.append(f"a conv layer has {m.out_channels} channels; at most {rules['channels']} allowed")
            if max(m.kernel_size) > rules["kernel"]:
                problems.append(f"a conv layer has a {m.kernel_size[0]} x {m.kernel_size[1]} kernel; "
                                f"at most {rules['kernel']} x {rules['kernel']} allowed")
        if count_parameters(model) > rules["params"]:
            problems.append(f"{count_parameters(model):,} parameters; at most {rules['params']:,} allowed")
    problems = list(dict.fromkeys(problems))     # each problem once
    if not problems:
        try:
            with torch.no_grad():
                shape = tuple(model.eval()(torch.zeros(2, 1, 28, 28)).shape)
        except Exception as error:  # noqa: BLE001
            return [f"the network fails on a (2, 1, 28, 28) input: {type(error).__name__}: {error}"]
        if shape != (2, 10):
            problems.append(f"the output for 2 images has shape {shape}; (2, 10) expected")
    return problems


# ---------------------------------------------------------------- tests

def load_weights(model, path):
    """Load a saved state_dict (e.g., mlp.pt) into a network built by build_mlp() or build_cnn()."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{Path(path).name} must contain model.state_dict()")
    model.load_state_dict(state)
    return model


def predict(model, X, batch_size=1000):
    """Predicted digits (largest output) for images X, with the network in evaluation mode on the CPU."""
    model = model.cpu().eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch_size]).argmax(1) for i in range(0, len(X), batch_size)]).numpy()


def accuracy(model, X, y):
    """Fraction of the images X whose predicted digit equals the label y."""
    return float(np.mean(predict(model, X) == np.asarray(y)))


def accuracy_credit(acc, kind):
    """Fraction of the points for a test accuracy: 0 at the lower bound, 1 at the upper bound, linear between."""
    lo, hi = ACCURACY_BOUNDS[kind]
    return float(np.clip((acc - lo) / (hi - lo), 0, 1))


def trained_network(module, kind, weights):
    """Build the network with build_mlp()/build_cnn(), check the rules, and load the saved weights."""
    model = getattr(module, f"build_{kind}")()
    problems = check_model(model, kind)
    if problems:
        raise ValueError("; ".join(problems))
    return load_weights(model, weights)


def train_new_network(module, kind, data):
    """The training check: train a new network from build_mlp()/build_cnn() with train_model for CHECK_EPOCHS
    epochs. `data` is the output of load_mnist(). Returns the trained network."""
    model = getattr(module, f"build_{kind}")()
    problems = check_model(model, kind)
    if problems:
        raise ValueError("; ".join(problems))
    returned = module.train_model(model, *data[:4], CHECK_EPOCHS)
    model = model if returned is None else returned
    if not isinstance(model, nn.Module):
        raise ValueError("train_model must return the trained network")
    return model


def save_mistakes(path, X, y, predicted, title, count=24):
    """Save a figure of up to `count` misclassified images, labeled 'true -> predicted'."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wrong = np.flatnonzero(predicted != np.asarray(y))[:count]
    fig, axes = plt.subplots(3, 8, figsize=(10, 4.2))
    for ax, i in zip(axes.flat, list(wrong) + [None] * count):
        ax.axis("off")
        if i is not None:
            ax.imshow(X[i, 0], cmap="gray")
            ax.set_title(f"{int(y[i])} → {int(predicted[i])}", fontsize=11)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
