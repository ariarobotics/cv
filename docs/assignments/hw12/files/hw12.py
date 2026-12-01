"""HW12: Handwritten digit recognition with neural networks. Due Monday, December 7, 2026.

Complete build_mlp, build_cnn, and train_model. Then train and save both networks, and test them:
    python hw12.py        # trains both networks and saves mlp.pt and cnn.pt
    python evaluate.py    # public tests
Submit hw12.py, mlp.pt, and cnn.pt.
"""
import torch
from torch import nn

from hw12_support import Standardize, accuracy, load_mnist


def build_mlp():
    """A new, untrained MLP as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 2 to 4 nn.Linear layers, hidden layers of at most 256 neurons, no convolutions.
    """
    # TODO: e.g., nn.Flatten(), then nn.Linear layers with activations.
    raise NotImplementedError("Complete build_mlp")


def build_cnn():
    """A new, untrained CNN as an nn.Sequential.

    Input: images of shape (N, 1, 28, 28) with pixel values in [0, 1]. Output: (N, 10) class scores.
    Rules: 1 to 3 nn.Conv2d layers (at most 64 channels, kernels at most 5 x 5), then
    1 to 2 nn.Linear layers (hidden layer of at most 128 neurons); at most 100,000 parameters.
    """
    # TODO: conv blocks (nn.Conv2d, activation, pooling), then nn.Flatten() and nn.Linear layers.
    raise NotImplementedError("Complete build_cnn")


def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained network.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 28) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N,) with the digits 0-9.
    Train only on the training images; use the validation images to choose settings and to monitor training.
    """
    # TODO: mini-batches, a loss, an optimizer, and the training loop.
    raise NotImplementedError("Complete train_model")


if __name__ == "__main__":
    EPOCHS = {"mlp": 10, "cnn": 10}          # choose the number of epochs for each network
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()     # the test images are for evaluate.py only

    for name, build in (("mlp", build_mlp), ("cnn", build_cnn)):
        model = train_model(build(), X_train, y_train, X_val, y_val, EPOCHS[name])
        torch.save(model.state_dict(), f"{name}.pt")
        print(f"{name.upper()}: validation accuracy {100 * accuracy(model, X_val, y_val):.1f}%, saved {name}.pt")
