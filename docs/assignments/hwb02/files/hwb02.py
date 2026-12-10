"""Bonus Homework 02: Reading three-digit numbers with a vision transformer. Due Wednesday, December 16, 2026.

Complete build_model and train_model. Then train and save the model, and test it:
    python hwb02.py        # trains the model and saves vit.pt
    python evaluate.py     # public tests
Submit hwb02.py and vit.pt.
"""
import torch
from torch import nn

from hwb02_support import Block, load_numbers, number_accuracy, predict


def build_model():
    """A new, untrained vision transformer (an nn.Module).

    Input: images of shape (N, 1, 28, 96) with pixel values in [0, 1].
    Output: scores of shape (N, 3, 10): 10 digit scores for the left, middle, and right digit.
    Use a patch embedding, position embeddings, and 1 to 6 encoder blocks (Block or nn.TransformerEncoderLayer);
    see the handout for all rules.
    """
    # TODO: define your ViT class (e.g., class NumberViT(nn.Module)) above, and return a new instance here.
    raise NotImplementedError("Complete build_model")


def train_model(model, X_train, y_train, X_val, y_val, epochs):
    """Train `model` for `epochs` epochs on the training images, and return the trained model.

    X_train, X_val: float32 tensors of shape (N, 1, 28, 96) with values in [0, 1].
    y_train, y_val: int64 tensors of shape (N, 3) with the digits, left to right.
    Train only on the training images; use the validation images to choose settings and to monitor training.
    """
    # TODO: mini-batches, a loss, an optimizer, and the training loop.
    raise NotImplementedError("Complete train_model")


if __name__ == "__main__":
    EPOCHS = 20                              # choose the number of epochs
    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_numbers()      # the test images are for evaluate.py only

    model = train_model(build_model(), X_train, y_train, X_val, y_val, EPOCHS)
    torch.save(model.state_dict(), "vit.pt")
    print(f"Validation number accuracy {100 * number_accuracy(predict(model, X_val), y_val):.1f}%, saved vit.pt")
