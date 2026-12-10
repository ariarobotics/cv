"""PROVIDED: data loading, the lecture's encoder block, the transformer checks, and accuracy for Bonus Homework 02.
Leave this file unchanged.

The autograder uses this same file, so `python evaluate.py` runs the same public tests as Gradescope.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.overrides import TorchFunctionMode

DATA_FILE = Path(__file__).resolve().parent / "data" / "numbers.npz"
ACCURACY_BOUNDS = (0.50, 0.88)    # number accuracy for zero and for full credit; linear in between
MAX_PARAMETERS = 500_000
BLOCKS = (1, 6)                   # number of encoder blocks
BLOCK_SHARE = 0.5                 # the encoder blocks hold at least this fraction of the parameters


# ---------------------------------------------------------------- data

def load_numbers(path=DATA_FILE):
    """Images of three-digit numbers and their digits.

    Returns X_train, y_train (20,000), X_val, y_val (2,000), X_test, y_test (2,000). Images: float32 tensors of
    shape (N, 1, 28, 96) with values in [0, 1]. Labels: int64 tensors of shape (N, 3), the digits left to right.
    """
    data = np.load(path)

    def images(key):
        return torch.tensor(data[key][:, None] / 255, dtype=torch.float32)

    def labels(key):
        return torch.tensor(data[key], dtype=torch.long)

    return (images("X_train"), labels("y_train"), images("X_val"), labels("y_val"),
            images("X_test"), labels("y_test"))


# ---------------------------------------------------------------- the lecture's encoder block

class Attention(nn.Module):
    """Multi-head self-attention, as in the FashionMNIST ViT of the lecture."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)            # W_Q, W_K, W_V of all heads
        self.out = nn.Linear(dim, dim)                # W_O: mixes the heads

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        self.weights = (q @ k.transpose(-2, -1) / (D // self.heads) ** 0.5).softmax(-1)
        return self.out((self.weights @ v).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Transformer encoder block: tokens (batch, tokens, dim) -> tokens of the same shape."""

    def __init__(self, dim, heads, mlp_ratio=2, dropout=0.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))              # attention + residual
        return x + self.mlp(self.norm2(x))            # MLP + residual


# ---------------------------------------------------------------- transformer checks

def load_module(path):
    """Import a student file (e.g., hwb02.py) from its path."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("hwb02_submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def encoder_blocks(model):
    """The encoder blocks of a model: the provided Block or nn.TransformerEncoderLayer."""
    return [m for m in model.modules()
            if isinstance(m, nn.TransformerEncoderLayer) or
            (type(m).__name__ == "Block" and type(m).__module__ == __name__)]


class OperationLog(TorchFunctionMode):
    """Records the convolution and pooling operations of a forward pass."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        if "conv" in name or "pool" in name:
            self.calls.append((name, args, kwargs))
        return func(*args, **kwargs)


def is_patch_embedding(name, args, kwargs):
    """A 2D convolution whose kernel equals its stride, without padding: it cuts the image into patches."""
    if name != "conv2d":
        return False
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
    padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
    pair = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)
    return tuple(weight.shape[-2:]) == pair(stride) and padding in (0, (0, 0), [0, 0], "valid")


def check_model(model):
    """Violations of the transformer rules; an empty list if the model follows them."""
    if not isinstance(model, nn.Module):
        return ["build_model() must return an nn.Module"]
    problems = []
    total = count_parameters(model)
    if total > MAX_PARAMETERS:
        problems.append(f"{total:,} parameters; at most {MAX_PARAMETERS:,} allowed")
    blocks = encoder_blocks(model)
    lo, hi = BLOCKS
    if not lo <= len(blocks) <= hi:
        problems.append(f"{len(blocks)} encoder blocks (Block or nn.TransformerEncoderLayer); {lo} to {hi} allowed")
    share = sum(count_parameters(b) for b in blocks) / max(total, 1)
    if blocks and share < BLOCK_SHARE:
        problems.append(f"the encoder blocks hold {100 * share:.0f}% of the parameters; "
                        f"at least {100 * BLOCK_SHARE:.0f}% required")
    if problems:
        return problems

    # One forward pass on fixed random images: which operations run, and which blocks are used.
    x = torch.rand(4, 1, 28, 96, generator=torch.Generator().manual_seed(0))
    called = set()
    hooks = [b.register_forward_hook(lambda m, i, o: called.add(id(m))) for b in blocks]
    log = OperationLog()
    try:
        model.eval()
        with torch.no_grad(), log:
            output = model(x)
    except Exception as error:  # noqa: BLE001
        return [f"the model fails on a (4, 1, 28, 96) input: {type(error).__name__}: {error}"]
    finally:
        for h in hooks:
            h.remove()
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != (4, 3, 10):
        shape = tuple(output.shape) if isinstance(output, torch.Tensor) else type(output).__name__
        return [f"the output for 4 images is {shape}; a tensor of shape (4, 3, 10) expected"]
    patch = [c for c in log.calls if is_patch_embedding(*c)]
    others = [c for c in log.calls if not is_patch_embedding(*c)]
    if others:
        names = sorted({name for name, _, _ in others})
        problems.append(f"convolution or pooling other than the patch embedding: {', '.join(names)}")
    if len(patch) > 1:
        problems.append(f"{len(patch)} patch-embedding convolutions; at most 1 allowed")
    if len(called) != len(blocks):
        problems.append(f"{len(blocks) - len(called)} encoder block(s) not used in the forward pass")

    # Every encoder block must affect the output: replacing its output with zeros must change the scores.
    for k, block in enumerate(blocks):
        hook = block.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
        try:
            with torch.no_grad():
                changed = not torch.allclose(model(x), output)
        except Exception:  # noqa: BLE001
            changed = True
        finally:
            hook.remove()
        if not changed:
            problems.append(f"encoder block {k + 1} does not affect the output")
    return problems


# ---------------------------------------------------------------- tests

def load_weights(model, path):
    """Load a saved state_dict (vit.pt) into a model built by build_model()."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{Path(path).name} must contain model.state_dict()")
    model.load_state_dict(state)
    return model


def trained_network(module, weights):
    """Build the model with build_model(), check the transformer rules, and load the saved weights."""
    model = module.build_model()
    problems = check_model(model)
    if problems:
        raise ValueError("; ".join(problems))
    return load_weights(model, weights)


def predict(model, X, batch_size=500):
    """Predicted digits, shape (N, 3), with the model in evaluation mode on the CPU."""
    model = model.cpu().eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch_size]).argmax(-1) for i in range(0, len(X), batch_size)]).numpy()


def number_accuracy(predicted, y):
    """Fraction of numbers with all three digits correct."""
    return float(np.mean((np.asarray(predicted) == np.asarray(y)).all(1)))


def accuracy_credit(acc):
    """Fraction of the points for a number accuracy: 0 at the lower bound, 1 at the upper bound, linear between."""
    lo, hi = ACCURACY_BOUNDS
    return float(np.clip((acc - lo) / (hi - lo), 0, 1))


def save_predictions(path, X, y, predicted):
    """Save a figure of 16 correctly read numbers (green) and 8 mistakes (red, true -> predicted)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, predicted = np.asarray(y), np.asarray(predicted)
    right = (predicted == y).all(1)
    shown = list(np.flatnonzero(right)[:16]) + list(np.flatnonzero(~right)[:8])
    fig, axes = plt.subplots(6, 4, figsize=(10, 6))
    text = lambda d: "".join(str(int(v)) for v in d)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, shown):
        ok = right[i]
        ax.imshow(X[i, 0], cmap="gray")
        ax.set_title(text(predicted[i]) if ok else f"{text(y[i])} → {text(predicted[i])}",
                     color="#1a7f37" if ok else "#cf222e", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
