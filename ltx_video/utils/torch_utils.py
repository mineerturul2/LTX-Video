import random
from typing import Optional

import torch
from torch import nn

# Mapping of common precision string names to torch dtypes.
_PRECISION_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float": torch.float32,
    "float64": torch.float64,
    "double": torch.float64,
    "float16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bfloat": torch.bfloat16,
    "uint8": torch.uint8,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}


def str_to_dtype(name: str, default: Optional[torch.dtype] = None) -> torch.dtype:
    """Convert a precision string (e.g. ``"bfloat16"``) into the corresponding
    ``torch.dtype``.

    Args:
        name: Case-insensitive precision string.  Accepts common aliases
            such as ``"half"`` / ``"float16"``, ``"double"`` / ``"float64"``,
            and ``"bfloat"`` / ``"bfloat16"``.
        default: Value returned when *name* is not recognised.  When
            ``None`` (the default) a ``ValueError`` is raised instead.

    Returns:
        The matching ``torch.dtype``.

    Raises:
        ValueError: If *name* is not recognised and no *default* was provided.
    """
    dtype = _PRECISION_MAP.get(name.strip().lower())
    if dtype is not None:
        return dtype
    if default is not None:
        return default
    raise ValueError(
        f"Unknown precision string {name!r}. "
        f"Supported values: {', '.join(sorted(_PRECISION_MAP))}"
    )


def append_dims(x: torch.Tensor, target_dims: int) -> torch.Tensor:
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(
            f"input has {x.ndim} dims but target_dims is {target_dims}, which is less"
        )
    elif dims_to_append == 0:
        return x
    return x[(...,) + (None,) * dims_to_append]


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count the number of parameters in a PyTorch model.

    Args:
        model: The PyTorch model.
        trainable_only: If True, only count parameters that require gradients.

    Returns:
        Total number of parameters (or trainable parameters) in the model.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def generate_seed(high: Optional[int] = None) -> int:
    """Generate a random seed suitable for PyTorch reproducibility.

    Args:
        high: Upper bound (exclusive) for the seed.  Defaults to ``2**31 - 1``,
            the maximum value accepted by ``torch.manual_seed``.

    Returns:
        A random integer in ``[0, high)``.
    """
    if high is None:
        high = 2**31 - 1
    return random.randint(0, high - 1)


class Identity(nn.Module):
    """A placeholder identity operator that is argument-insensitive."""

    def __init__(self, *args, **kwargs) -> None:  # pylint: disable=unused-argument
        super().__init__()

    # pylint: disable=unused-argument
    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return x
