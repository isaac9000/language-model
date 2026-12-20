"""Save and restore everything needed to resume training: model, optimizer, iteration."""

import os
from typing import IO, BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
    **extra,
) -> None:
    # `extra` lets the training loop stash e.g. the model config alongside the weights.
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration, **extra}, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    # map_location="cpu" so a GPU checkpoint loads anywhere; load_state_dict
    # then copies into the model's own device.
    checkpoint = torch.load(src, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]
