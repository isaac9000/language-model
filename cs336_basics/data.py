"""Batch sampling from a flat token-ID array (typically a np.memmap of the whole corpus)."""

import numpy as np
import numpy.typing as npt
import torch


# Sample batch_size random windows: inputs x[i : i+m] and next-token targets x[i+1 : i+m+1].
# Starts come from `rng` if given, else from NumPy's global random state.
def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str | torch.device,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Any start in [0, n - m) has a full-length target window.
    high = len(dataset) - context_length
    starts = rng.integers(0, high, size=batch_size) if rng is not None else np.random.randint(0, high, size=batch_size)
    # One fancy-indexing read of (batch, m + 1) tokens; on a memmap this only
    # touches the sampled pages instead of loading the corpus.
    offsets = np.arange(context_length + 1)
    windows = torch.from_numpy(dataset[starts[:, None] + offsets].astype(np.int64))
    x, y = windows[:, :-1], windows[:, 1:]
    device = torch.device(device)
    if device.type == "cuda":
        # Pinned memory lets the host->GPU copy run asynchronously.
        x, y = x.pin_memory(), y.pin_memory()
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    return x.to(device), y.to(device)
