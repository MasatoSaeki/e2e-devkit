"""Where numpy data becomes the tensors the geometry package takes."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def float64(values: Any) -> torch.Tensor:
    """Return a float64 CPU tensor copy of `values` (a tensor on any device, a numpy array of any strides, read-only or not, a sequence or a scalar).

    Map-frame coordinates need float64.
    """
    if isinstance(values, torch.Tensor):
        return values.to("cpu", torch.float64, copy=True)
    return torch.from_numpy(np.array(values, dtype=np.float64))
