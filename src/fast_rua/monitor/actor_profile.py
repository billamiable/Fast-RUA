"""Opt-in batch capture for replaying the real actor update."""
import os
from pathlib import Path


class ActorBatchCaptured(Exception):
    """Stop a capture-only run after its first eligible group's actor input is saved."""


def capture_actor_batch(batch):
    destination = os.getenv("FAST_RUA_ACTOR_BATCH")
    if not destination:
        return

    import torch
    from verl.utils.transferqueue_utils import _meta_to_realdata

    path = Path(destination)
    data = _meta_to_realdata(batch).cpu()
    if data["loss_mask"].sum().item() == 0:
        raise ValueError("Actor capture has no training tokens")
    temporary = path.with_suffix(".partial")
    torch.save(data, temporary)
    temporary.replace(path)
    raise ActorBatchCaptured(path)
