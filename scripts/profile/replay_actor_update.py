"""Replay one saved Fast-RUA actor update with the original FSDP worker under torchrun."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import time
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from fast_rua.trainer import config as _fast_rua_config  # Registers the Fast-RUA FSDP engine.
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.utils import tensordict_utils as tu
from verl.utils.device import set_expandable_segments
from verl.workers.engine.fsdp import transformer_impl as fsdp
from verl.workers.engine_workers import ActorRolloutRefWorker


class UpdateRanges:
    """Time the native worker calls on the host and annotate the optional device trace."""

    def __init__(self, trace):
        self.trace = trace
        self.spans = []
        self.adamw_devices = set()

    @contextmanager
    def range(self, name):
        start = time.monotonic_ns()
        marker = torch.profiler.record_function("actor." + name) if self.trace else nullcontext()
        with marker:
            yield
        self.spans.append((name, start, time.monotonic_ns()))

    def tag(self, name, function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with self.range(name):
                return function(*args, **kwargs)

        return wrapped

    def install(self, engine):
        original_step = engine.optimizer.step

        @wraps(original_step)
        def adamw(*args, **kwargs):
            self.adamw_devices.update(p.grad.device.type for group in engine.optimizer.param_groups
                                      for p in group["params"] if p.grad is not None)
            with self.range("adamw"):
                return original_step(*args, **kwargs)

        engine.optimizer.step = adamw
        for name, obj, method in (
            ("forward", engine, "forward_step"),
            ("optimizer_scope", engine, "_optimizer_update"),
            ("grad_clip", fsdp, "fsdp2_clip_grad_norm_"),
            ("param_h2d", fsdp, "load_fsdp_model_to_gpu"),
            ("param_d2h", fsdp, "offload_fsdp_model_to_cpu"),
            ("optim_h2d", fsdp, "load_fsdp_optimizer"),
            ("optim_d2h", fsdp, "offload_fsdp_optimizer"),
        ):
            setattr(obj, method, self.tag(name, getattr(obj, method)))


def write_trace(profiler, directory, rank):
    path = directory / f"rank-{rank}.trace.json"
    profiler.export_chrome_trace(str(path))
    with path.open("rb") as source, gzip.open(str(path) + ".gz", "wb", compresslevel=2) as sink:
        shutil.copyfileobj(source, sink)
    path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=Path, help="Trusted local actor batch captured by Fast-RUA")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("async", "serial"))
    parser.add_argument("--gpu-offset", type=int, default=0)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    device = int(os.environ["LOCAL_RANK"]) + args.gpu_offset
    os.environ["LOCAL_RANK"] = str(device)
    torch.cuda.set_device(device)
    torch.manual_seed(42)
    rank = int(os.environ["RANK"])
    args.output.mkdir(parents=True, exist_ok=True)

    data = torch.load(args.batch, map_location="cpu", weights_only=False)
    if data.batch_size != (8,):
        raise ValueError(f"Unexpected actor batch size {data.batch_size}")
    worker_class = DetachActorWorker if args.mode == "async" else ActorRolloutRefWorker
    worker = worker_class(config.actor_rollout_ref, role="actor", distillation_config=config.get("distillation"))
    worker.init_model()
    # The colocated online worker enables this after the initial rollout weight load.
    set_expandable_segments(True)
    engine = worker.actor.engine
    local = tu.chunk_tensordict(data, engine.get_data_parallel_size())[engine.get_data_parallel_rank()]
    del data
    lengths = local["input_ids"].offsets().diff().tolist()
    loss_tokens = int(local["loss_mask"].sum().item())
    initial_states = len(engine.optimizer.state)

    ranges = UpdateRanges(args.trace)
    ranges.install(engine)
    profiler = (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
        if args.trace else nullcontext()
    )
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    with patch.object(torch.Tensor, "backward", ranges.tag("backward", torch.Tensor.backward)), profiler:
        origin = time.monotonic_ns()
        with ranges.range("update"):
            result = worker.update_actor(local)
            torch.cuda.synchronize()
        end = time.monotonic_ns()

    metrics = tu.get(result, "metrics")
    grad_norm = float(metrics["grad_norm"][0])
    state_devices = sorted({str(state["exp_avg"].device.type)
                            for state in engine.optimizer.state.values() if "exp_avg" in state})
    summary = {
        "rank": rank,
        "update_s": (end - origin) / 1e9,
        "grad_norm": grad_norm,
        "input_tokens": lengths,
        "loss_tokens": loss_tokens,
        "optimizer_states_before": initial_states,
        "optimizer_states_after": len(engine.optimizer.state),
        "optimizer_state_devices_after": state_devices,
        "adamw_gradient_devices": sorted(ranges.adamw_devices),
        "fsdp_size": engine.engine_config.fsdp_size,
        "param_offload": engine.engine_config.param_offload,
        "optimizer_offload_step": engine.engine_config.optimizer_offload_step,
        "allocated_gib": torch.cuda.max_memory_allocated() / (1 << 30),
        "reserved_gib": torch.cuda.max_memory_reserved() / (1 << 30),
        "ranges": [[name, (start - origin) / 1e9, (stop - origin) / 1e9]
                   for name, start, stop in ranges.spans],
    }
    if args.trace:
        write_trace(profiler, args.output, rank)
    (args.output / f"rank-{rank}.json").write_text(json.dumps(summary) + "\n")
    print(f"rank {rank} update {summary['update_s']:.2f}s, grad norm {grad_norm:.4f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
