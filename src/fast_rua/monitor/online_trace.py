"""Opt-in timing events. Logs contain identifiers and timings, never prompts or frames."""
import json
import os
import time
from pathlib import Path

from fast_rua.utils.file_utils import append_line


def enabled():
    return bool(os.environ.get("FAST_RUA_TRACE_DIR"))


def throughput_enabled():
    return enabled() and os.environ.get("FAST_RUA_THROUGHPUT_TRACE") == "1"


def emit(event, *, start=None, **fields):
    directory = os.environ.get("FAST_RUA_TRACE_DIR")
    if directory:
        end = time.time()
        append_line(Path(directory) / f"events-{os.getpid()}.jsonl", json.dumps(
            {"event": event, "start": end if start is None else start, "end": end, **fields},
            ensure_ascii=False,
        ))


def observe_tail(trainer):
    """Observe after the final metric and before the runner cancels in-flight groups."""
    if not enabled():
        return
    if throughput_enabled():
        trainer.replay_buffer.trace_final_queue(trainer.global_steps)
        return

    timeout = float(os.environ.get("FAST_RUA_TRACE_TAIL_S", "900"))
    start = time.time()
    deadline = time.monotonic() + timeout
    if trainer.config.trainer.v1.trainer_mode == "separate_async":
        try:
            groups, _ = trainer.replay_buffer.wait_for_sampleable(
                trainer.global_steps, "train", 1, deadline=deadline
            )
        except TimeoutError:
            emit("tail_timeout", start=start, criterion="valid_group")
        else:
            emit("tail_ready", start=start, criterion="valid_group", groups=sorted(groups))
        return

    version = trainer.global_steps - 1
    marker = Path(os.environ["FAST_RUA_TRACE_DIR"]) / f"policy-{version}-turn"
    # The serial refill may already have dispatched the next group during the update.
    # Either way only the serving version (not dispatch step) satisfies this gate.
    while time.monotonic() < deadline:
        if marker.is_file():
            emit("tail_ready", start=start, criterion="new_policy_turn")
            return
        time.sleep(0.25)
    emit("tail_timeout", start=start, criterion="new_policy_turn")
