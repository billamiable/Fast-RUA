"""Measure Fast-RUA online effective training throughput from multi-step traces."""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
from collections import defaultdict
from html import escape
from pathlib import Path

from online_rl_profile import CASES, rows, table, union_s

GROUP_SIZE = 8
STEPS = (1, 2, 3)
TIME_KEYS = ("gen", "update_actor", "update_weights", "pause_rollout", "step")


def by_step(events, name):
    by_number = {}
    for event in events[name]:
        step = event["step"]
        if step in by_number:
            raise ValueError(f"Duplicate {name} for step {step}")
        by_number[step] = event
    if tuple(sorted(by_number)) != STEPS:
        raise ValueError(f"{name}: expected steps {STEPS}, found {sorted(by_number)}")
    return by_number


def served_versions(generation):
    low = generation.get("min_global_steps")
    high = generation.get("max_global_steps")
    if low is None:
        low = generation.get("global_steps")
    if high is None:
        high = generation.get("global_steps")
    return range(low, high + 1) if low is not None and high is not None and generation["tokens"] else ()


def clipped_intersection(spans, left, right):
    return union_s(spans, left, right) if right > left else 0.0


def launch_settings(run):
    options = dict(arg.lstrip("+").split("=", 1) for arg in shlex.split((run / "argv.sh").read_text()) if "=" in arg)
    required = {
        "steps": "trainer.total_training_steps",
        "actor_gpus": "trainer.n_gpus_per_node",
        "rollout_nodes": "actor_rollout_ref.rollout.nnodes",
        "rollout_gpus_per_node": "actor_rollout_ref.rollout.n_gpus_per_node",
        "tp": "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "group_size": "actor_rollout_ref.rollout.n",
        "rollout_seed": "actor_rollout_ref.rollout.seed",
        "fsdp_size": "actor_rollout_ref.actor.fsdp_config.fsdp_size",
        "sessions_per_replica": "run_sizes.sessions_per_replica",
        "max_prompt": "data.max_prompt_length",
        "max_response": "data.max_response_length",
    }
    numeric = {k: int(options[v]) for k, v in required.items()}
    revision = Path(options["actor_rollout_ref.model.path"]).name
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected an immutable SFT checkpoint revision")
    numeric["checkpoint_revision"] = revision
    flag = "actor_rollout_ref.actor.fsdp_config."
    numeric["cpu_offload_policy"] = options.get(flag + "offload_policy", "false").lower() == "true"
    numeric["delay_optimizer_load"] = options.get(flag + "optimizer_offload_step", "false").lower() == "true"
    return numeric


def collect_case(directory, case):
    code = int((directory / "exit").read_text())
    if code != 0:
        raise ValueError(f"{case}: online run exited {code}")
    run = directory / case.split("-")[0]
    events = defaultdict(list)
    for file in (run / "trace").glob("events-*.jsonl"):
        for event in rows(file):
            events[event["event"]].append(event)
    for events_of_kind in events.values():
        events_of_kind.sort(key=lambda event: event["start"])
    (start_event,) = events["benchmark_sampling_start"]
    (snapshot,) = events["benchmark_queue_snapshot"]
    selected = by_step(events, "groups_selected")
    updates = by_step(events, "actor_update")
    published = by_step(events, "weight_sync")
    pauses = {event["step"]: event for event in events["rollout_pause"]}
    if case.endswith("serial") and set(pauses) != set(STEPS):
        raise ValueError(f"{case}: missing serial training pause")
    start = start_event["start"]
    cutoff = published[3]["end"]
    driver_start = (run / "argv.sh").stat().st_mtime

    def rel(value):
        return round(value - start, 6)

    config = launch_settings(run)
    serial = case.endswith("serial")
    rollout_gpus = config["actor_gpus"] if serial else config["rollout_nodes"] * config["rollout_gpus_per_node"]
    if (
        config["steps"] != len(STEPS) or config["group_size"] != GROUP_SIZE or config["rollout_seed"] != 42
        or config["actor_gpus"] != (8 if serial else 4) or config["fsdp_size"] != config["actor_gpus"]
        or rollout_gpus // config["tp"] * config["sessions_per_replica"] != 8
        or (not serial and rollout_gpus != 4)
    ):
        raise ValueError(f"{case}: run differed from the planned resource and workload settings")

    metrics_path, = run.glob("metrics*.jsonl")
    metrics = {row["step"]: row["data"] for row in rows(metrics_path) if row["step"] in STEPS}
    if set(metrics) != set(STEPS):
        raise ValueError(f"{case}: expected metrics for all three updates")

    submitted = {event["group"]: event for event in events["group_submit"]}
    judged = {event["group"]: event for event in events["group_judged"]}
    id_map = {uid: n for n, uid in enumerate(submitted, 1)}
    evicted = defaultdict(list)
    for outcome in events["group_evicted"]:
        evicted[outcome["group"]].append(outcome)
    admitted = {}
    for step, event in selected.items():
        if len(event["groups"]) != 1 or event["trajectories"] != GROUP_SIZE:
            raise ValueError(f"{case}: wrong actor batch size at step {step}")
        uid, = event["groups"]
        if uid in admitted:
            raise ValueError(f"{case}: selected group more than once")
        admitted[uid] = step
    complete = defaultdict(list)
    failed_attempts = defaultdict(list)
    for end in events["episode_end"]:
        if end["end"] > cutoff:
            continue
        if end.get("reason") is None:
            failed_attempts[end["group"]].append(end["end"])
        else:
            complete[end["group"]].append(end)
    generation_by_episode = defaultdict(list)
    generations = []
    for generation in events["generation"]:
        if generation["end"] <= cutoff and generation["tokens"]:
            generations.append(generation["end"])
            generation_by_episode[generation["episode"]].append(generation)

    flat_spans = []
    groups = {}
    for uid, submission in submitted.items():
        ends = complete[uid]
        first = min((e["end"] for e in ends), default=None)
        last = max((e["end"] for e in ends), default=None)
        decision = judged.get(uid)
        reasons = sorted({e["reason"] for e in evicted[uid] if e["end"] <= cutoff})
        if "flat_reward" in reasons and last is not None:
            flat_spans.append((submission["start"], last))
        included_step = admitted.get(uid)
        versions = set()
        emitted_tokens = 0
        for end in ends:
            for g in generation_by_episode[end["episode"]]:
                versions.update(served_versions(g))
                emitted_tokens += g["tokens"]
        if included_step and (len(ends) != GROUP_SIZE or not versions or decision is None or decision["filtered"]):
            raise ValueError(f"{case}: no complete fresh-enough actor input for step {included_step}")
        groups[uid] = {
            "id": id_map[uid],
            "task": {k: submission["task"][k] for k in
                     ("suite", "task_id", "trial_id", "task_name", "layout_id", "layout_set")
                     if k in submission["task"]},
            "submit": rel(submission["start"]),
            "first_finish": rel(first) if first is not None else None,
            "last_finish": rel(last) if last is not None else None,
            "completed": len(ends),
            "judge": rel(decision["end"]) if decision else None,
            "rewards": decision["rewards"] if decision else None,
            "evictions": [{"step": e["step"], "reason": e["reason"], "time": rel(e["end"])}
                          for e in evicted[uid] if e["end"] <= cutoff],
            "failed_attempts": [rel(t) for t in failed_attempts[uid]],
            "admitted_step": included_step,
            "versions": sorted(versions),
            "emitted_tokens": emitted_tokens,
        }

    steps = []
    left = start
    for step in STEPS:
        sample, actor, sync = selected[step], updates[step], published[step]
        uid, = sample["groups"]
        group = groups[uid]
        data = metrics[step]
        grad = data["actor/grad_norm"]
        if not math.isfinite(grad) or grad <= 0:
            raise ValueError(f"{case}: actor update {step} was not effective")
        if not left <= sample["start"] <= sample["end"] <= actor["start"] <= actor["end"] <= sync["start"] <= sync["end"]:
            raise ValueError(f"{case}: step {step} timing out of order")
        reason_counts = {
            reason: sum(any(e["step"] == step and e["reason"] == reason for e in g["evictions"])
                        for g in groups.values())
            for reason in ("flat_reward", "stale", "failure")
        }
        step_s = sync["end"] - left
        last_finish = start + group["last_finish"]
        prev_actor = updates.get(step - 1)
        prefetch_actor = 0.
        if prev_actor:
            prefetch_actor = clipped_intersection(
                [(submitted[uid]["start"], last_finish)], prev_actor["start"], prev_actor["end"]
            )
        pause = pauses.get(step)
        steps.append({
            "step": step,
            "seconds": step_s,
            "boundary": rel(left),
            "wait": [rel(sample["start"]), rel(sample["end"])],
            "pause": [rel(pause["start"]), rel(pause["end"])] if pause else None,
            "actor": [rel(actor["start"]), rel(actor["end"])],
            "publish": [rel(sync["start"]), rel(sync["end"])],
            "group": group["id"],
            "actor_tokens": data["perf/total_num_tokens"],
            "response_tokens": data["response_length/mean"] * GROUP_SIZE,
            "emitted_tokens": group["emitted_tokens"],
            "grad_norm": grad,
            "lag_mean": data.get("training/off_policy/trajectory_staleness_worst/mean"),
            "lag_min": data.get("training/off_policy/trajectory_staleness_worst/min"),
            "lag_max": data.get("training/off_policy/trajectory_staleness_worst/max"),
            "reported_timing": {key: data.get(f"timing_s/{key}") for key in TIME_KEYS},
            "completion_before_window": last_finish < left,
            "admitted_overlap_previous_actor": prefetch_actor,
            "generation_responses_in_actor": sum(actor["start"] <= t <= actor["end"] for t in generations),
            "eviction_counts": reason_counts,
            "flat_inflight": clipped_intersection(flat_spans, left, sync["end"]),
            "flat_during_actor": clipped_intersection(flat_spans, actor["start"], actor["end"]),
            "flat_during_wait": clipped_intersection(flat_spans, sample["start"], sample["end"]),
        })
        left = sync["end"]
    decisions = [e for e in events["group_judged"] if e["end"] <= cutoff]
    driver_log = (directory / "driver.log").read_text()
    return {
        "title": CASES[case],
        "startup_s": start - driver_start,
        "config": config,
        "steps": steps,
        "groups": list(groups.values()),
        "pass_count": sum(not e["filtered"] for e in decisions),
        "judged_count": len(decisions),
        "elapsed_s": cutoff - start,
        "final_queue": {
            "observed_s": rel(snapshot["end"]),
            "ready": [id_map[uid] for uid in snapshot["groups"] if uid not in admitted],
            "pending": snapshot["pending"],
            "running": snapshot["running"],
        },
        "warning_count": driver_log.count("expandable_segments: memory mapping failed with OOM"),
        "trajectory_restarts": sum(len(ts) for ts in failed_attempts.values()),
    }


def failed_libero_attempt(directory):
    if not directory.exists():
        return None
    code = int((directory / "exit").read_text())
    driver = (directory / "driver.log").read_text()
    if code == 0 or "Triton Error [CUDA]: out of memory" not in driver:
        raise ValueError("Unexpected status for the archived LIBERO attempt")
    run = directory / "libero"
    trace = [e for p in (run / "trace").glob("events-*.jsonl") for e in rows(p)]
    publications = sorted(e["step"] for e in trace if e["event"] == "weight_sync")
    attempted = sorted(e["step"] for e in trace if e["event"] == "groups_selected")
    if not publications or len(attempted) != len(publications) + 1:
        raise ValueError("Incomplete evidence for the failed LIBERO attempt")
    return {
        "exit": code,
        "published_steps": publications,
        "failed_step": attempted[-1],
        "failure": "Triton CUDA OOM during backward",
        "elapsed_to_exit_s": (directory / "exit").stat().st_mtime - (run / "argv.sh").stat().st_mtime,
        "config": launch_settings(run),
    }


def collect(root, include_libero_repeat=False):
    cases = {key: collect_case(root / key, key) for key in CASES}
    order = {env: json.loads((root / f"{env}-episodes.json").read_text())["env"] for env in ("libero", "robodojo")}
    repeat = {}
    if include_libero_repeat:
        repeat_root = root / "repeat-libero"
        serial_start = (repeat_root / "libero-serial" / "start").read_text().strip()
        async_start = (repeat_root / "libero-async" / "start").read_text().strip()
        if serial_start >= async_start:
            raise ValueError("LIBERO repeat did not reverse the launch order")
        repeat = {key: collect_case(repeat_root / key, key) for key in ("libero-async", "libero-serial")}
    all_runs = [*cases.items(), *repeat.items()]
    matched_settings = ("checkpoint_revision", "steps", "rollout_seed", "group_size", "max_prompt", "max_response")
    signatures = {tuple(case["config"][key] for key in matched_settings) for _, case in all_runs}
    if len(signatures) != 1:
        raise ValueError("The runs did not share the same SFT checkpoint and sampling settings")
    for name, case in all_runs:
        env = name.split("-")[0]
        for idx, group in enumerate(case["groups"]):
            candidate = order[env][idx % len(order[env])]
            for key, value in group["task"].items():
                if candidate[key] != [value]:
                    raise ValueError(f"{name}: actual candidate order differs from the planned schedule")
    failed = failed_libero_attempt(root / "libero-serial-before-delayed-offload")
    if failed and (failed["config"]["delay_optimizer_load"]
                   or not cases["libero-serial"]["config"]["delay_optimizer_load"]):
        raise ValueError("LIBERO recovery did not apply delayed optimizer loading")
    return {"cases": cases, "candidate_order": order, "failed_libero_original": failed, "libero_repeat": repeat}


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def length(interval):
    return interval[1] - interval[0] if interval is not None else None


def groups_per_hour(seconds, groups):
    return 3600 * groups / seconds


def make_timeline(case):
    limit = case["elapsed_s"]
    bars = []
    labels = (
        ("wait", "等待有效组", "#516e8a"),
        ("pause", "暂停与显存释放", "#895a91"),
        ("actor", "Actor 更新", "#bd4837"),
        ("publish", "权重发布", "#387152"),
    )
    for step in case["steps"]:
        items = []
        for key, name, color in labels:
            if step[key] is None:
                continue
            start, end = step[key]
            label = f"{name} {start:.2f}–{end:.2f}s"
            items.append(f'<b class="fr-bar" title="{label}" '
                         f'style="left:{100*start/limit:.4f}%;width:{max(.1, 100*(end-start)/limit):.4f}%;background:{color}"></b>')
        bars.append(f'<div class="fr-lane"><span>第 {step["step"]} 步</span><div>{"".join(items)}</div></div>')
    for group in case["groups"]:
        left, right = group["submit"], group["last_finish"]
        if left > limit:
            continue
        right = limit if right is None or group["completed"] < GROUP_SIZE else right
        verdict = "入训" if group["admitted_step"] else "筛掉" if group["evictions"] else "未入训"
        color = {"入训": "#186b8b", "筛掉": "#92611e", "未入训": "#657481"}[verdict]
        hint = f"{verdict} {left:.2f}–{right:.2f}s"
        bars.append(f'<div class="fr-lane"><span>候选组 {group["id"]} · {verdict}</span><div>'
                    f'<b class="fr-bar" title="{hint}" style="left:{100*left/limit:.4f}%;'
                    f'width:{max(.1, 100*(right-left)/limit):.4f}%;background:{color}"></b></div></div>')
    ticks = "".join(f"<span>{limit*i/5:.0f}s</span>" for i in range(6))
    return f'<div class="fr-time"><div class="fr-axis">{ticks}</div>{"".join(bars)}</div>'


def render(bundle):
    cases = bundle["cases"]
    headings = ["项目", *CASES.values()]

    def values(fn):
        return [fn(cases[name]) for name in CASES]

    def later(case):
        return case["steps"][1:]

    def later_wall(case):
        return sum(s["seconds"] for s in later(case))

    def corrected_rates(runs):
        rates = []
        for mode in runs:
            wall = sum(later_wall(case) for case in mode)
            rejected = sum(s["flat_during_wait"] for case in mode for s in later(case))
            if not 0 <= rejected < wall:
                raise ValueError("Invalid rejected-group wait time")
            rates.append((groups_per_hour(wall - rejected, 2 * len(mode)), rejected))
        return rates

    repeated = bundle.get("libero_repeat", {})
    pairings = [
        ("RoboDojo", ("robodojo-async", "robodojo-serial"), (cases,)),
        ("LIBERO 首轮", ("libero-async", "libero-serial"), (cases,)),
    ]
    if repeated:
        pairings.extend([
            ("LIBERO 倒序复测", ("libero-async", "libero-serial"), (repeated,)),
            ("LIBERO 两轮合计", ("libero-async", "libero-serial"), (cases, repeated)),
        ])
    corrected_rows = []
    corrected_ratios = []
    for label, keys, rounds in pairings:
        (async_rate, async_wait), (serial_rate, serial_wait) = corrected_rates(
            [[trial[key] for trial in rounds] for key in keys]
        )
        ratio = async_rate / serial_rate
        corrected_ratios.append(ratio)
        corrected_rows.append((label, [
            fmt(async_wait), fmt(serial_wait), fmt(async_rate), fmt(serial_rate), f"{ratio:.2f}×",
        ]))
    corrected_table = table([
        "环境与轮次", "异步扣除等组时间 (s)", "同步扣除等组时间 (s)",
        "异步校正组 / h", "同步校正组 / h", "异步 / 同步",
    ], corrected_rows)
    if all(ratio > 1 for ratio in corrected_ratios):
        finding = "扣除补采等待后，RoboDojo 和 LIBERO 的异步吞吐均更高。"
        if repeated:
            finding += "LIBERO 倒序复测也得到相同方向。"
    else:
        finding = "各轮校正后的吞吐见下表。"

    topline = [
        ("冷启动至采样，秒", values(lambda c: fmt(c["startup_s"]))),
        ("FSDP 分片", values(lambda c: c["config"]["fsdp_size"])),
        ("AdamW 执行设备", values(lambda c: "CPU" if c["config"]["cpu_offload_policy"] else "GPU")),
        ("延迟加载 AdamW 状态", values(lambda c: "是" if c["config"]["delay_optimizer_load"] else "否")),
        ("第 1 步连续墙钟，秒", values(lambda c: fmt(c["steps"][0]["seconds"]))),
        ("第 2 步连续墙钟，秒", values(lambda c: fmt(c["steps"][1]["seconds"]))),
        ("第 3 步连续墙钟，秒", values(lambda c: fmt(c["steps"][2]["seconds"]))),
        ("第 2–3 步实测有效组 / 小时", values(lambda c: fmt(groups_per_hour(later_wall(c), 2)))),
        ("第 2–3 步训练 token / 小时", values(lambda c: round(3600 * sum(s["actor_tokens"] for s in later(c)) / later_wall(c)))),
        ("第 2–3 步等有效组，秒", values(lambda c: fmt(sum(length(s["wait"]) for s in later(c))))),
        ("第 2–3 步 Actor，秒", values(lambda c: fmt(sum(length(s["actor"]) for s in later(c))))),
        ("第 2–3 步暂停和发布，秒", values(lambda c: fmt(
            sum((length(s["pause"]) or 0) + length(s["publish"]) for s in later(c))))),
        ("第 2–3 步在各自窗口前采齐的入训组", values(lambda c: sum(s["completion_before_window"] for s in later(c)))),
        ("全程有效组 / 小时", values(lambda c: fmt(groups_per_hour(c["elapsed_s"], 3)))),
        ("奖励筛选通过 / 已判定组", values(lambda c: f'{c["pass_count"]} / {c["judged_count"]}')),
        ("末尾有效未训组", values(lambda c: len(c["final_queue"]["ready"]))),
        ("末尾待调度 / 在途组", values(lambda c: f'{c["final_queue"]["pending"]} / {c["final_queue"]["running"]}')),
        ("异常终止的采样尝试", values(lambda c: c["trajectory_restarts"])),
        ("显存映射重试警告", values(lambda c: c["warning_count"])),
    ]
    decisions = []
    for env in ("libero", "robodojo"):
        asynchronous = cases[f"{env}-async"]
        serial = cases[f"{env}-serial"]
        rates = [groups_per_hour(later_wall(case), 2) for case in (asynchronous, serial)]
        ratio = rates[0] / rates[1]
        title = "LIBERO" if env == "libero" else "RoboDojo"
        async_steps, serial_steps = later(asynchronous), later(serial)
        wait_delta = sum(length(s["wait"]) - length(a["wait"])
                         for a, s in zip(async_steps, serial_steps, strict=True))
        actor_delta = sum(length(s["actor"]) - length(a["actor"])
                          for a, s in zip(async_steps, serial_steps, strict=True))
        direction = "异步更高" if ratio > 1 else "同步更高" if ratio < 1 else "相同"
        step_comparison = [
            "异步更快" if a["seconds"] < s["seconds"] else "同步更快" if a["seconds"] > s["seconds"] else "相同"
            for a, s in zip(async_steps, serial_steps, strict=True)
        ]
        decisions.append(
            f'<li><strong>{title} · {direction}</strong>。第 2–3 步异步 / 同步是 '
            f'{rates[0]:.2f} / {rates[1]:.2f} 组每小时，异步 / 同步比 {ratio:.2f}。'
            f'同步减异步，累计等组 {wait_delta:+.1f} 秒，Actor {actor_delta:+.1f} 秒。'
            f'第 2 步{step_comparison[0]}，第 3 步{step_comparison[1]}。</li>'
        )

    repeat_html = ""
    if repeated:
        repeat_data = []
        pair_ratios = []
        for name, group in (("首轮", cases), ("倒序复测", repeated)):
            a, serial = (group[f"libero-{mode}"] for mode in ("async", "serial"))
            pair_ratios.append(later_wall(serial) / later_wall(a))
            repeat_data.append((name, [
                fmt(later_wall(a)), fmt(later_wall(serial)), fmt(groups_per_hour(later_wall(a), 2)),
                fmt(groups_per_hour(later_wall(serial), 2)), fmt(later_wall(serial) / later_wall(a)),
            ]))
        a_wall = sum(later_wall(group["libero-async"]) for group in (cases, repeated))
        serial_wall = sum(later_wall(group["libero-serial"]) for group in (cases, repeated))
        repeat_data.append(("合计（每种模式 4 个有效组）", [
            fmt(a_wall), fmt(serial_wall), fmt(groups_per_hour(a_wall, 4)),
            fmt(groups_per_hour(serial_wall, 4)), fmt(serial_wall / a_wall),
        ]))
        repeat_table = table(["配对", "异步墙钟 (s)", "同步墙钟 (s)", "异步组 / h", "同步组 / h", "异步 / 同步"], repeat_data)
        if all(ratio > 1 for ratio in pair_ratios):
            repeat_finding = "两次配对中异步的有效组吞吐都更高。"
        elif all(ratio < 1 for ratio in pair_ratios):
            repeat_finding = "两次配对中同步的有效组吞吐都更高。"
        else:
            repeat_finding = "两次配对的方向不同，吞吐优势随这批轨迹和补采变化。"
        repeat_a, repeat_serial = (later(repeated[f"libero-{mode}"]) for mode in ("async", "serial"))
        repeat_wait_delta = sum(length(a["wait"]) - length(s["wait"])
                                for a, s in zip(repeat_a, repeat_serial, strict=True))
        repeat_actor_delta = sum(length(a["actor"]) - length(s["actor"])
                                 for a, s in zip(repeat_a, repeat_serial, strict=True))
        repeat_html = f"""      <h3>LIBERO 倒序配对复测</h3>
      <p>首轮第 2、3 步的快慢方向不同，复测交换为先同步、后异步。从同一 SFT 权重和候选顺序起跑，两边沿用首轮完成配置。{repeat_finding}合计按四个有效组和两个连续窗口的墙钟之和计算，异步 / 同步为 {serial_wall / a_wall:.2f} 倍。</p>
      {repeat_table}
      <p>倒序复测的第 2–3 步，异步减同步的累计等组和 Actor 分别为 {repeat_wait_delta:+.1f} 和 {repeat_actor_delta:+.1f} 秒。同期异步与同步分别筛掉 {sum(step["eviction_counts"]["flat_reward"] for step in repeat_a)} 和 {sum(step["eviction_counts"]["flat_reward"] for step in repeat_serial)} 个同奖励组。</p>
"""

    outputs = []
    detailed_cases = [(CASES[key], case) for key, case in cases.items()]
    detailed_cases += [(CASES[key] + " · 倒序复测", case) for key, case in repeated.items()]
    for label, case in detailed_cases:
        step_rows = []
        for s in case["steps"]:
            step_rows.append((f'第 {s["step"]} 步', [
                s["group"], fmt(s["seconds"]), fmt(length(s["wait"])), fmt(length(s["pause"])),
                fmt(length(s["actor"])), fmt(length(s["publish"])), s["actor_tokens"],
                fmt(s["lag_mean"]), fmt(s["lag_max"]), s["generation_responses_in_actor"],
                fmt(s["admitted_overlap_previous_actor"]), "是" if s["completion_before_window"] else "否",
                " / ".join(str(s["eviction_counts"][r]) for r in ("flat_reward", "stale", "failure")),
                fmt(s["flat_inflight"]), fmt(s["flat_during_actor"]), fmt(s["flat_during_wait"]),
            ]))
        group_rows = []
        for g in case["groups"]:
            t = g["task"]
            task = f'{t["suite"]}/{t["task_id"]}/{t["trial_id"]}' if "suite" in t else f'布局 {t["layout_id"]}'
            reason = " / ".join(f'{e["reason"]}@{e["step"]}' for e in g["evictions"])
            tail = fmt(g["last_finish"] - g["first_finish"]) if g["completed"] == GROUP_SIZE else "—"
            group_rows.append((f'组 {g["id"]}', [
                task, fmt(g["submit"]), fmt(g["last_finish"]), fmt(g["judge"]), tail,
                g["completed"], " ".join(f'{r:g}' for r in g["rewards"]) if g["rewards"] else "—",
                g["admitted_step"] or "—", reason or "—", ", ".join(map(str, g["versions"])) or "—",
                len(g["failed_attempts"]),
            ]))
        outputs.append(f'''      <h3>{escape(label)}</h3>
      {make_timeline(case)}
      {table(["步骤", "入训组", "连续墙钟 (s)", "等组 (s)", "暂停 (s)", "Actor (s)", "发布 (s)", "训练 token", "采样滞后均值", "最大滞后", "更新中生成返回数", "入训组与上一步更新重叠 (s)", "该组在窗口开始前采齐", "筛除 · 同奖励 / 过旧 / 失败", "筛掉组在途 (s)", "其中更新重叠 (s)", "其中等组重叠 (s)"], step_rows)}
      {table(["候选组", "任务 / 初始状态", "提交 (s)", "末局完成 (s)", "判定 (s)", "首末局差 (s)", "完成局数", "8 局奖励", "入训步骤", "淘汰原因及步骤", "生成版本", "异常退出"], group_rows)}''')
    details = "\n".join(outputs)
    comparison = "".join(decisions)
    revision = escape(cases["libero-async"]["config"]["checkpoint_revision"])
    failure = bundle.get("failed_libero_original")
    recovery_note = ""
    if failure:
        recovery_note = (
            f'<p><strong>LIBERO 同步原配置。</strong> 第 {failure["failed_step"]} 步反向发生 Triton CUDA OOM，'
            f'只发布了 {len(failure["published_steps"])} 步。'
            '表中的 LIBERO 同步为从同一 SFT 权重完整重跑的配置，开启延迟加载 AdamW 状态。'
            '主表只使用重跑的三个发布点。</p>'
        )
    return f'''    <section id="sync-vs-async-results">
      <h2>首步之后的同步与异步吞吐 · 扣除补采等待</h2>
      <p><strong>{finding}</strong></p>
      <p>主指标估计每步直接取得有效组时的吞吐。以第 1 次权重发布完成到第 3 次发布完成的连续墙钟为分母，只扣除同奖励被筛组的采样区间与 replay 等组窗口相交的时间。相交区间取并集，与 actor 更新重叠的部分保留。每次试跑计 2 个实际完成更新并发布的有效组。LIBERO 合计用 4 个有效组除以两轮校正墙钟之和。</p>
      {corrected_table}
      <p class="note">这是基于已有时间轴的估计，保留了实际入训轨迹、策略版本和其他实测阶段耗时。比较对应本轮两套部署及其 FSDP 分片、AdamW 设备。</p>
      <h3>含补采的实测时间轴与吞吐</h3>
      <p>每个环境内对齐 <code>Fast-RUA-27B-SFT@{revision}</code>、候选布局顺序、采样 seed、8 路仿真和组筛选。8 张 H20 均用于一次试跑，分离式异步以 4 张训和 4 张推，共卡同步在阶段之间切换 8 张卡。两套配置使用各自的 FSDP 分片与 AdamW 设备，共卡路径支持暂停后继续已有轨迹。</p>
      <ul>{comparison}</ul>
      {recovery_note}
      {table(headings, topline)}
{repeat_html.rstrip()}
      <p class="note">第 2–3 步以第 1 次发布结束为起点、第 3 次发布结束为终点，有效组只计这段期间完成更新并发布的 2 组。全程以首次采样启动为起点。最后的待调度、在途和已采完未训的组在清理前立即观察，单列于表。训练 token 含图像与文本输入和后续序列，实际生成 token 与生成版本同见<a href="online-throughput-events.json">结构化事件摘要</a>。</p>
      <p class="note">时间轴蓝灰为等组，紫色为暂停，红色为 Actor，绿色为权重发布。候选采样条从提交到末局完成，未采齐的条画到最后一次发布。筛掉组的在途区间在每个窗口内取并集，也可能与有效采样重叠。等组取 replay 调用墙钟，包含筛选与轮询。版本取实际完成轨迹的生成请求，滞后均值与最大值使用训练器的最旧策略版本统计。每次短跑各完成三步，候选组筛选和轨迹长度波动会影响排名。</p>
{details}
    </section>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--include-libero-repeat", action="store_true")
    parser.add_argument("--events", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.collect:
        print(json.dumps(collect(args.collect, args.include_libero_repeat), ensure_ascii=False, separators=(",", ":")))
        return
    if not args.events or not args.html:
        parser.error("specify --collect or both --events and --html")
    html = args.html.read_text()
    html = re.sub(r'\n*    <section id="sync-vs-async-results">.*?    </section>\n', "\n", html, flags=re.S)
    section = render(json.loads(args.events.read_text()))
    args.html.write_text(html.replace("  </main>", section + "  </main>", 1))


if __name__ == "__main__":
    main()
