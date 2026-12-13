"""Collect sanitized Fast-RUA profiling events and render the HTML comparison."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean, median

CASES = {
    "libero-async": "LIBERO · 4+4 异步",
    "libero-serial": "LIBERO · 8 卡串行",
    "robodojo-async": "RoboDojo · 4+4 异步",
    "robodojo-serial": "RoboDojo · 8 卡串行",
}
COLORS = {
    "worker_start": ("#527785", "worker 启动"),
    "environment_open": ("#92611e", "开场至首帧"),
    "generation": ("#186b8b", "推理请求"),
    "tool": ("#7554a2", "工具"),
    "simulator_roundtrip": ("#4b7c43", "仿真往返"),
    "episode_close": ("#657481", "关场与释放"),
    "sample_wait": ("#516e8a", "等待有效组"),
    "actor_update": ("#bd4837", "actor 更新"),
    "rollout_pause": ("#9b466c", "暂停与显存释放"),
    "weight_sync": ("#387152", "权重同步"),
    "tail_ready": ("#8d671e", "尾段"),
    "tail_timeout": ("#8d671e", "尾段超时"),
}
METRICS = (
    "gen", "pause_rollout", "old_log_prob", "adv", "update_actor", "update_weights", "step",
)
EVENT_KEYS = (
    "event", "start", "end", "episode", "group", "step", "turn", "tokens",
    "ttft", "min_global_steps", "max_global_steps", "global_steps", "task", "reward",
    "reason", "method", "native_steps", "slot", "record", "call_id", "service_s", "service_parts",
    "rewards", "filtered", "criterion", "groups", "cold",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def phase_epoch(log, name):
    match = re.search(rf"(\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d,\d+):phase {name}\b", log)
    return datetime.fromisoformat(match[1].replace(",", ".") + "+08:00").timestamp()


def gpu_memory_samples(path):
    with path.open() as telemetry:
        for stamp, _, memory, *_ in csv.reader(telemetry):
            try:
                ts = datetime.fromisoformat(stamp.replace("/", "-") + "+08:00").timestamp()
                yield ts, int(memory.split()[0]) / 1024
            except ValueError:
                continue


def collect(root, l20_csv=None):
    cpu_file = root / "libero-cpu.jsonl"
    cpu = rows(cpu_file) if cpu_file.exists() else []
    gpu_samples = list(gpu_memory_samples(root / "gpu.csv"))
    l20_samples = list(gpu_memory_samples(l20_csv)) if l20_csv else []
    bundle = {
        "schema": 1,
        "candidate_order": {env: json.loads((root / f"{env}-episodes.json").read_text())["env"]
                            for env in ("libero", "robodojo")},
        "cases": {},
    }
    for key, title in CASES.items():
        job = root / key
        if (job / "exit").read_text().strip() != "0":
            raise ValueError(f"{key}: trial did not exit successfully")
        run = job / key.split("-")[0]
        started = (run / "argv.sh").stat().st_mtime
        raw = sorted((item for file in (run / "trace").glob("events-*.jsonl") for item in rows(file)),
                     key=lambda item: (item["start"], item["end"]))
        tail = [item for item in raw if item["event"] in ("tail_ready", "tail_timeout")]
        updates = [item for item in raw if item["event"] == "actor_update"]
        syncs = [item for item in raw if item["event"] == "weight_sync"]
        assert len(tail) == len(updates) == len(syncs) == 1, (key, len(tail), len(updates), len(syncs))
        assert tail[0]["end"] >= syncs[0]["end"] >= updates[0]["end"]
        assert tail[0]["event"] == "tail_ready" or key.endswith("async"), (key, "no version-1 turn")
        generations = [e for e in raw if e["event"] == "generation" and e["tokens"]]
        assert generations, key
        if key.endswith("serial"):
            assert any(
                (e.get("max_global_steps") or e.get("global_steps") or 0) == 1
                and syncs[0]["end"] <= e["end"] <= tail[0]["end"]
                for e in generations
            ), (key, "no version-1 generation response after synchronization")
        elif tail[0]["event"] == "tail_ready":
            valid_groups = {e["group"] for e in raw if e["event"] == "group_judged" and not e["filtered"]}
            assert set(tail[0]["groups"]) & valid_groups, (key, "no eligible tail group")
        assert any(e["event"] == "tool" for e in raw), key
        rpc = [e for e in raw if e["event"] == "simulator_roundtrip"]
        assert rpc, (key, "no environment RPCs")
        if key.startswith("robodojo"):
            assert any(e["method"] == "action" and e.get("service_s") is not None for e in rpc), key
            assert any(e["method"] == "open" and e.get("service_parts") for e in rpc), key
        metrics_path, = (run).glob("metrics*.jsonl")
        result, = [row for row in rows(metrics_path) if row["step"] == 1]
        data = result["data"]
        assert math.isfinite(data["actor/grad_norm"]) and data["actor/grad_norm"] > 0, key
        driver = (job / "driver.log").read_text()
        origin = min(started, raw[0]["start"])
        sample = phase_epoch(driver, "gen")
        end = tail[0]["end"]

        ids = defaultdict(dict)

        def anonymize(kind, raw_id):
            if raw_id is not None:
                lookup = ids[kind]
                return lookup.setdefault(raw_id, f"{kind}-{len(lookup) + 1}")
            return None

        trace = []
        for event in raw:
            item = {k: event[k] for k in EVENT_KEYS if k in event}
            for k in ("start", "end"):
                item[k] = round(item[k] - origin, 6)
            for k in ("episode", "group", "slot", "record", "call_id"):
                if k in item:
                    value = item[k]
                    if k == "record" and value is not None:
                        value = value.split("-", 1)[0]
                    item[k] = anonymize(k, value)
            if "groups" in item:
                item["groups"] = [anonymize("group", group) for group in item["groups"]]
            trace.append(item)
        tail_cpu = [
            {**r, "start": round(r["start"] - origin, 3), "end": round(r["end"] - origin, 3)}
            for r in cpu if key.startswith("libero") and origin <= r["start"] < end
        ]
        robot_calls = defaultdict(list)
        for path in (run / "sim").rglob("events.jsonl"):
            for event in rows(path):
                if event.get("kind") == "robot_call_timing":
                    method = event.get("name")
                    if method in ("goto", "measure", "find", "gripper", "look", "wait", "carry"):
                        robot_calls[method].append(event["s"])
        bundle["cases"][key] = {
            "title": title, "sample_start": round(sample - origin, 6),
            "elapsed": round(end - origin, 6), "startup": round(sample - started, 3),
            "metrics": {k: data.get(f"timing_s/{k}") for k in METRICS},
            "grad_norm": data["actor/grad_norm"], "reward_mean": data["critic/score/mean"],
            "response_tokens": data["response_length/mean"],
            "filter_evictions": data.get("training/filter_groups/evicted_samples", 0),
            "actor_peak_gib": max((mem for t, mem in gpu_samples
                                   if updates[0]["start"] <= t <= updates[0]["end"]), default=None),
            "simulator_peak_gib": max((mem for t, mem in l20_samples if origin <= t <= end), default=None)
            if key.startswith("robodojo") else None,
            "events": trace, "cpu": tail_cpu, "robot_calls": robot_calls,
            "config": {
                "checkpoint": "Fast-RUA-27B-SFT@00c03a17e15d7fc08feee49199fb936a84b1a177",
                "actor_gpus": 4 if key.endswith("async") else 8,
                "inference_replicas": 2 if key.endswith("async") else 4, "tp": 2,
                "fsdp_size": 4 if key.endswith("async") else 8,
                "adamw_device": "CPU" if key.endswith("async") else "GPU",
                "fsdp_cpu_offload_policy": key.endswith("async"),
                "param_offload_between_phases": key.endswith("serial"),
                "checkpoint_engine": "nccl" if key.endswith("async") else "naive",
                "optimizer_offload_step": key == "robodojo-serial",
                "ray_cpus": 96, "sessions": 8, "group_size": 8, "steps": 1,
                "max_prompt": 12288, "max_response": 12288, "tail_timeout_s": 900,
            },
        }
    return bundle


def union_s(intervals, low, high):
    length = 0.0
    cursor = low
    for a, b in sorted(intervals):
        left = max(a, cursor)
        right = min(b, high)
        if right > left:
            length += right - left
            cursor = right
    return length


def describe(case):
    events = defaultdict(list)
    for e in case["events"]:
        events[e["event"]].append(e)
    actor, = events["actor_update"]
    sync, = events["weight_sync"]
    end = actor["start"] - (case["metrics"]["adv"] or 0) - (case["metrics"]["old_log_prob"] or 0)
    if events["rollout_pause"]:
        end = events["rollout_pause"][0]["start"]
    start = case["sample_start"]
    spans = {k: [(e["start"], e["end"]) for e in events[k] if e.get("method") not in ("open", "close")]
             for k in ("environment_open", "generation", "tool", "simulator_roundtrip")}
    sampling = end - start
    events["sample_wait"].append({"event": "sample_wait", "start": start, "end": end})
    submitted = {e["group"]: e for e in events["group_submit"]}
    completed = defaultdict(list)
    for e in events["episode_end"]:
        if e["reason"] is not None:
            completed[e["group"]].append(e)
    groups = []
    for e in events["group_judged"]:
        group = e["group"]
        completions = completed[group]
        if len(completions) < 8:
            raise ValueError(f"Missing completion records for {group}")
        first, last = min(x["end"] for x in completions), max(x["end"] for x in completions)
        groups.append((group, first, last, e["filtered"], e["rewards"], submitted[group]["task"]))
    tail = (events["tail_ready"] or events["tail_timeout"])[0]
    versions = defaultdict(set)
    for e in events["generation"]:
        lo = e.get("min_global_steps")
        hi = e.get("max_global_steps")
        lo = e.get("global_steps") if lo is None else lo
        hi = e.get("global_steps") if hi is None else hi
        if e["tokens"] and lo is not None and hi is not None:
            versions[e["group"]].update(range(lo, hi + 1))
    new_turns = [
        e for e in events["generation"]
        if e["tokens"] and sync["end"] <= e["end"] <= tail["end"]
        and (e.get("max_global_steps") or e.get("global_steps") or 0) >= 1
    ]
    open_by_slot = {}
    slot_idle = []
    closed = {}
    slot_restart = []
    for e in sorted(events["slot_close"] + events["slot_ready"], key=lambda e: e["end"]):
        slot = e["slot"]
        if e["event"] == "slot_close":
            closed[slot] = e["end"]
        elif slot in closed:
            slot_restart.append(e["end"] - closed.pop(slot))
    for e in sorted(events["slot_ready"] + events["slot_acquire"], key=lambda e: e["end"]):
        slot = e["slot"]
        if e["event"] == "slot_ready":
            open_by_slot[slot] = e["end"]
        elif slot in open_by_slot:
            slot_idle.append(e["end"] - open_by_slot.pop(slot))
    cpu_actor = [row["cpu_cores"] for row in case["cpu"] if actor["start"] <= row["start"] < actor["end"]]
    cpu_sample = [row["cpu_cores"] for row in case["cpu"] if start <= row["start"] < end]
    return {
        "events": events, "groups": groups, "submitted": submitted, "versions": versions,
        "tail": tail, "sampling": sampling,
        "union": {k: union_s(i, start, end) for k, i in spans.items()},
        "overlap": {k: union_s(i, actor["start"], actor["end"]) for k, i in spans.items()},
        "generations_during_actor": sum(
            bool(e["tokens"]) and actor["start"] <= e["end"] <= actor["end"]
            for e in events["generation"]
        ),
        "sample_episodes": sum(e["end"] <= end for sequence in completed.values() for e in sequence),
        "sample_groups": sum(not filtered and last <= end for _, _, last, filtered, _, _ in groups),
        "sync_end": sync["end"], "new_turn": min((e["end"] for e in new_turns), default=None),
        "slot_idle": slot_idle, "slot_restart": slot_restart, "cpu_actor": cpu_actor, "cpu_sample": cpu_sample,
    }


def distribution(xs):
    if not xs:
        return "—"
    values = sorted(xs)
    return f"{median(values):.2f} / {values[math.ceil(.95 * len(values)) - 1]:.2f} · {len(values)}"


def table(headers, entries):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        f'<tr><th scope="row">{escape(label)}</th>' +
        "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>"
        for label, values in entries
    )
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def timeline(case, d):
    events = d["events"]
    max_time = case["elapsed"]
    record_map = {e["record"]: e["episode"] for e in events["record_link"]}
    episode_group = {e["episode"]: e["group"] for e in events["episode_begin"]}
    lanes = defaultdict(list)
    lane_for = lambda e: e.get("episode") or record_map.get(e.get("record"))
    for kind in COLORS:
        for e in events[kind]:
            lane = lane_for(e)
            if lane is None:
                lane = "Worker " + e["slot"] if "slot" in e else "训练器"
                if kind == "simulator_roundtrip":
                    lane = "未关联仿真调用"
            lanes[lane].append(e)
    labels = sorted(lanes, key=lambda lane: (
        0 if lane == "训练器" else 1 if lane.startswith("Worker") else 2,
        episode_group.get(lane, ""), min(e["start"] for e in lanes[lane]),
    ))
    lines = []
    for lane in labels:
        items = []
        for e in sorted(lanes[lane], key=lambda row: row["start"]):
            if e["start"] > max_time:
                continue
            left = max(e["start"], 0) * 100 / max_time
            width = max(.08, (min(e["end"], max_time) - e["start"]) * 100 / max_time)
            color, label = COLORS[e["event"]]
            hint = f'{label} {e.get("method", "")} {e["start"]:.2f}–{e["end"]:.2f}s'
            if e["event"] == "generation":
                hint += f' · 第 {e["turn"]} 轮 · {e["tokens"]} token'
                low, high = e.get("min_global_steps"), e.get("max_global_steps")
                if low is not None and high is not None:
                    hint += f" · 策略版本 {low}" if low == high else f" · 策略版本 {low}–{high}"
            cls = " sub" if e["event"] == "simulator_roundtrip" else ""
            items.append(f'<b class="fr-bar{cls}" title="{escape(hint)}" '
                         f'style="left:{left:.4f}%;width:{width:.4f}%;background:{color}"></b>')
        group = episode_group.get(lane)
        label = f"{group} · {lane}".replace("group-", "组 ").replace("episode-", "局 ") if group else lane
        lines.append(f'<div class="fr-lane"><span>{escape(label)}</span><div>{"".join(items)}</div></div>')
    axis = "".join(f"<span>{max_time * i / 5:.0f}s</span>" for i in range(6))
    return f'<div class="fr-time"><div class="fr-axis">{axis}</div>{"".join(lines)}</div>'


def render(bundle):
    cases = {key: bundle["cases"][key] for key in CASES}
    derived = {k: describe(v) for k, v in cases.items()}
    headings = ["阶段"] + list(CASES.values())

    def by(fn):
        return [fn(c, derived[k]) for k, c in cases.items()]

    fmt = lambda value: f"{value:.2f}" if value is not None else "—"
    stages = [
        ("冷启动至采样，秒", by(lambda c, d: fmt(c["startup"]))),
        ("全程单卡 L20 仿真显存峰值，GiB", by(lambda c, d: fmt(c.get("simulator_peak_gib")))),
        ("等首个可训练组，秒", by(lambda c, d: fmt(d["sampling"]))),
        ("等首个有效组时补采的组数", by(lambda c, d: int(c["filter_evictions"]))),
        ("　开场至首帧区间并集", by(lambda c, d: fmt(d["union"]["environment_open"]))),
        ("　生成请求区间并集", by(lambda c, d: fmt(d["union"]["generation"]))),
        ("　工具区间并集", by(lambda c, d: fmt(d["union"]["tool"]))),
        ("　　其中仿真往返区间并集", by(lambda c, d: fmt(d["union"]["simulator_roundtrip"]))),
        ("暂停并释放显存，秒", by(lambda c, d: fmt(c["metrics"]["pause_rollout"]))),
        ("旧策略 log prob，秒", by(lambda c, d: fmt(c["metrics"]["old_log_prob"]))),
        ("优势计算，秒", by(lambda c, d: fmt(c["metrics"]["adv"]))),
        ("actor 更新，秒", by(lambda c, d: fmt(c["metrics"]["update_actor"]))),
        ("actor 区间单卡 H20 峰值，GiB", by(lambda c, d: fmt(c["actor_peak_gib"]))),
        ("权重同步，秒", by(lambda c, d: fmt(c["metrics"]["update_weights"]))),
        ("首步总墙钟，秒", by(lambda c, d: fmt(c["metrics"]["step"]))),
        ("更新窗口内生成请求在途，秒", by(lambda c, d: fmt(d["overlap"]["generation"]))),
        ("更新窗口内生成响应返回数", by(lambda c, d: d["generations_during_actor"])),
        ("更新窗口内仿真往返在途，秒", by(lambda c, d: fmt(d["overlap"]["simulator_roundtrip"]))),
        ("同步完成至尾段结束，秒", by(lambda c, d: fmt(d["tail"]["end"] - d["sync_end"]))),
        ("同步完成至首个新权重请求返回，秒", by(lambda c, d: (
            fmt(d["new_turn"] - d["sync_end"]) if d["new_turn"] is not None else "—"))),
        ("尾段截止前异常退出的局数", by(lambda c, d: sum(
            e["reason"] is None and e["end"] <= c["elapsed"] for e in d["events"]["episode_end"]
        ))),
        ("首步采样窗口完成局数 / 小时", by(lambda c, d: fmt(d["sample_episodes"] * 3600 / d["sampling"]))),
        ("首步采样窗口有效组数 / 小时", by(lambda c, d: fmt(d["sample_groups"] * 3600 / d["sampling"]))),
        ("首步入训轨迹数 / 小时", by(lambda c, d: fmt(8 * 3600 / c["metrics"]["step"]))),
    ]
    def calls(c, d, event):
        return (e for e in d["events"][event] if e["end"] <= c["elapsed"])

    samples = []
    for event in ("worker_start", "environment_open", "generation", "tool", "simulator_roundtrip", "episode_close"):
        samples.append((COLORS[event][1], by(
            lambda c, d, kind=event: distribution([e["end"] - e["start"] for e in calls(c, d, kind)
                                                   if kind != "worker_start" or e["cold"]]))))
    samples.extend([
        ("vLLM 首 token", by(lambda c, d: distribution([e["ttft"] for e in calls(c, d, "generation")
                                                      if e.get("ttft") is not None]))),
        ("RoboDojo 动作往返", by(lambda c, d: distribution([
            e["end"] - e["start"] for e in calls(c, d, "simulator_roundtrip")
            if e["method"] == "action" and e.get("service_s") is not None]))),
        ("　RoboDojo 动作服务端处理", by(lambda c, d: distribution([
            e["service_s"] for e in calls(c, d, "simulator_roundtrip")
            if e.get("service_s") is not None and e["method"] == "action"]))),
        ("　RoboDojo 动作往返其余耗时", by(lambda c, d: distribution([
            e["end"] - e["start"] - e["service_s"] for e in calls(c, d, "simulator_roundtrip")
            if e["method"] == "action" and e.get("service_s") is not None]))),
        ("worker 后续启动", by(lambda c, d: distribution([
            e["end"] - e["start"] for e in calls(c, d, "worker_start") if not e["cold"]]))),
        ("关场至同一槽位重新就绪", by(lambda c, d: distribution(d["slot_restart"]))),
        ("槽位就绪至下一局", by(lambda c, d: distribution(d["slot_idle"]))),
        ("LIBERO worker CPU 核 · 采样 / 更新", by(lambda c, d: (
            f'{mean(d["cpu_sample"]):.1f} / {mean(d["cpu_actor"]):.1f}'
            if d["cpu_actor"] and d["cpu_sample"] else "—"))),
    ])
    samples.extend(
        (label, by(lambda c, d, part=part: distribution([
            e["service_parts"][part] for e in calls(c, d, "simulator_roundtrip")
            if e.get("service_parts") and part in e["service_parts"]
        ])))
        for part, label in (("build_scene", "RoboDojo 开场 · 场景创建"),
                            ("reset", "RoboDojo 开场 · reset"),
                            ("first_observation", "RoboDojo 开场 · 取得首帧"))
    )
    samples.extend(
        (f"robot.{method}", by(lambda c, d, name=method: distribution(c["robot_calls"].get(name, []))))
        for method in ("goto", "measure", "find", "gripper")
    )
    outputs = []
    for key, c in cases.items():
        d = derived[key]
        tail = d["tail"]
        description = "下一有效组就绪" if tail["criterion"] == "valid_group" else "首个新权重生成请求已返回"
        if tail["event"] == "tail_timeout":
            description = "达到尾段采样超时"
        elif tail.get("groups"):
            details = []
            for group in tail["groups"]:
                versions = "、".join(str(v) for v in sorted(d["versions"][group])) or "未知"
                details.append(f"{group}（策略版本 {versions}）")
            description += "，" + "、".join(details)
        group_entries = []
        for group, first, last, filtered, rewards, task in d["groups"]:
            versions = ", ".join(map(str, sorted(d["versions"][group]))) or "—"
            label = f'{task["suite"]}/{task["task_id"]}/{task["trial_id"]}' if "suite" in task else f'布局 {task["layout_id"]}'
            submitted_at = d["submitted"][group]["start"]
            group_entries.append((group, [
                label, fmt(submitted_at), fmt(first), fmt(last), fmt(last - first),
                ", ".join(f"{r:g}" for r in rewards), "筛掉" if filtered else "有效", versions,
            ]))
        legend = " · ".join(f'<span style="color:{color}">{label}</span>' for color,label in COLORS.values())
        outputs.append(f"""
      <h3>{escape(c['title'])}</h3>
      <p>尾段状态为{description}。梯度范数 {c['grad_norm']:.3f}，首步入训响应段平均 {c['response_tokens']:.0f} token。</p>
      <p class="note">{legend}</p>
      {timeline(c, d)}
      {table(["候选组", "任务 / 初始状态", "提交 (s)", "首局完成 (s)", "末局完成 (s)", "尾局差 (s)", "8 局奖励", "筛选", "策略版本"], group_entries)}
""")
    def pair(values):
        return " / ".join(f"{value:.1f}" for value in values)

    robo = [derived[k] for k in CASES if k.startswith("robodojo")]
    libero = [derived[k] for k in CASES if k.startswith("libero")]

    def open_part(d, part):
        return median([e["service_parts"][part] for e in d["events"]["simulator_roundtrip"]
                       if part in (e.get("service_parts") or {})])

    build, reset, first_frame = (
        pair([open_part(d, part) for d in robo])
        for part in ("build_scene", "reset", "first_observation")
    )
    robo_open = pair([d["union"]["environment_open"] for d in robo])
    libero_open = pair([d["union"]["environment_open"] for d in libero])
    restart = pair([median(d["slot_restart"]) for d in robo])
    sample = [d["sampling"] for d in derived.values()]
    actor = [c["metrics"]["update_actor"] for c in cases.values()]
    robo_tokens = [cases[key]["response_tokens"] for key in CASES if key.startswith("robodojo")]
    robo_filtered = [int(cases[key]["filter_evictions"]) for key in CASES if key.startswith("robodojo")]
    async_cases = [d for key, d in derived.items() if key.endswith("async")]
    old_tail_only = all(
        d["tail"].get("groups") and all(d["versions"][g] == {0} for g in d["tail"]["groups"])
        for d in async_cases
    )
    tail_note = (
        "两组异步在更新期间采完了下一有效组，这些响应都来自策略版本 0。"
        "两组串行在同步后返回了带版本 1 token 的生成请求。"
        if old_tail_only else ""
    )
    body = "\n".join(output.strip("\n") for output in outputs)
    return f'''    <section id="profiling-results">
      <h2>四种配置的完整 profiling 实测</h2>
      <p>每种配置从同一 27B SFT checkpoint 做一次真实全参数更新。各环境固定候选任务与初始状态顺序，每组 8 局，奖励无差异则补采。异步尾段只采样，串行尾段核对首个新权重生成。异步用 CPU AdamW，串行在 GPU 执行 AdamW，RoboDojo 串行只在 optimizer.step() 搬入状态。保留原先的 GPU 分工和仿真后端。</p>
      {table(headings, stages)}
      <p class="note">采样子行在各自类型内按区间去重。模型、开场和工具可能并行，子行会重叠。生成请求在途含排队和暂停恢复。串行时跨越暂停窗口的在途请求，要结合响应返回数解读。工具内仿真往返是调用端区间，RoboDojo 的服务端耗时按调用 ID 关联，往返的其余时间含编解码、管道与 SSH 传输。首步墙钟不含尾段或冷启动。补采已计入等待首个有效组的时间。RoboDojo 异步补采 1 组，串行首组通过。LIBERO 两边各补采 1 组。异步在 actor 更新期间预采的下一有效组单列于时间轴。显存为每 5 秒采样的整卡最高值，异步模式的训练窗口也包含仍在工作的 rollout 卡。</p>
      <h3>单次调用 P50 / P95 · 样本数</h3>
      {table(["耗时，秒"] + list(CASES.values()), samples)}
      <p class="note">短跑 P95 仅作参考。首 token 使用 vLLM 的首个可用尝试指标。入训轨迹吞吐按一个有效组及首步墙钟计算。LIBERO CPU 数为 5 秒区间内进程及直接子进程的核数均值。完整轨迹和配置见 <a href="online-rl-profiling-events.json">结构化事件包</a>。</p>
      <style>
        .fr-time {{ overflow-x:auto; margin:1rem 0; }}
        .fr-axis {{ display:flex; justify-content:space-between; margin-left:9rem; min-width:calc(590px - 9rem); color:var(--muted); }}
        .fr-lane {{ display:grid; grid-template-columns:9rem 1fr; min-width:590px; align-items:center; font-size:.78rem; }}
        .fr-lane > div {{ height:20px; position:relative; border-bottom:1px solid var(--line); }}
        .fr-bar {{ position:absolute; height:10px; top:2px; border-radius:2px; opacity:.9; }}
        .fr-bar.sub {{ height:5px; top:13px; }}
      </style>
{body}
      <p>{tail_note}</p>
      <h3>加速机会与验证顺序</h3>
      <p>四组等待有效组分别为 {", ".join(f"{v:.1f}" for v in sample)} 秒，actor 更新分别为 {", ".join(f"{v:.1f}" for v in actor)} 秒，顺序同表。RoboDojo 异步 / 串行首步各筛掉 {robo_filtered[0]} / {robo_filtered[1]} 组，入训响应段平均 {robo_tokens[0]:.0f} / {robo_tokens[1]:.0f} token。补采和样本长度都影响本轮模式对比。</p>
      <p>RoboDojo 首步等待里的开场在途 {robo_open} 秒（异步 / 串行），LIBERO 为 {libero_open} 秒。RoboDojo 服务端构建场景中位数 {build} 秒、reset {reset} 秒、首帧 {first_frame} 秒。首帧只计 reset 后的显式观测调用。这条桥接路径在局间重新启动 Isaac App，关场至同槽重新就绪的中位数为 {restart} 秒。可通过保留 Isaac App、单独复用场景或逐环境 reset 的对照，测各自能省下多少等待，并检查重置后的状态隔离。</p>
      <p>VeRL-VLA 可以沿用这些分段和调用 ID，并在 CPU 仿真上补物理步进、渲染和观测拆分。这里每组各测一次，GPU 分工、FSDP 分片和 optimizer 设备共同变化。RoboDojo 数据对应每卡一路 Isaac App 的部署，Isaac Lab 同进程的 GPU 物理批处理需另外测量。</p>
    </section>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Experiment root on the driver host")
    parser.add_argument("--l20-csv", type=Path, help="Optional L20 simulator GPU telemetry")
    parser.add_argument("--events", type=Path, help="Sanitized event bundle for rendering")
    parser.add_argument("--html", type=Path, help="Report to update")
    args = parser.parse_args()
    if args.collect:
        print(json.dumps(collect(args.collect, args.l20_csv), ensure_ascii=False, separators=(",", ":")))
        return
    if not args.events or not args.html:
        parser.error("specify --collect or both --events and --html")
    page = args.html.read_text()
    page = re.sub(r'\n*    <section id="profiling-results">.*?    </section>\n', "\n", page, flags=re.S)
    updated = page.replace("  </main>", render(json.loads(args.events.read_text())) + "  </main>", 1)
    args.html.write_text(updated)


if __name__ == "__main__":
    main()
