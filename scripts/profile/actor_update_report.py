"""Summarize Fast-RUA actor replays and append the comparison to the HTML report."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from html import escape
from pathlib import Path

CASES = {
    "libero-async": "LIBERO · 4+4 异步",
    "libero-serial": "LIBERO · 8 卡串行",
    "robodojo-async": "RoboDojo · 4+4 异步",
    "robodojo-serial": "RoboDojo · 8 卡串行",
}
HOST = {
    "param_h2d": "参数上卡",
    "forward": "前向与 loss",
    "backward": "反向",
    "grad_clip": "梯度裁剪",
    "optimizer_scope": "优化器更新范围",
    "optim_h2d": "AdamW 状态 H→D",
    "adamw": "AdamW 调用",
    "optim_d2h": "AdamW 状态 D→H",
    "param_d2h": "参数下卡",
}
GPU = {
    "compute": "计算内核",
    "all_gather": "NCCL all-gather",
    "reduce_scatter": "NCCL reduce-scatter",
    "nccl_other": "其他 NCCL",
    "h2d": "H→D 拷贝",
    "d2h": "D→H 拷贝",
    "other_copy": "其他 GPU 拷贝及清零",
}
PHASES = ("forward", "backward", "grad_clip", "adamw", "param_h2d", "param_d2h", "optim_h2d", "optim_d2h")
COLORS = ("#516e8a", "#854d19", "#186b8b", "#72549d", "#587141", "#bd4837", "#875761", "#386f62", "#497783")


def merged(spans):
    result = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def duration(spans):
    return sum(end - start for start, end in merged(spans))


def overlap(left, right):
    return duration(left) + duration(right) - duration([*left, *right])


def clipped(spans, start, end):
    return [(max(a, start), min(b, end)) for a, b in spans if b > start and a < end]


def gpu_kind(item):
    category = item.get("cat", "")
    name = item.get("name", "").lower()
    if category == "kernel":
        if "nccl" in name:
            if re.search(r"all_?gather", name):
                return "all_gather"
            if re.search(r"reduce_?scatter", name):
                return "reduce_scatter"
            return "nccl_other"
        return "compute"
    if category == "gpu_memcpy":
        if "htod" in name or "h2d" in name:
            return "h2d"
        if "dtoh" in name or "d2h" in name:
            return "d2h"
        return "other_copy"
    if category == "gpu_memset":
        return "other_copy"
    return None


def trace_summary(path):
    with gzip.open(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    update, = (
        e for e in events if e.get("name") == "actor.update" and e.get("cat") == "user_annotation"
    )
    origin = update["ts"]
    limit = update["dur"] / 1e6
    host = defaultdict(list)
    launches = {}
    fsdp_ranges = defaultdict(list)
    fsdp_copies = defaultdict(list)
    host_sync = []
    allocator_calls = defaultdict(list)
    gpu = defaultdict(list)
    byte_counts = defaultdict(int)
    by_phase = defaultdict(lambda: defaultdict(list))
    for event in events:
        name = event.get("name", "")
        if event.get("cat") == "user_annotation" and name.startswith("actor."):
            action = name.removeprefix("actor.")
            if action in HOST:
                start = (event["ts"] - origin) / 1e6
                host[action].append((start, start + event["dur"] / 1e6))
        if event.get("cat") == "user_annotation":
            for prefix, copy in (("FSDP::post_backward_reduce", "grad_d2h"),
                                 ("FSDP::all_gather", "param_h2d")):
                if name == prefix or name.startswith((prefix + " (", prefix + " [")):
                    start = (event["ts"] - origin) / 1e6
                    fsdp_ranges[copy, event["tid"]].append((start, start + event["dur"] / 1e6))
        if event.get("cat") in {"cuda_runtime", "cuda_driver"}:
            start = (event["ts"] - origin) / 1e6
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                launches[correlation] = (start, event["tid"])
            if name in {
                "cudaEventSynchronize", "cudaStreamSynchronize", "cudaDeviceSynchronize",
                "cuEventSynchronize", "cuStreamSynchronize", "cuCtxSynchronize",
            }:
                host_sync.append((start, start + event["dur"] / 1e6))
            if name.startswith(("cudaMalloc", "cudaFree", "cuMemCreate", "cuMemMap", "cuMemUnmap",
                                "cuMemAlloc", "cuMemFree", "cuMemRelease", "cuMemSetAccess")):
                allocator_calls[name].append((start, start + event["dur"] / 1e6))
    for event in events:
        kind = gpu_kind(event)
        if kind is None:
            continue
        start = (event["ts"] - origin) / 1e6
        span = clipped([(start, start + event["dur"] / 1e6)], 0, limit)
        if not span:
            continue
        gpu[kind].extend(span)
        args = event.get("args", {})
        byte_counts[kind] += int(args.get("bytes", args.get("Bytes", 0)) or 0)
        launcher = launches.get(args.get("correlation"))
        if launcher is None:
            continue
        launch, thread = launcher
        if kind in {"h2d", "d2h"}:
            copy = "param_h2d" if kind == "h2d" else "grad_d2h"
            if any(start <= launch < end for start, end in fsdp_ranges[copy, thread]):
                fsdp_copies[copy].extend(span)
        for phase in PHASES:
            if any(start <= launch < end for start, end in host[phase]):
                by_phase[phase][kind].extend(span)
                break

    compute = gpu["compute"]
    if not compute or not host["backward"]:
        raise ValueError(f"Missing GPU or backward coverage in {path.name}")
    active_gpu = merged([span for spans in gpu.values() for span in spans])
    allocator_spans = clipped([span for spans in allocator_calls.values() for span in spans], 0, limit)
    comm = [*gpu["all_gather"], *gpu["reduce_scatter"], *gpu["nccl_other"]]
    host_copies = [*gpu["h2d"], *gpu["d2h"]]
    phase_idle = {phase: max(0., duration(host[phase]) - overlap(host[phase], active_gpu))
                  for phase in ("forward", "backward", "adamw")}
    phase_sync = {phase: max(0., overlap(host[phase], host_sync))
                  for phase in ("forward", "backward", "param_h2d", "param_d2h", "optimizer_scope")}
    bins = 100
    bin_width = limit / bins
    occupancy = {}
    for key, spans in gpu.items():
        disjoint = merged(spans)
        occupancy[key] = [
            round(min(1., sum(b - a for a, b in clipped(disjoint, i * bin_width, (i + 1) * bin_width)) / bin_width), 3)
            for i in range(bins)
        ]
    return {
        "trace_s": limit,
        "gpu_s": {k: duration(gpu[k]) for k in GPU},
        "gpu_outside_compute_s": {k: max(0., duration(gpu[k]) - overlap(gpu[k], compute)) for k in GPU if k != "compute"},
        "gpu_active_s": duration(active_gpu),
        "nccl_outside_compute_s": max(0., duration(comm) - overlap(comm, compute)),
        "host_copies_outside_compute_s": max(0., duration(host_copies) - overlap(host_copies, compute)),
        "gpu_bytes": dict(byte_counts),
        "gpu_occupancy": occupancy,
        "fsdp_copy_s": {kind: duration(spans) for kind, spans in fsdp_copies.items()},
        "gpu_by_launch_phase_s": {
            phase: {kind: duration(spans) for kind, spans in kinds.items()}
            for phase, kinds in by_phase.items()
        },
        "cpu_adamw_gpu_idle_s": phase_idle["adamw"],
        "phase_gpu_idle_s": phase_idle,
        "phase_cuda_sync_s": phase_sync,
        "allocator_api_s": duration(allocator_spans),
        "allocator_gpu_idle_s": max(0., duration(allocator_spans) - overlap(allocator_spans, active_gpu)),
        "allocator_by_api_s": {name: duration(clipped(spans, 0, limit)) for name, spans in allocator_calls.items()},
        "allocator_by_phase_s": {phase: max(0., overlap(allocator_spans, host[phase]))
                                 for phase in ("forward", "backward", "adamw")},
    }


def captured_task(directory, env):
    events = [
        json.loads(line)
        for path in (directory / env / "trace").glob("events-*.jsonl")
        for line in path.read_text().splitlines()
        if line
    ]
    accepted = next(e for e in events if e["event"] == "group_judged" and not e["filtered"])
    submitted = next(e for e in events if e["event"] == "group_submit" and e["group"] == accepted["group"])
    task = submitted["task"]
    return {
        "task": {k: task[k] for k in ("suite", "task_id", "trial_id", "task_name", "layout_id", "layout_set")
                 if k in task},
        "rewards": accepted["rewards"],
    }


def collect_case(root, case):
    env, mode = case.split("-")
    ranks = 4 if mode == "async" else 8
    case_data = {}
    for kind in ("light", "trace"):
        directory = root / case / kind
        if (directory / "exit").read_text().strip() != "0":
            raise ValueError(f"{case}/{kind} did not complete")
        rows = []
        for rank in range(ranks):
            row = json.loads((directory / f"rank-{rank}.json").read_text())
            if row["rank"] != rank or not math.isfinite(row["grad_norm"]) or row["grad_norm"] <= 0:
                raise ValueError(f"{case}/{kind} has no valid update on rank {rank}")
            if kind == "trace":
                row.update(trace_summary(directory / f"rank-{rank}.trace.json.gz"))
            rows.append(row)
        case_data[kind] = rows
        case_data[f"{kind}_allocation_warnings"] = (directory / "driver.log").read_text().count(
            "expandable_segments: memory mapping failed with OOM"
        )
    capture = root / f"{env}-capture"
    batch = capture / "actor-batch.pt"
    digest = hashlib.sha256()
    with batch.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    case_data["batch_sha256"] = digest.hexdigest()
    case_data["capture"] = captured_task(capture, env)
    return case_data


def collect(root):
    with ProcessPoolExecutor(max_workers=len(CASES)) as pool:
        bundle = dict(zip(CASES, pool.map(collect_case, repeat(root), CASES), strict=True))
    for env in ("libero", "robodojo"):
        cases = [bundle[f"{env}-{mode}"] for mode in ("async", "serial")]
        tokens = [tuple(t for row in c[kind] for t in row["input_tokens"])
                  for c in cases for kind in ("light", "trace")]
        if len(set(tokens)) != 1 or len(tokens[0]) != 8:
            raise ValueError(f"{env} runs did not replay the same eight input sequences")
    return bundle


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(str(h))}</th>' for h in headers)
    body = []
    for name, values in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        body.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def host_time(row, stage):
    return duration([(start, end) for name, start, end in row["ranges"] if name == stage])


def timeline(row):
    limit = row["trace_s"]
    lanes = []
    for stage, color in zip(HOST, COLORS, strict=True):
        bars = []
        for name, start, end in row["ranges"]:
            if name == stage:
                title = f"{HOST[stage]} {start:.2f}–{end:.2f}s"
                bars.append(f'<b class="fr-bar" title="{title}" '
                            f'style="left:{100*start/limit:.4f}%;width:{100*(end-start)/limit:.4f}%;background:{color}"></b>')
        if bars:
            lanes.append(f'<div class="fr-lane"><span>{HOST[stage]}</span><div>{"".join(bars)}</div></div>')
    for stage, label in GPU.items():
        if stage not in row["gpu_occupancy"]:
            continue
        bars = []
        occupancy = row["gpu_occupancy"][stage]
        bin_width = 100 / len(occupancy)
        for i, activity in enumerate(occupancy):
            if activity:
                title = f"{label} {limit*i/len(occupancy):.2f}s · 活动占比 {activity:.0%}"
                bars.append(f'<b class="fr-bar" title="{title}" style="left:{i*bin_width:.4f}%;'
                            f'width:{bin_width:.4f}%;background:#257b77;opacity:{0.15+activity*.85:.3f}"></b>')
        lanes.append(f'<div class="fr-lane"><span>GPU · {label}</span><div>{"".join(bars)}</div></div>')
    axis = "".join(f"<span>{limit*i/5:.0f}s</span>" for i in range(6))
    return f'<div class="fr-time"><div class="fr-axis">{axis}</div>{"".join(lanes)}</div>'


def render(bundle):
    baselines = {case: max(bundle[case]["light"], key=lambda r: r["update_s"]) for case in CASES}
    traced = {case: max(bundle[case]["trace"], key=lambda r: r["update_s"]) for case in CASES}

    def fmt(value):
        return f"{value:.2f}"

    rows = [
        ("Actor 更新墙钟，秒", [fmt(r["update_s"]) for r in baselines.values()]),
        ("Trace 运行墙钟，秒", [fmt(r["update_s"]) for r in traced.values()]),
        ("轻量计时最慢 rank", [r["rank"] for r in baselines.values()]),
        ("Trace 最慢 rank", [r["rank"] for r in traced.values()]),
        ("显存映射重试警告数 · 轻量 / Trace", [
            f"{bundle[c]['light_allocation_warnings']} / {bundle[c]['trace_allocation_warnings']}" for c in CASES
        ]),
        ("FSDP2 分片数", [r["fsdp_size"] for r in baselines.values()]),
        ("AdamW 梯度设备", [", ".join(r["adamw_gradient_devices"]) for r in baselines.values()]),
        ("延迟加载 AdamW 状态", ["开启" if r["optimizer_offload_step"] else "关闭" for r in baselines.values()]),
        ("8 局输入 token", [sum(sum(r["input_tokens"]) for r in bundle[c]["light"]) for c in CASES]),
        ("8 局有效 loss token", [sum(r["loss_tokens"] for r in bundle[c]["light"]) for c in CASES]),
        ("单卡峰值已分配 / 已预留，GiB", [
            f"{max(r['allocated_gib'] for r in bundle[c]['light']):.2f} / "
            f"{max(r['reserved_gib'] for r in bundle[c]['light']):.2f}" for c in CASES
        ]),
    ]
    host_rows = [(label, [fmt(host_time(row, k)) if any(n == k for n, *_ in row["ranges"]) else "—"
                         for row in baselines.values()]) for k, label in HOST.items()]
    host_rows.append(("其他调用或等待", [
        fmt(max(0., r["update_s"] - duration([(a, b) for n, a, b in r["ranges"] if n in HOST])))
        for r in baselines.values()
    ]))
    gpu_rows = [
        ("所有 GPU 活动区间并集", [fmt(r["gpu_active_s"]) for r in traced.values()]),
        ("CPU 侧 CUDA 显存分配、映射及释放", [fmt(r["allocator_api_s"]) for r in traced.values()]),
        ("　其中 GPU 无活动", [fmt(r["allocator_gpu_idle_s"]) for r in traced.values()]),
        ("　其中前向调用窗内", [fmt(r["allocator_by_phase_s"]["forward"]) for r in traced.values()]),
        ("H→D 拷贝量，GiB", [fmt(r["gpu_bytes"].get("h2d", 0) / (1 << 30)) for r in traced.values()]),
        ("D→H 拷贝量，GiB", [fmt(r["gpu_bytes"].get("d2h", 0) / (1 << 30)) for r in traced.values()]),
    ]
    for key, label in GPU.items():
        gpu_rows.append((label, [fmt(r["gpu_s"][key]) for r in traced.values()]))
        if key != "compute":
            gpu_rows.append(("　其中未与计算内核重叠", [fmt(r["gpu_outside_compute_s"][key]) for r in traced.values()]))
    for phase, kind, label in (
        ("forward", "compute", "前向提交的计算内核"),
        ("backward", "compute", "反向提交的计算内核"),
        ("adamw", "compute", "AdamW 提交的计算内核"),
        ("forward", "h2d", "前向提交的 H→D"),
        ("backward", "d2h", "反向提交的 D→H"),
        ("param_h2d", "h2d", "训练入口参数 H→D"),
        ("optim_d2h", "d2h", "优化器状态写回 D→H"),
    ):
        gpu_rows.append((label, [
            fmt(r["gpu_by_launch_phase_s"].get(phase, {}).get(kind, 0.)) for r in traced.values()
        ]))
    gpu_rows.extend([
        ("FSDP 参数准备 H→D", [fmt(r["fsdp_copy_s"].get("param_h2d", 0.)) for r in traced.values()]),
        ("FSDP 梯度回 CPU D→H", [fmt(r["fsdp_copy_s"].get("grad_d2h", 0.)) for r in traced.values()]),
        ("NCCL 并集未与计算重叠", [fmt(r["nccl_outside_compute_s"]) for r in traced.values()]),
        ("H↔D 拷贝并集未与计算重叠", [fmt(r["host_copies_outside_compute_s"]) for r in traced.values()]),
    ])
    for phase, label in (("forward", "前向"), ("backward", "反向")):
        gpu_rows.append((f"{label}调用内 GPU 无活动", [fmt(r["phase_gpu_idle_s"][phase]) for r in traced.values()]))
        gpu_rows.append((f"{label}调用内 CPU 侧 CUDA 同步", [fmt(r["phase_cuda_sync_s"][phase]) for r in traced.values()]))
    gpu_rows.append(("CPU AdamW 调用内 GPU 空闲", [
        fmt(traced[c]["cpu_adamw_gpu_idle_s"]) if c.endswith("async") else "—" for c in CASES
    ]))
    details = []
    for case in CASES:
        capture = bundle[case]["capture"]
        task = capture["task"]
        if "suite" in task:
            label = f"{task['suite']} / 任务 {task['task_id']} / 初始状态 {task['trial_id']}"
        else:
            label = f"{task['task_name']} / 布局集 {task['layout_set']} / 布局 {task['layout_id']}"
        rewards = "、".join(f"{r:g}" for r in capture["rewards"])
        rows_by_rank = []
        for light, trace in zip(bundle[case]["light"], bundle[case]["trace"], strict=True):
            rows_by_rank.append((f"Rank {light['rank']}", [
                fmt(light["update_s"]), fmt(trace["update_s"]), sum(light["input_tokens"]), light["loss_tokens"],
                fmt(light["allocated_gib"]), fmt(light["reserved_gib"]), fmt(light["grad_norm"]),
                light["optimizer_states_before"], light["optimizer_states_after"],
                ", ".join(light["optimizer_state_devices_after"]),
            ]))
        details.append(f'''      <h3>{CASES[case]}</h3>
      <p class="note">{escape(label)}，同组奖励 {rewards}。</p>
      {timeline(traced[case])}
      {table(["训练 rank", "轻量墙钟", "Trace 墙钟", "输入 token", "Loss token", "峰值分配 GiB", "峰值预留 GiB", "梯度范数", "更新前状态项", "更新后状态项", "更新后状态位置"], rows_by_rank)}''')

    observations = []
    for case, label in CASES.items():
        light, trace = baselines[case], traced[case]
        top = max(("forward", "backward", "grad_clip", "param_h2d", "param_d2h", "optimizer_scope"),
                  key=lambda stage: host_time(light, stage))
        adamw = host_time(light, "adamw")
        if case.endswith("async"):
            optimizer = f"CPU AdamW 调用 {adamw:.1f} 秒，详细运行的对应窗内 GPU 空闲 {trace['cpu_adamw_gpu_idle_s']:.1f} 秒。"
        else:
            optimizer = (
                f"GPU AdamW 的 host 调用 {adamw:.1f} 秒，参数上卡与下卡分别为 "
                f"{host_time(light, 'param_h2d'):.1f} 和 {host_time(light, 'param_d2h'):.1f} 秒。"
            )
        allocator_note = ""
        if trace["allocator_gpu_idle_s"] >= 1:
            api = max(trace["allocator_by_api_s"], key=trace["allocator_by_api_s"].get)
            allocator_note = (
                f"分配器 API 调用中有 {trace['allocator_gpu_idle_s']:.1f} 秒 GPU 无活动，"
                f"记录最长的 API 为 <code>{escape(api)}</code>。"
            )
        observations.append(
            f"<li><strong>{label}</strong> · 最长的已标记 host 阶段是{HOST[top]} "
            f"{host_time(light, top):.1f} 秒。{optimizer} "
            f"NCCL 和 H↔D 未与计算重叠的区间各为 {trace['nccl_outside_compute_s']:.1f} 和 "
            f"{trace['host_copies_outside_compute_s']:.1f} 秒。{allocator_note}</li>"
        )
    findings = "".join(observations)
    header = ["项目", *CASES.values()]
    details_html = "\n".join(details)
    return f'''    <section id="actor-update-results">
      <h2>补测实测 · 四组 Actor 更新耗时拆分</h2>
      <p>每个环境抓取一组真实入训的 8 条轨迹，同一环境的两种配置重放同一份张量。每组从 Fast-RUA-27B-SFT <code>00c03a17</code> 各执行一次轻量计时和一次 CPU / CUDA trace。保留原有 FSDP2、梯度计算和 AdamW 路径，在线采样、环境和权重同步不计入，串行数据对应 vLLM 释放显存后的训练阶段。H20 互联为 NV18，4 卡模式沿用同一 NUMA 域的训练卡，8 卡覆盖两个 NUMA 域。</p>
      {table(header, rows)}
      <h3>最慢 rank 的调用拆分 · 轻量运行，秒</h3>
      {table(header, host_rows)}
      <p class="note">前向和反向为 host 调用的墙钟，含提交内核、同步等待和首次编译等可能开销。CPU AdamW 对应 CPU 更新，GPU AdamW 调用墙钟包括 GPU 操作提交。优化器更新范围含 AdamW，启用延迟状态 offload 时同样包含状态搬入和写回。其他调用或等待为总墙钟减去已标记调用区间的并集，可能包括分批、归约指标和同步。</p>
      <h3>最慢 rank 的 GPU 活动 · Trace，秒</h3>
      {table(header, gpu_rows)}
      <p class="note">CUDA 行按每种事件区间取并集，行之间可以重叠。未与计算重叠表示对应 rank 在这些区间没有计算内核活动，仍可能与其他 GPU 操作重叠。AdamW 内 GPU 空闲量取自 CPU 更新调用的时间窗。这些观察量用于定位等待，移除 offload 后的加速需要同配置对照。带阶段名的拷贝通过 CUDA 启动调用关联。FSDP 梯度回 CPU 单独按 PyTorch 的后向归约区间识别，它是反向 D→H 的子集。GPU 无活动区间便于定位发射断档；CPU 侧同步只计可识别的 CUDA 同步调用。下方时间轴使用详细运行，GPU 行的颜色深浅为每个时间格的活动占比。</p>
      <h3>各配置的瓶颈</h3>
      <ul>{findings}</ul>
      <p class="note">本轮从 SFT 初始化，表内按 rank 列出更新前后的优化器状态数。首步的 AdamW 状态分配和写回可能和状态已存在的更新不同。每个模式各做一次轻量和一次详细运行，两次墙钟差异也会受首次编译和缓存影响。</p>
      <p class="note">各 rank 的相对时间与 CUDA 区间统计见 <a href="actor-update-profile.json">结构化摘要</a>。显存为进程的 PyTorch allocator 峰值。原始压缩 trace 按 <code>配置/trace/rank-N.trace.json.gz</code> 归档，包含图像的训练 batch 保存在实验机。</p>
{details_html}
    </section>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.collect:
        print(json.dumps(collect(args.collect), ensure_ascii=False, separators=(",", ":")))
        return
    if not args.events or not args.html:
        parser.error("specify --collect or both --events and --html")
    html = args.html.read_text()
    html = re.sub(r'\n*    <section id="actor-update-results">.*?    </section>\n', "\n", html, flags=re.S)
    section = render(json.loads(args.events.read_text()))
    args.html.write_text(html.replace("  </main>", section + "  </main>", 1))


if __name__ == "__main__":
    main()
