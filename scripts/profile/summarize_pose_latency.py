"""Summarize same-host PEAR and Fast-RUA observation-to-pose traces."""
import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return sorted((json.loads(line) for line in path.read_text().splitlines()), key=lambda row: row["ns"])


def find(rows, event, **fields):
    return next((row for row in rows if row["event"] == event and all(
        row.get(key) == value for key, value in fields.items()
    )), None)


def seconds(start, end):
    if start is None or end is None:
        return None
    elapsed = (end["ns"] - start["ns"]) / 1e9
    if elapsed < 0:
        raise ValueError(f"Out-of-order events: {start['event']} and {end['event']}")
    return elapsed


def matched_spans(rows, start_name, end_name, **fields):
    start = None
    for row in rows:
        if not all(row.get(key) == value for key, value in fields.items()):
            continue
        if row["event"] == start_name:
            start = row
        elif row["event"] == end_name and start is not None:
            yield start, row
            start = None


def fast_first_motion(rows):
    candidate = None
    after_candidate = []
    for row in rows:
        if row["event"] == "pose_candidate":
            candidate, after_candidate = row, []
        elif candidate is not None:
            after_candidate.append(row)
            if row["event"] == "pose_result":
                if row["moved"] and not row["dry_run"] and find(after_candidate, "control"):
                    return candidate, after_candidate
                candidate = None
    return None, []


def pear_records(path):
    episode = path.with_suffix("") / "events.jsonl"
    if not episode.exists():
        return {}, {}
    rows = [json.loads(line) for line in episode.read_text().splitlines()]
    first = next((row for row in rows if row["phase"] == "turn" and row["turn"] == 0), {})
    end = next((row for row in reversed(rows) if row["phase"] == "episode_end"), {})
    return first, end


def summarize(path, fast):
    rows = load(path)
    obs = find(rows, "observation_received", turn=0)
    first_submit = find(rows, "model_submit")
    first_reply = find(rows, "tool_generated")
    decisions = [seconds(start, end) for start, end in matched_spans(rows, "model_submit", "tool_generated")]
    if fast:
        pose, action = fast_first_motion(rows)
        planning = find(action, "motion_plan_start")
        plan_done = find(action, "motion_plan_end")
        control = find(action, "control")
        finished = find(action, "motion_end")
        result = find(action, "pose_result")
        next_frame = None
        if result:
            for row in rows:
                if row["ns"] <= result["ns"]:
                    continue
                if row["event"] == "control":
                    break
                if row["event"] == "image_attached":
                    next_frame = row
                    break
        output = find(rows, "model_first_output")
        first_output_s = seconds(first_submit, output) if first_reply and output and output["ns"] <= first_reply["ns"] else None
    else:
        pose = find(rows, "pose_ready")
        action = [r for r in rows if pose and r["ns"] >= pose["ns"]]
        planning = None
        plan_done = pose
        control = find(action, "first_control")
        finished = find(action, "motion_end")
        result = finished
        next_frame = next((r for r in action if r["event"] == "observation_received" and r["images"]), None)
        first_output_s = first_reply.get("ttft_s") if first_reply else None

    before_pose = [row for row in rows if pose and row["ns"] < pose["ns"]]
    first_decision_s = seconds(first_submit, first_reply)
    tool_source = find(reversed(before_pose), "tool_generated")
    valid_pose = pose if control else None
    tool_measure = {}
    for name in ("find", "measure", "look", "to_world"):
        spans = list(matched_spans(before_pose, "robot_call_start", "robot_call_end", name=name))
        tool_measure[name] = {"calls": len(spans), "s": sum(seconds(a, b) for a, b in spans)}
    parsed = find(rows, "tool_parsed")
    parsed_final = find(reversed(before_pose), "tool_parsed")
    last_python_start = find(reversed(before_pose), "python_start")
    reset_end = find(rows, "scene_open_end")
    replay_end = find(rows, "replay_end")
    model_spans = list(matched_spans(before_pose, "model_submit", "tool_generated"))
    pear_first, pear_end = ({}, {}) if fast else pear_records(path)
    usage = parsed.get("usage", {}) if parsed else {}
    return {
        "trial": int(path.stem.split("-")[-1]),
        "images_initial": obs.get("images") if obs else None,
        "input_preparation_s": seconds(obs, first_submit),
        "first_output_s": first_output_s,
        "first_response_remainder_s": first_decision_s - first_output_s if (
            first_output_s is not None and first_decision_s is not None and first_output_s <= first_decision_s
        ) else None,
        "first_decision_s": first_decision_s,
        "first_response_tokens": usage.get("completion") if fast else pear_first.get("output_tokens"),
        "first_thinking_tokens": usage.get("reasoning") if fast else pear_first.get("thinking_tokens"),
        "pear_end": pear_end.get("reason"),
        "all_decisions_s": decisions,
        "first_reply_to_pose_s": seconds(first_reply, valid_pose),
        "last_reply_to_pose_s": seconds(tool_source, valid_pose),
        "controls_before_pose": sum(r["event"] == "control" for r in before_pose) if fast else 0,
        "policy_turns_through_pose": sum(r["event"] == "tool_generated" for r in before_pose),
        "policy_time_through_pose_s": sum(seconds(a, b) for a, b in model_spans) if valid_pose else None,
        "additional_policy_s": sum(seconds(a, b) for a, b in model_spans[1:]) if valid_pose else None,
        "tool_parse_s": seconds(tool_source, parsed_final) if tool_source else None,
        "motion_python_to_pose_s": seconds(last_python_start, valid_pose) if fast else None,
        "target_transform_s": seconds(replay_end, valid_pose) if not fast else None,
        "robot_tools_through_pose": tool_measure,
        "scene_open_s": seconds(find(rows, "scene_open_start"), reset_end),
        "replay_s": seconds(reset_end, replay_end),
        "pose_to_control_s": seconds(valid_pose, control),
        "motion_plan_s": seconds(planning, plan_done) if fast else None,
        "control_to_motion_end_s": seconds(control, finished),
        "render_s": seconds(find(action, "render_start"), find(action, "render_end")),
        "motion_end_to_next_frame_s": seconds(finished, next_frame),
        "obs_to_pose_s": seconds(obs, valid_pose),
        "obs_to_control_s": seconds(obs, control),
        "obs_to_motion_end_s": seconds(obs, finished),
        "obs_to_next_frame_s": seconds(obs, next_frame),
        "native_steps": (sum(row["event"] == "control" for row in action) if fast else result.get("steps")) if result else None,
        "outcome": (result["reached"] if fast else result["outcome"]) if result else None,
        "pose": valid_pose.get("position_m") if valid_pose else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing fast-seed-N.jsonl and pear-trial-N.jsonl")
    args = parser.parse_args()
    summary = {}
    for name, pattern in (("fast", "fast-seed-*.jsonl"), ("pear", "pear-trial-*.jsonl")):
        trials = [summarize(path, name == "fast") for path in sorted(args.directory.glob(pattern))]
        values = [value for row in trials for value in row["all_decisions_s"]]
        summary[name] = {"trials": trials, "decision_median_s": statistics.median(values) if values else None}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
