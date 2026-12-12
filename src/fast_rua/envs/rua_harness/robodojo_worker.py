"""Isaac-process endpoint for the Fast-RUA RoboDojo training adapter."""
from __future__ import annotations

import os
import sys
import time
import traceback

import numpy as np

from fast_rua.envs.robodojo.env import RoboDojoEnv
from fast_rua.envs.rua_harness.robodojo_wire import read_message, write_message


def observation(scene, raw):
    env = scene.env
    views = {}
    for key in scene.CAMERA_NAME_BY_KEY:
        color = np.asarray(raw["vision"][key]["color"], dtype=np.uint8)[..., :3]
        views[key] = {"color": color.tobytes(), "shape": color.shape}
    state = {
        key: np.asarray(value).reshape(-1).tolist()
        for key, value in raw["state"].items() if key.endswith(("arm_joint_state", "ee_joint_state", "ee_pose"))
    }
    instruction = raw["instruction"]
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0]
    return {
        "state": state,
        "vision": views,
        "instruction": str(instruction),
        "additional_info": {"rua_harness": {
            "task_name": scene.task, "eval_seed": scene.layout_set, "layout": scene.layout_id,
            "step": int(env.take_action_cnt[0]), "step_limit": int(env.step_lim),
        }},
    }


def verdict(scene, finished=False):
    env = scene.env
    unstable = scene.scene_broken or 0 in env.unstable_envs
    terminal = bool(env.end_flag[0])
    if not (finished or unstable or terminal):
        return None
    return {"success": terminal and bool(env.success[0]) and not unstable,
            "failure": "unstable" if unstable else None,
            "step": int(env.take_action_cnt[0]), "step_limit": int(env.step_lim)}


def serve(output):
    scene = None
    try:
        while True:
            try:
                req = read_message(sys.stdin.buffer)
            except EOFError:
                return
            try:
                start = time.monotonic()
                op = req["op"]
                if op == "ping":
                    reply = {"ready": True}
                elif op == "open":
                    if scene is not None:
                        raise RuntimeError("previous RoboDojo episode is still open")
                    scene = RoboDojoEnv(**req["env"])
                    scene.open_profile = {} if "profile_id" in req else None
                    scene.open()
                    reply = {"observation": observation(scene, scene.observation)}
                    if scene.open_profile is not None:
                        reply["profile_open_parts"] = scene.open_profile
                elif op == "action":
                    from src.eval_client.physx_warning_monitor import PhysXBrokenError

                    try:
                        scene.env.take_action({key: np.asarray(values, dtype=np.float32)
                                               for key, values in req["action"].items()})
                        scene.env.is_episode_end()
                        if scene.env.end_flag[0]:
                            scene.env.is_episode_end()
                    except PhysXBrokenError:
                        scene.scene_broken = True
                    outcome = verdict(scene)
                    reply = {"verdict": outcome}
                    if outcome is None:
                        reply["observation"] = observation(scene, scene._observe())
                elif op == "finish":
                    reply = {"verdict": verdict(scene, finished=True)}
                elif op == "close":
                    if scene is not None:
                        scene.close()
                        scene = None
                    reply = {"closed": True}
                else:
                    raise ValueError(f"unsupported RoboDojo operation: {op}")
                if "profile_id" in req:
                    reply["profile_service_s"] = time.monotonic() - start
                write_message(output, reply)
            except Exception as exc:
                traceback.print_exc()
                write_message(output, {"error": f"{type(exc).__name__}: {exc}"})
                return
    finally:
        if scene is not None:
            scene.close()


if __name__ == "__main__":
    # Omniverse and RoboDojo may print to stdout. Keep the pipe for responses only.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        with RoboDojoEnv.process_context(sys.argv[1:]):
            serve(output)
