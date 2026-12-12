"""Run the Fast-RUA Python-action harness against a RoboDojo App over SSH."""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fast_rua.envs.rua_harness.env import RuaHarnessLiberoEnv
from fast_rua.sim.env import EpisodeLost


class RemoteRoboDojoBridge:
    """Sequential joint commands to a persistent, dedicated Isaac App."""

    def __init__(self, process):
        self.process = process
        self.verdict = self.failure = None
        self.seq = 0
        self.observation = None
        self.remote_wait_s = 0.0

    def request(self, op, **fields):
        from .robodojo_wire import read_message, write_message

        start = time.monotonic()
        profile = getattr(self, "profile_rpc", None)
        if profile is not None:
            wall_start, call_id = time.time(), uuid4().hex
            fields["profile_id"] = call_id
        try:
            write_message(self.process.stdin, {"op": op, **fields})
            reply = read_message(self.process.stdout)
        except (EOFError, OSError, ValueError) as exc:
            self.failure = f"RoboDojo transport ended while processing {op}: {exc}"
            raise EpisodeLost(self.failure) from exc
        finally:
            self.remote_wait_s += time.monotonic() - start
        if profile is not None:
            profile(op, wall_start, call_id, reply.get("profile_service_s"), reply.get("profile_open_parts"))
        if "error" in reply:
            self.failure = reply["error"]
            raise EpisodeLost(self.failure)
        return reply

    def open(self, args, *, profile_rpc=None):
        self.verdict = self.failure = None
        self.profile_rpc = profile_rpc
        self.seq = 0
        self.remote_wait_s = 0.0
        self.observation = self.request("open", env=args)["observation"]

    def latest(self):
        return self.seq, self.observation

    @property
    def over(self):
        return self.verdict is not None

    def timing(self):
        return {"simulator_wait_s": self.remote_wait_s}

    def act(self, action):
        from rua_harness.motion.driver import EpisodeOver

        if self.over:
            raise EpisodeOver(self.verdict)
        reply = self.request("action", action={key: list(map(float, values)) for key, values in action.items()})
        if reply.get("verdict") is not None:
            self.verdict = reply["verdict"]
            if self.verdict.get("failure"):
                raise EpisodeLost(f"RoboDojo rejected an unstable episode: {self.verdict['failure']}")
            raise EpisodeOver(self.verdict)
        self.seq += 1
        self.observation = reply["observation"]
        return self.latest()

    def finish(self):
        if not self.over:
            self.verdict = self.request("finish")["verdict"]

    def wait_verdict(self, timeout):
        return self.verdict


class RuaHarnessRoboDojoEnv(RuaHarnessLiberoEnv):
    """Native GRPO rollout with the same Python tools as the RoboDojo evaluation."""
    SERVER_RESOURCES = {"num_cpus": 1}
    START_TIMEOUT_S = 3600
    OPEN_TIMEOUT_S = 900
    STEP_TIMEOUT_S = 1800
    CAMERAS = ("head", "left_wrist", "right_wrist")
    bridge = None

    @classmethod
    def server_n(cls, config, cluster_resources):
        if int(config["server_n"]) != 1 or cluster_resources.get("CPU", 0) < 1:
            raise ValueError("Configure one RoboDojo bridge server with an App for each listed GPU")
        return 1

    @classmethod
    def session_cap(cls, config):
        return len(config["simulator_gpus"])

    @classmethod
    def setup_env(cls, context):
        from fast_rua.sim.process import SimulatorProcess

        root = Path(os.environ["RUA_HARNESS_ROOT"])
        config = context.config
        gpus = list(map(int, config["simulator_gpus"]))
        if not gpus or len(set(gpus)) != len(gpus):
            raise ValueError("RoboDojo simulator GPUs must be distinct")
        variables = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(root / "src"), os.environ.get("PYTHONPATH", ""))),
            "RUA_HARNESS_RECORDS": str(context.log_dir / "episodes"),
            "RUA_HARNESS_NATIVE_XML": "1",
            "RUA_HARNESS_RL_MAX_TURNS": str(config.get("max_turns", 30)),
            "RUA_HARNESS_RL_BUDGET_S": str(config.get("budget_s", 1800)),
            "RUA_HARNESS_CPU_RENDER": "0",
        }
        processes = [
            SimulatorProcess(f"robodojo-g{gpu}", cls, os.environ["RUA_HARNESS_PYTHON"],
                             [str(gpu)], variables, root, context.log_dir)
            for gpu in gpus
        ]
        return processes, min(len(processes), 4)

    @classmethod
    @contextmanager
    def process_context(cls, context_args):
        gpu, = context_args
        command = [
            "ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=10",
            "-oServerAliveInterval=15", "-oServerAliveCountMax=3", os.environ["ROBODOJO_BRIDGE_HOST"],
            shlex.join([os.environ["ROBODOJO_BRIDGE_LAUNCHER"], str(int(gpu))]),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            cls.bridge = RemoteRoboDojoBridge(process)
            try:
                cls.bridge.request("ping")
                yield
            finally:
                cls.bridge = None
                process.stdin.close()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=15)

    @classmethod
    def task_name(cls, env_args):
        return env_args["task_name"]

    def __init__(self, task_name, config_name, layout_set, layout_id, random_seed):
        super().__init__("robodojo", 0, 0)
        self.task, self.instruction_type = task_name, "default"
        self.trial_id = int(layout_id)
        self.env_args = dict(task_name=task_name, config_name=config_name, layout_set=int(layout_set),
                             layout_id=self.trial_id, random_seed=int(random_seed))

    def make_session(self):
        from rua_harness.xpl.session import RoboDojoSession

        class Session(RoboDojoSession):
            @property
            def failure(self):
                return self.bridge.failure

            def close(self):
                if self.bridge.failure is None:
                    self.bridge.request("close")

        profile = self.trace_rpc if os.environ.get("FAST_RUA_TRACE_DIR") else None
        self.bridge.open(self.env_args, profile_rpc=profile)
        return Session(self.bridge, {"task_name": self.task, "eval_seed": self.env_args["layout_set"],
                                     "layout": self.trial_id})

    def harness_prompt(self):
        from rua_harness.runtime.card import system_prompt

        return system_prompt("robodojo", self.session.prompt_variant())
