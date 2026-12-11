<div align="center">

# <img src="assets/logo.svg" width="32" height="42" align="absmiddle" alt="" /> Fast-RUA: Post-Training a Real-Time Robot-Use Agent

Official repository for **["Fast-RUA: Post-Training a Real-Time Robot-Use Agent"](https://arxiv.org/abs/2612.06021)**.

<a href="https://arxiv.org/abs/2612.06021"><img src="assets/badges/arxiv.svg" height="22" alt="arXiv: 2612.06021" /></a>
<a href="https://roboterax.github.io/Fast-RUA/"><img src="assets/badges/project-page.svg" height="22" alt="Project Page" /></a>
<a href="https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935"><img src="assets/badges/huggingface.svg" height="22" alt="Hugging Face" /></a>
<a href="https://www.modelscope.cn/collections/haodong123/Fast-RUA"><img src="assets/badges/modelscope.svg" height="22" alt="ModelScope" /></a>
<a href="https://roboterax.github.io/Fast-RUA/join/"><img src="assets/badges/wechat.svg" height="22" alt="Fast-RUA WeChat groups" /></a>

</div>

<!--
## News

- **[2026-12-10]** We released **Fast-RUA-SFT-Action-Reasoning**, a new simulation Action SFT dataset with concise reasoning before tool calls, on [Hugging Face](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) and [ModelScope](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning).
- **[2026-12-09] [Important Notice — Please `git pull`]** We unified `examples/eval/` and `serving/` into one-command **3D `rua_harness`** evaluation scripts with **non-thinking mode** (`enable_thinking=false`) and **DFlash2 speculative decoding** (`SPEC_METHOD=dflash`) enabled by default. **If you cloned the repo before commit [`351192a`](https://github.com/roboterax/Fast-RUA/commit/351192a) (Dec 9, 2026), please run `git pull`** — earlier README evaluation commands were already valid, whereas the older standalone `examples/eval/` scripts were separate Ray/veRL cluster recipes (`enable_thinking=true`, without DFlash2) that could be confused with the 3D `rua_harness` workflow and run much slower.
- **[2026-12-09]** We released the 50:50 VQA co-training teacher dataset **Fast-RUA-SFT-VQA** (`100,722` thinking-mode VQA turns filtered to `<= 8,192` answer tokens from FineVision & LLaVA-OneVision-1.5) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA).
- **[2026-12-07]** We released the simulation Action SFT dataset **Fast-RUA-SFT-Action** (33,932 train + 255 val concise decision turns across LIBERO/LIBERO-PRO, RoboCasa, RoboTwin 2.0, and RoboDojo) on [Hugging Face](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) and [ModelScope](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action), along with the unified episode-to-SFT exporter (`sft/scripts/export_episodes_to_sft.py`).
- **[2026-12-07]** We released **Fast-RUA-Qwen4-35B-A3B-SFT** on [Hugging Face](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) and [ModelScope](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT), with a higher RoboLab success rate and less than half the median inference latency of **Fast-RUA-27B-SFT**.
- **[2026-12-05]** We open-sourced the full Fast-RUA training/inference codebase and released all 5 model checkpoints (**27B-RL**, **27B-Real**, **27B-SFT**, **9B-SFT**, **4B-SFT**) on [Hugging Face](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935) and [ModelScope](https://www.modelscope.cn/collections/haodong123/Fast-RUA).
- **[2026-12-04]** Our [paper](https://arxiv.org/abs/2612.06021) and [project page](https://roboterax.github.io/Fast-RUA/) are now available.
-->

## Overview

We introduce **Fast-RUA**, a locally deployable robot-use agent built on an open-source Qwen model (**Qwen3.8-27B**).
Fast-RUA combines dedicated **3D perception tools**, **supervised fine-tuning on concise expert traces**, and **reinforcement learning in simulation** to make robot-use decisions in real time.

- **Real-time decisions.** The agent produces tool calls in less than one second.
- **Efficient post-training.** The LIBERO training curve reaches **88.76%** success after **30 RL updates in about 10 hours**.
- **Zero-shot transfer.** On held-out RoboLab tasks, LIBERO RL improves success from **42.1% after SFT to 50.8%**. Fast-RUA also transfers zero-shot to long-horizon, real-world tasks.

<p align="center">
  <a href="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp"><img src="https://roboterax.github.io/Fast-RUA/assets/paper/fast-rua-overview.webp" alt="Fast-RUA overview: simulation post-training, efficient robot-use decisions, and transfer to a physical robot." width="100%"></a>
</p>

See the [project page](https://roboterax.github.io/Fast-RUA/) for the method, experiments, and robot demonstrations.

## Features

- **Full SFT + Online RL Infrastructure for Different VLM Backbones**: End-to-end SFT and online RL post-training infrastructure supporting multiple VLM backbones and model scales (**Qwen3.8-27B**, **Qwen3.5-9B**, **Qwen3.5-4B**), designed to extend cleanly to additional VLM foundation models.
- **Unified 3D Perception & Control Harness (`harness/`)**: Shared Python 3D perception and control interface supporting multiple simulation environments and physical robot deployment.
- **Real-Time Local Serving (`serving/`)**: Production-ready local vLLM (`serve_vllm.sh`) with `<1 s` DFlash2 speculative decoding by default (`SPEC_METHOD=dflash|mtp|none`, `serve_dflash.py`) and a local capture gateway (`local_gateway.py`).

## Repository Structure

```text
Fast-RUA/
├── harness/        # 3D perception & control Python harness (`src/rua_harness`, SAM3, prompts, sim & FR3 backends)
├── sft/            # Concise robot-use SFT + 50:50 VQA co-training, data preparation, DeepSpeed configs
├── rl/             # Online GRPO RL & LIBERO/RoboLab evaluation launchers
├── serving/        # Local vLLM serving with <1s DFlash2 speculative decoding (default) / MTP / standard vLLM, gateway
├── src/            # Core distributed RL, rollout & environment engine (`fast_rua`)
├── 3rdparty/       # Third-party RL patches (verl, LMCache)
├── scripts/        # Environment installation, checkpoint export & Ray cluster utilities
├── examples/       # Base model training & benchmark evaluation examples
└── docs/           # Installation and quickstart guides
```

## Model Checkpoints

All Fast-RUA checkpoints are released in standard Hugging Face `safetensors` format (with `config.json` and tokenizer/processor files) on both **Hugging Face** ([Fast-RUA Collection](https://huggingface.co/collections/Haodong082399/fast-rua-6b13c0b0edd1cd05b2ad2935)) and **ModelScope** ([Fast-RUA Collection](https://www.modelscope.cn/collections/haodong123/Fast-RUA)):

| Model | Backbone | Training Stage | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- | :--- |
| **Fast-RUA-27B-RL** *(Recommended — Sim)* | Qwen3.8-27B | SFT + Online GRPO RL (LIBERO, 44 updates) | [Haodong082399/Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | [haodong123/Fast-RUA-27B-RL](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-RL) |
| **Fast-RUA-27B-Real** *(Recommended — Real FR3)* | Qwen3.8-27B | SFT + Custom Simulation Environments (for real FR3) | [Haodong082399/Fast-RUA-27B-Real](https://huggingface.co/Haodong082399/Fast-RUA-27B-Real) | [haodong123/Fast-RUA-27B-Real](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-Real) |
| **Fast-RUA-27B-SFT** | Qwen3.8-27B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-27B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-27B-SFT) | [haodong123/Fast-RUA-27B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-27B-SFT) |
| **Fast-RUA-Qwen4-35B-A3B-SFT** | Qwen4-35B-A3B | Concise SFT + 50:50 VQA Co-Training | [zhide730/Fast-RUA-Qwen4-35B-A3B-SFT](https://huggingface.co/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) | [zhide730/Fast-RUA-Qwen4-35B-A3B-SFT](https://www.modelscope.cn/models/zhide730/Fast-RUA-Qwen4-35B-A3B-SFT) |
| **Fast-RUA-9B-SFT** | Qwen3.5-9B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-9B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | [haodong123/Fast-RUA-9B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-9B-SFT) |
| **Fast-RUA-4B-SFT** | Qwen3.5-4B | Concise SFT + 50:50 VQA Co-Training | [Haodong082399/Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | [haodong123/Fast-RUA-4B-SFT](https://www.modelscope.cn/models/haodong123/Fast-RUA-4B-SFT) |

> **Note on Real-Robot Checkpoint (`Fast-RUA-27B-Real`)**: Compared with the simulation benchmark checkpoints (`Fast-RUA-27B-SFT` / `Fast-RUA-27B-RL`), the real-robot checkpoint extends the SFT stage with **11 custom-built simulation task families** aligned with physical Franka Research 3 camera viewpoints, kinematics, and long-horizon real-world tasks — see [`docs/real_robot.md`](docs/real_robot.md) for the full task list and FR3 deployment guide.

- **3D Perception Backbone**: [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3) (required for `robot.find` / `robot.measure` in `harness/`).
- **DFlash2 Draft Model** *(default for `<1 s` speculative decoding)*: [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (download locally and pass via `DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2`, or set `SPEC_METHOD=none` for standard vLLM without a draft model).

```bash
# Download from Hugging Face
huggingface-cli download Haodong082399/Fast-RUA-27B-RL --local-dir ./checkpoints/Fast-RUA-27B-RL
huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2

# Or download Fast-RUA checkpoints from ModelScope
modelscope download --model haodong123/Fast-RUA-27B-RL --local_dir ./checkpoints/Fast-RUA-27B-RL
```

## Datasets

| Dataset | Description | Hugging Face | ModelScope |
| :--- | :--- | :--- | :--- |
| **Fast-RUA-SFT-Action** | Action SFT data used in the paper | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-Action) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-Action) |
| **Fast-RUA-SFT-Action-Reasoning** | Action SFT data with concise reasoning before tool calls | [Download](https://huggingface.co/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) | [Download](https://www.modelscope.cn/datasets/zhide730/Fast-RUA-SFT-Action-Reasoning) |
| **Fast-RUA-SFT-VQA** | Teacher data for optional 50:50 VQA co-training | [Download](https://huggingface.co/datasets/Haodong082399/Fast-RUA-SFT-VQA) | [Download](https://www.modelscope.cn/datasets/haodong123/Fast-RUA-SFT-VQA) |

See [`sft/README.md`](sft/README.md) for data preparation and training details.

## Installation

Fast-RUA separates its runtimes cleanly into modular environments (using a PEAR-style `scripts/install.sh` pinned installer under a shared `WORK_DIR`, plus standalone benchmark setup scripts under `harness/scripts/setup/`):

```bash
# 1. 3D perception & control harness (+ SAM3 service)
pip install -r harness/requirements.txt

# 2. RL training, vLLM serving & pinned simulator runtimes (brings its own uv + micromamba)
export WORK_DIR=/path/to/fast-rua-work
bash scripts/install.sh libero_run    # verl + LIBERO + GPU verification (or: verl, server, robolab, robodojo)

# 3. Optional standalone benchmark venvs for 3D rua_harness evaluation (creates harness/.venvs/bench-*)
bash harness/scripts/setup/setup_libero.sh
bash harness/scripts/setup/setup_robocasa.sh
bash harness/scripts/setup/setup_robotwin.sh
```

See [`docs/getting_started/installation.md`](docs/getting_started/installation.md) for the full target table (`verl`, `server`, `robolab`, `robodojo`, `evalscope`, `rua_harness_host`, etc.), CPU-node build instructions, SFT / DFlash2 serving requirements, and [`harness/config/env.example.sh`](harness/config/env.example.sh) environment variables.

## Quick Start

### 1. SFT Training (`sft/`)

Choose an Action SFT dataset from [Datasets](#datasets) and extract its image shards into the dataset directory, or prepare your own (`train.jsonl`, `val.jsonl`, `train.index.jsonl`). For optional 50:50 VQA co-training, also download **Fast-RUA-SFT-VQA** from the same section.

```bash
export MODEL_PATH=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/action-sft-dataset
export TEACHER_DATA=/path/to/vqa-teacher-answer8k   # optional: enables 50:50 VQA co-training
export OUTPUT_DIR=./runs/fast-rua-qwen27b-sft

# Dry-run dataset & supervision boundary check (no GPU required)
bash sft/scripts/run_sft_qwen27b.sh --check-data

# Launch multi-GPU DeepSpeed ZeRO-2 SFT (Qwen3.8-27B)
bash sft/scripts/run_sft_qwen27b.sh

# Optional: Qwen3.5-4B (2x8 GPUs) or Qwen3.5-9B (4x8 GPUs)
bash sft/scripts/run_sft_qwen35.sh 4B   # or: 9B
```

See [`sft/README.md`](sft/README.md) for dataset formatting, VQA teacher preparation, and 4B/9B/27B training details.

### 2. Online RL Training (`rl/`)

Start the [SAM3](https://github.com/facebookresearch/sam3) 3D perception service ([checkpoint](https://huggingface.co/facebook/sam3)) and launch online GRPO RL across all four [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) suites:

```bash
pip install -r harness/requirements.txt
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt bash harness/scripts/sam3_service.sh start 0 18300

export MODEL=/path/to/fast-rua-sft-checkpoint
export WORK_DIR=/path/to/fast-rua-work
export RUA_HARNESS_BENCH=libero   # or libero_robotiq

bash rl/scripts/run_rl_libero.sh
```

See [`rl/README.md`](rl/README.md) for multi-node rollout setup (`rl/scripts/start_rollout_node.sh`).

### 3. LIBERO Evaluation

Evaluate a checkpoint on LIBERO with one-click local serving (`examples/eval/eval_libero.sh`, defaults to DFlash2 speculative decoding; set `SPEC_METHOD=none` for standard vLLM) or multi-node Ray evaluation (`rl/scripts/eval_libero.sh`). Standard simulator environments installed in the Installation step (`harness/.venvs/bench-*` and `$WORK_DIR/envs/*`, or `harness/config/env.sh`) are auto-detected:

```bash
# One-click single-node evaluation via 3D rua_harness (add MODE=batch for full sweeps)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
TASK=libero_spatial_t0 SEED=0 \
  bash examples/eval/eval_libero.sh

# Or multi-node Ray evaluation across all four LIBERO suites
MODEL=./checkpoints/Fast-RUA-27B-RL \
WORK_DIR=/path/to/fast-rua-work \
RUA_HARNESS_BENCH=libero \
  bash rl/scripts/eval_libero.sh
```

### 4. RoboLab-120 & Multi-Simulator Evaluation

Zero-shot transfer evaluation on held-out **[RoboLab](https://github.com/NVlabs/RoboLab)-120** (official `WRIST_LEFT` camera layout, 180-degree rotated wrist RGB-D, native tabletop height; auto-detects `$WORK_DIR/envs/robolab/bin/python`):

```bash
# One-click evaluation on RoboLab-120 (add MODE=batch SEEDS="0,1" MAX_RUNNING=8 for full 240-episode sweep)
MODEL_PATH=./checkpoints/Fast-RUA-27B-RL \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
WORK_DIR=/path/to/fast-rua-work \
TASK=AnimalsInBinTask SEED=0 \
  bash examples/eval/eval_robolab.sh
```

Unified one-click scripts for **RoboTwin 2.0** (`demo_randomized` & `demo_clean`), **RoboCasa**, and **RoboDojo** live alongside LIBERO and RoboLab in [`examples/eval/`](examples/eval/README.md) (`eval_robotwin.sh`, `eval_robocasa.sh`, `eval_robodojo.sh`).

### 5. Real-Robot Testing (Franka FR3)

Deploy on a physical **Franka Research 3 + Robotiq 2F-85** workstation with [`examples/eval/eval_franka_real.sh`](examples/eval/eval_franka_real.sh) (copy [`harness/config/fr3.example.json`](harness/config/fr3.example.json) for your calibrated rig; optional task skills for the 7 paper tasks live in `harness/skills/franka/`):

```bash
# 1) Read-only camera & safety check (default; no robot motion)
ROBOT_CONFIG=harness/config/fr3.local.json \
  bash examples/eval/eval_franka_real.sh

# 2) Same-machine one-click live execution (Mode A: set ALLOW_MOTION=1 + MODEL_PATH;
#    auto-starts SAM3 + DFlash2 <1s vLLM + gateway with T=0.35, top_p=0.9; press 'q' or Ctrl+C to stop safely)
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-27B-Real \
DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2 \
SAM3_CHECKPOINT_PATH=/path/to/sam3.pt \
ROBOT_CONFIG=harness/config/fr3.local.json \
TASK_SKILL=write_whiteboard_math \
TASK="Solve the equation on the whiteboard and write the answer." \
  bash examples/eval/eval_franka_real.sh
```

For **split client/server deployment** (running vLLM + SAM3 on a separate GPU server via Mode B — omitting `MODEL_PATH` and connecting via `start_eval_server.sh` + `connect_remote_server.sh` or LAN IP), calibration, custom SFT simulation tasks in `Fast-RUA-27B-Real`, and the 7 real-world task skills, see [`docs/real_robot.md`](docs/real_robot.md).

## TODO

- [x] Release full SFT, online RL, local serving, and real-robot FR3 harness code
- [x] Release Fast-RUA model checkpoints (`27B-RL`, `27B-Real`, `27B-SFT`, `9B-SFT`, `4B-SFT`) on Hugging Face and ModelScope
- [ ] Explore and support additional open-source VLM foundation backbones with our SFT + RL infrastructure

## Community

[Fast-RUA WeChat groups · 微信交流群](https://roboterax.github.io/Fast-RUA/join/)

Scan to join **Group 2（二群）**. **Group 1（一群）** is invitation-only（仅限群成员邀请）.

<p>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-2"><img src="https://roboterax.github.io/Fast-RUA/join/group.jpg?v=aacf0ec3" alt="Fast-RUA 交流群 2 · Scan to join Group 2" width="300"></a>
  <a href="https://roboterax.github.io/Fast-RUA/join/#group-1"><img src="https://roboterax.github.io/Fast-RUA/join/group-1.jpg?v=1cd5161a" alt="Fast-RUA 交流群（一群）· Group 1 is invitation-only" width="300"></a>
</p>

## Acknowledgements & License

This repository is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

We gratefully acknowledge the open-source projects that made Fast-RUA possible:
- Our distributed RL training and rollout codebase builds upon **[PEAR](https://github.com/mit-han-lab/pear)** (MIT-Han-Lab).
- Our 3D perception and control harness architecture builds upon **[HexaShell](https://github.com/HexaFuture/HexaShell)**.
- We also thank the teams behind **[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)**, **[vLLM](https://github.com/vllm-project/vllm)**, **[SAM3](https://github.com/facebookresearch/sam3)**, **[verl](https://github.com/volcengine/verl)**, **[LMCache](https://github.com/LMCache/LMCache)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)**, **[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)**, **[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)**, **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[RoboCasa](https://github.com/robocasa/robocasa)**, and **[RoboLab](https://github.com/NVlabs/RoboLab)**.

## Citation

If you find Fast-RUA useful in your research, please cite our [paper](https://arxiv.org/abs/2612.06021)
([BibTeX](CITATION.bib)):

```bibtex
@misc{guo2026fastrua,
  title = {Fast-RUA: Post-Training a Real-Time Robot-Use Agent},
  author = {Yanjiang Guo and Haodong Yan and Zhide Zhong and Tun Ban and
            Xiang Ji and Chenxin Liu and Yichen Liu and Qingzhou Lu and
            Yibo Ma and Chengming Shi and Qingyuan Yang and Puzhen Yuan and
            Shunkai Zhou and Xiang Zhu and Haoang Li and Jianyu Chen},
  year = {2026},
  eprint = {2612.06021},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.06021}
}
```
