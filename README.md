# Three-Way Pick and Place on the SO-101: Imitation, Reinforcement, and Agentic Control

**Advanced Robotics (CSC 591), NC State University, Fall 2026: Group Project, Deliverable 3 (Code)**
Team: Kapalik Khanal, Mohnish Ramachandran, Paula Contreras Villavicencio

| Deliverable | Link |
|---|---|
| Demo video | `TODO: Google Drive / OneDrive link` |
| Final report (IEEE RAS, 2-column) | `paper/main.tex` (PDF: `TODO: link`) |
| Code (this repository) | `TODO: repository or Drive link` |

This repository has the software for a language-driven pick-and-place system on the
**SO-101** 6-DoF desktop arm. It runs in a MuJoCo/MjLab simulation we built ourselves and,
optionally, on the physical arm. The system combines:

1. **Goal-conditioned reinforcement learning (PPO).** The arm reaches any feasible 3-D target
   without retraining. The trained policy is exported to ONNX and runs on CPU.
2. **A vision-language agent (LLM with function tools and images).** It turns instructions
   such as *"Put the red cube in the white box"* into measure → reach → grasp → lift → transport → place.
3. **Imitation learning.** A behavior-cloned grasp policy trained on successful simulated
   grasps, plus leader/follower teleoperation recording for demonstrations.
4. **Robustness to the sim-to-real gap.** A single-knob noise model (servo, actuator,
   object and camera noise) and a **Kalman-filter object tracker** that keeps estimates while
   the arm hides the object from the camera.
5. **Real-world data in the simulation.** Servo dynamics identified on the physical arm,
   camera extrinsics and calibration profiles, and noise levels taken from real sensing.

> The project uses Python, MuJoCo and MjLab, not ROS 2. There is no `colcon` build. "Compiling"
> means creating the Python environment and installing the package in editable mode
> (Section 2). MuJoCo compiles the robot model (MJCF) when the scripts load it.

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation (build)](#2-installation-build)
3. [Verify the installation](#3-verify-the-installation)
4. [Usage](#4-usage)
5. [Testing and evaluation](#5-testing-and-evaluation)
6. [Reproducing the demo videos](#6-reproducing-the-demo-videos)
7. [Training (optional)](#7-training-optional)
8. [Physical robot (optional)](#8-physical-robot-optional)
9. [Repository layout](#9-repository-layout)
10. [Results summary](#10-results-summary)
11. [Troubleshooting](#11-troubleshooting)
12. [Limitations and license](#12-limitations-and-license)

---

## 1. Requirements

| Item | Needed for | Notes |
|---|---|---|
| Linux x86-64 (tested on Ubuntu 24.04 under WSL2) | everything | macOS/Windows native not tested |
| Python **3.12** (exactly; `>=3.12,<3.13`) | everything | installed automatically by `uv` |
| [`uv`](https://docs.astral.sh/uv/) | installation | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| EGL or desktop OpenGL | rendering images/videos | headless: `export MUJOCO_GL=egl` |
| `ffmpeg` | demo video recording | `sudo apt install ffmpeg` |
| NVIDIA GPU + CUDA PyTorch | **only** PPO training and the MjLab browser viewer | Inference, the agent and all evaluations run on CPU |
| OpenAI API key | **only** `scripts/ai_agent.py` with the OpenAI API | Reaching, BC, tracker, tests and the demo videos need no key |
| SO-101 arm, Feetech bus, RealSense cameras | **only** Section 8 | Not needed to test the project |

The final trained reach policies are included in `checkpoints/`, so **no training is
needed to test the system**.

## 2. Installation (build)

```bash
git clone <repository-url> so101-project      # or unzip the submitted archive
cd so101-project
bash scripts/setup_env.sh                     # creates .venv (Python 3.12) and installs the package
source .venv/bin/activate
```

`scripts/setup_env.sh` runs:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -c constraints-tested.txt -e '.[agent]'
.venv/bin/python scripts/check_install.py
```

- `-e` (editable) is required, because the robot assets and configs live next to `src/`
  and are not bundled in a wheel.
- `constraints-tested.txt` pins the exact versions we tested (`mjlab==1.6.0`, etc.).
- Optional extras: `.[real]` adds RealSense and Grounding DINO for the physical arm.
  `.[manipulation]` is the same set.

Then build the reachable-workspace bank. The evaluations and the report scripts read it.
It runs on CPU in about a minute:

```bash
python scripts/build_workspace.py             # -> data/workspace/{train,eval}.npz
```

Install the test runner once, if you plan to run the unit tests:

```bash
uv pip install pytest
```

## 3. Verify the installation

These checks open no hardware and make no API calls:

```bash
python scripts/check_install.py                                              # packages, robot model, task registration
python scripts/check_install.py --agent                                      # + compiles the manipulation scene
python scripts/check_install.py --policy-dir checkpoints/so101_reach_policy  # + short CPU ONNX reach rollout
```

Expected end of output: `Install check passed. No hardware or remote APIs were accessed.`
The policy check also prints the final reach error, which should be below a few millimetres.

## 4. Usage

All commands below run in **simulation**, from the repository root, with `.venv` active.
Use `export MUJOCO_GL=egl` on headless machines and WSL.

### 4.1 Reach a 3-D coordinate (PPO policy)

```bash
# CPU MuJoCo + ONNX rollout to one target (x y z in metres, robot base frame)
python scripts/real_run.py --mode sim --target 0.24 0.00 0.16 --num-targets 1
# Several random reachable targets
python scripts/real_run.py --mode sim --num-targets 5 --seed 0
# Interactive MjLab viewer (GPU): open http://localhost:8080 and type x/y/z
python scripts/interactive.py
```

Frame convention: +x forward, +z up, z = 0 at the mounting surface. The policy tool
centre point is the closed-jaw fingertip. The agent tools use centimetres and degrees, and a
grip point between the jaws (see `src/so101_reach/agent/llm.py`). Do not mix the two conventions.

### 4.2 Language-driven pick and place (AI agent)

```bash
cp .env.example .env.local        # .env.local is git-ignored
# edit .env.local: set OPENAI_API_KEY (and optionally SO101_OPENAI_MODEL)
set -a; source .env.local; set +a

# Single pick-and-place on the table scene
python scripts/ai_agent.py --sim table --object "red cube" --place "white box"
# Stacking with a free-form instruction
python scripts/ai_agent.py --sim stack \
  --task "Stack the red cube on the white cube" --track "red cube" "white cube"
# Same task under camera noise, with the Kalman tracker
python scripts/ai_agent.py --sim table --object "red cube" --place "white box" \
  --sim-noise --tracker kf --sim-clear-view
```

How it works (default `--mode pipeline --handoff local-first`):

1. Code measures the object and the PPO policy moves the gripper about 5 cm above it.
2. Grasp and place run **locally, with no tokens**, in this order: a cached skill from an
   earlier verified success (`data/agent_cache/skills.json`), then the learned BC grasp
   (`data/il/bc_grasp.json`, if present), then a scripted default.
3. The LLM is called **only if the local attempt fails its check**. Verified LLM recoveries are
   written back into the cache.

Useful flags:

| Flag | Effect |
|---|---|
| `--model <name>` | Vision- and tool-capable model (default from `SO101_OPENAI_MODEL`) |
| `--base-url http://localhost:11434/v1` | Use a local OpenAI-compatible server (Ollama/vLLM) instead of the OpenAI API. Experimental, see `docs/LOCAL_MODELS.md` |
| `--mode free` | The LLM chooses every action |
| `--handoff llm-only` | The LLM runs every grasp/place phase (token baseline) |
| `--no-cache`, `--no-bc` | Disable the skill cache or the learned grasp |
| `--tracker kf` | Per-object Kalman filters (outlier gating, prediction through occlusion) |
| `--sim-noise --noise-seed N` | Camera-like noise, outliers, misses and arm occlusion |
| `--max-turns 30`, `--max-input-tokens 300000` | Bound turns and cumulative input tokens (not a dollar cap) |

Logs and images are written to `logs/` (git-ignored). The OpenAI API is a paid service:
the agent sends scene images and task/state data to it.

### 4.3 Learned grasp (behavior cloning)

`data/` is git-ignored. If `data/il/bc_grasp.json` is missing, generate it first.
This needs no LLM and no tokens and runs on CPU:

```bash
python scripts/gen_grasp_data.py --episodes 200 --seed 0                   # successful sim grasps -> data/il/grasp_episodes.jsonl
python scripts/gen_grasp_data.py --episodes 50 --seed 1000 --expert local  # optional DAgger-style expert pass
python scripts/train_bc_grasp.py                                           # -> data/il/bc_grasp.json
```

Once the file exists, the agent and the demo recorder use it automatically.

## 5. Testing and evaluation

### 5.1 Unit tests (CPU, a few seconds)

```bash
PYTHONPATH=src python -m pytest tests/ -q
```

- `tests/test_tracker_bc.py`: Kalman tracker (gating, occlusion prediction) and BC model
  (numpy only).
- `tests/test_sim_reality.py`: sim-to-real noise model (servo noise and bias, deadband,
  object randomization) on CPU MuJoCo.

Expected: all tests pass (20 tests).

### 5.2 Component evaluations (CPU)

Held-out seeds are disjoint from the training seeds.

```bash
python scripts/real_run.py --mode sim --num-targets 20 --no-viewer         # reach accuracy on random targets
python scripts/eval_grasp_policy.py --episodes 40 --seed 100000            # scripted vs learned grasp
python scripts/eval_tracker.py --episodes 20 --seed 200000                 # truth / raw noisy / 3-frame hold / Kalman
```

Results are saved under `results/` (git-ignored).

### 5.3 Full experiment suite used in the report

```bash
SMALL=1 bash scripts/report/run_all.sh     # quick end-to-end pass
bash scripts/report/run_all.sh             # full settings used for the paper (hours)
python scripts/report/plot_all.py          # figures -> results/report/figures/
```

| Script | Experiment |
|---|---|
| `t01_manip_methods.py` | Pick-and-place success by method (scripted / BC / tracker / LLM) |
| `t02_noise_sweep.py` | Success versus reality-gap level 0 / 1 / 2 |
| `t03_reach_benchmark.py` | PPO versus IK reach accuracy and settle time (GPU) |
| `t04_reach_sim2real.py` | Reach under identified servo dynamics and calibration bias |
| `t05_latency.py`, `t06_language_generalization.py` | VLM decision latency, language generalization (needs a local Ollama model) |
| `t07_bc_data_efficiency.py` | BC success versus number of demonstrations |
| `t08_ppo_training.py` | PPO learning curves (GPU) |

The suite can resume: steps already present in `results/report/` are skipped. Logs go to
`results/report/logs/`.

## 6. Reproducing the demo videos

The submitted simulation clips come from this script. It needs no LLM and no API key, and it
runs the local pipeline in the noisy simulator. Each frame shows the overview camera, a
head-camera inset (green = ground truth, red = noisy measurement, grey X = missed or occluded),
a wrist-camera inset and the current phase:

```bash
export MUJOCO_GL=egl
python scripts/record_sim_reality.py --level 0 --seed 0                    # exact sim       -> videos/sim_reality_l0_s0.mp4
python scripts/record_sim_reality.py --level 1 --seed 1                    # realistic noise -> videos/sim_reality_l1_s1.mp4
python scripts/record_sim_reality.py --level 1 --seed 1 --tracker          # + Kalman tracker -> ..._kf.mp4
python scripts/record_sim_reality.py --level 2 --seed 1 --tracker          # pessimistic noise
python scripts/record_sim_reality.py --steps "red cube>white cube"         # stacking variant
```

`videos/` is git-ignored. The final edited demo is at the link at the top of this file.

## 7. Training (optional)

The included checkpoints make this step unnecessary. Retraining needs an NVIDIA GPU:

```bash
python scripts/train.py --seed 42 --num-envs 4096 --iterations 6000   # lower --num-envs if GPU memory is limited
```

See [docs/TRAINING.md](docs/TRAINING.md) for resuming, ONNX export, evaluation and the
identified-servo fine-tuning.

| Included weights | Use |
|---|---|
| `checkpoints/so101_reach_policy/` | Simulation reach policy (default for coordinate control and the viewer) |
| `checkpoints/so101_reach_policy_real/` | Fine-tuned on identified servo dynamics (default for the AI agent and real arm) |

Each folder contains `policy.onnx`, a TorchScript export, `policy_contract.json` and the final
PPO checkpoint.

## 8. Physical robot (optional)

Complete [hardware setup and calibration](docs/HARDWARE.md) first: motor IDs, calibration,
joint map, workspace bounds, camera extrinsics and servo fit. Then:

```bash
export SO101_POLICY_DIR="$PWD/checkpoints/so101_reach_policy_real"
python scripts/real_run.py --mode dry --no-viewer --num-targets 1                   # no motion
python scripts/real_run.py --mode live --nudge 0 0 0.01 --speed 0.1 --duration 2    # small, slow move
python scripts/ai_agent.py --real --object "red cube" --place "white box" --speed 0.1
python scripts/real_release.py                                                       # support the arm first
```

Leader/follower teleoperation and demonstration recording use a separate LeRobot environment:

```bash
bash scripts/setup_recording.sh
bash scripts/calibrate_motors.sh follower && bash scripts/calibrate_motors.sh leader
bash scripts/teleop.sh
bash scripts/record.sh --task "Pick up the red cube" --dataset red_cube --episodes 10
bash scripts/replay.sh red_cube 0
```

Recording keys: **S** starts, **Space** saves, **Left arrow** discards, **Esc** saves and quits.
Datasets stay under `data/recordings/` and are not uploaded anywhere.

## 9. Repository layout

| Path | Contents |
|---|---|
| `src/so101_reach/sim/` | SO-101 MuJoCo model, reachable workspace, grasp scenes |
| `src/so101_reach/tasks/` | MjLab PPO reach task: observations, rewards, curriculum, events |
| `src/so101_reach/agent/` | LLM agent, pipeline, simulation world, perception, `tracker.py` (Kalman), `bc_grasp.py`, `sim_reality.py` (noise model), skill cache |
| `src/so101_reach/manipulation/` | Grasp state machine, motion planning, placement relations |
| `src/so101_reach/real/` | Feetech bus, calibration, ONNX controller, cameras, hand-eye, teleop |
| `src/so101_reach/evaluation/` | Reach benchmark and IK baseline |
| `scripts/` | Entry points: setup, training, export, agent, evaluation, recording, calibration |
| `scripts/report/` | Experiments and plots used in the final report |
| `tests/` | Unit tests (pytest) |
| `checkpoints/` | Final trained reach policies |
| `assets/robotstudio_so101/` | Vendored SO-101 MJCF and meshes (Apache-2.0) |
| `configs/sim/`, `configs/examples/` | Simulation calibration fixtures, templates for real hardware |
| `paper/` | LaTeX source of the final report |
| `docs/` | Hardware, training, local-model and sharing guides, README figures |

## 10. Results summary

All numbers are from simulation, on seeded scenes that every method shares. See the report
for confidence intervals and the full discussion.

| Experiment | Result |
|---|---|
| PPO reach, 200 held-out targets (exact sim) | 100% within 5 mm, median error 0.42 mm, settle time 0.77 s |
| Pick-and-place, 100 scenes, exact / realistic noise: scripted grasp | 83% / 40% |
| Same: learned grasp (BC) | 83% / 50% |
| Same: scripted grasp + Kalman tracker | 85% / 63% |
| Same: BC + Kalman tracker | 84% / 60% |
| Tracker median position error (raw / 3-frame hold / Kalman) | 6.8 / 6.5 / 3.1 mm |
| Estimate available while the arm occludes the object (hold / Kalman) | 65% / 93% |

| Kalman tracker vs raw perception | Learned vs scripted grasp |
|---|---|
| ![Kalman tracker](docs/figures/19_tracker.png) | ![BC vs scripted](docs/figures/20_bc_vs_scripted.png) |
| **BC data efficiency** | **Success by method** |
| ![BC data efficiency](docs/figures/11_bc_data_efficiency.png) | ![Success by method](docs/figures/01_success_by_method.png) |

![Robustness to noise level](docs/figures/06_robustness_noise.png)

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `mujoco.FatalError: ... OpenGL` / black frames | `export MUJOCO_GL=egl` (headless/WSL); install `libegl1` |
| `A different checkout is installed` | Run `uv pip install -e '.[agent]'` inside this checkout |
| `CUDA available: False` | Expected on CPU-only machines. Only training and the browser viewer need a GPU |
| `no OpenAI key` | Load `.env.local` (Section 4.2), or use `--base-url` for a local model |
| `FileNotFoundError: data/workspace/...` | Run `python scripts/build_workspace.py` |
| Agent does not use the learned grasp | Generate `data/il/bc_grasp.json` (Section 4.3) |
| `ffmpeg` not found when recording | `sudo apt install ffmpeg` |

## 12. Limitations and license

- Simulation success uses ground-truth object identities and positions plus rendered images,
  so it does not validate real-camera perception (Grounding DINO).
- The local-first hand-off, learned grasp and Kalman tracker were evaluated **only in simulation**.
  Physical-arm runs used the configuration in which the LLM executes each grasp and place.
- Calibration bias, which the encoders cannot see, is the main sim-to-real limitation.
- Local LLM backends are experimental and inconsistent.

The vendored robot model in `assets/robotstudio_so101/` keeps its Apache-2.0 license.
No license has been assigned to the team's original code. The leader/follower scripts are
adapted from the companion `So-101_Arm` project (see [docs/SHARING.md](docs/SHARING.md)).
