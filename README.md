# CleanDrive

**A reinforcement-learning agent that learns to drive in the MetaDrive simulator using only a shaped reward signal.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![stable-baselines3](https://img.shields.io/badge/stable--baselines3-PPO-4C8CBF?style=flat-square)
![MetaDrive](https://img.shields.io/badge/MetaDrive-simulator-2E7D32?style=flat-square)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

<!-- TODO: record the evaluation run (src/evaluate.py renders it), save as docs/demo.gif -->
<p align="center">
  <img src="docs/demo.gif" alt="Trained agent driving in MetaDrive" width="640">
</p>

## What it does

A PPO agent learns four skills in simulation: **lane keeping, cornering, driving in light traffic and reaching a destination.** No demonstrations are used. Behavior comes from a composable reward function and a staged training curriculum.

## Key features

- **Composable reward design.** Progress, heading alignment, lane centering, steering smoothness, proximity penalty, collision penalty and route-completion bonus are separate building blocks (Strategy, Composite and Decorator patterns).
- **Motion gating.** Posture rewards scale with speed, so the agent cannot earn them by standing still.
- **Curriculum training.** Straight driving, then cornering in both directions, then light traffic, then combined long routes. Each stage changes one variable and resumes from the previous result. `HANDOFF.md` documents the full history.
- **Fast training.** 24 parallel environments with observation normalization. A 2M-step run takes roughly 45 minutes on 24 CPU cores.
- **Resumable runs.** Checkpoints (model and normalizer stats) are saved about every 50k steps.
- **Tested.** A pytest suite covers rewards, config validation, the environment, the agent lifecycle and the orchestrator. One regression guard ensures idling never costs more than crashing.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| RL | stable-baselines3 (PPO, `MlpPolicy [256, 256]`), Gymnasium |
| Simulator | MetaDrive |
| Deep learning | PyTorch |
| Quality | pytest, frozen dataclass config, SOLID-structured `src/` |

## Quick start

**1. Install** (Python 3.11 is pinned in `.python-version`)

```bash
# Option A: uv (recommended, downloads the pinned Python automatically)
uv venv .venv_rl --python 3.11
uv pip install -r requirements.txt --python .venv_rl

# Option B: plain venv
python -m venv .venv_rl
# activate the venv, then:
pip install -r requirements.txt
```

**2. Train**

```bash
python src/main.py
```

`main.py` sets the map, reward and hyperparameters, then hands them to the orchestrator.

**3. Evaluate a checkpoint**

```bash
python src/evaluate.py
```

Renders the deterministic policy for 2000 steps. `map_config` and `checkpoint_path` must match the run you inspect.

**4. Run the tests**

```bash
python -m pytest                    # all tests
python -m pytest -m "not integration"   # skip tests that need MetaDrive assets
```

On Windows, call `.venv_rl/Scripts/python.exe` instead of `python`.

## Project structure

```text
src/
  config.py         TrainingConfig (frozen dataclass)
  reward.py         reward building blocks
  environment.py    Gymnasium wrapper around MetaDrive
  agent.py          thin wrapper around the SB3 PPO model
  orchestrator.py   wires everything together, drives a training run
  main.py           training entry point
  evaluate.py       load a checkpoint and render it driving
tests/              pytest suite
checkpoint/         saved models
```

## Results

<!-- TODO: add one measured result, for example success rate over N evaluation episodes
     (arrive_dest, out_of_road, crash vehicle, max step) per curriculum stage. -->

| Stage | Success rate | Notes |
|---|---|---|
| Straight | TODO | |
| Cornering | TODO | |
| Light traffic | TODO | |
| Combined long routes | TODO | |

## Roadmap

- [ ] Publish evaluation results per curriculum stage
- [ ] Add demo GIF and training curve plots
- [ ] Test generalization on unseen procedural maps
- [ ] Compare against a second algorithm (for example SAC)
- [ ] Add camera or lidar-based observation variants

## Context

Advanced Programming course project at DHBW Mannheim.

## License

MIT. See [LICENSE](LICENSE).
