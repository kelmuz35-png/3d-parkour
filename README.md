# OpenParkour AI

An experimental, CPU-friendly starting point for training a physics-based agent in a simple parkour environment.

> **Project status:** early prototype. This first version is a small 2D-style Gymnasium environment with a runner, a jump action, and procedurally placed obstacles. It is not yet a 3D humanoid or a MuJoCo simulation. The repository is structured so a MuJoCo humanoid environment can be added as a later milestone.

## Features

- Gymnasium-compatible environment (`reset`, `step`, `render`, `close`)
- Simple continuous movement and jump control
- Randomized obstacle placement
- Reward for forward progress and clearing obstacles
- Optional PPO training with Stable-Baselines3
- Small smoke test

## Requirements

- Python 3.10 or 3.11 recommended
- Windows, Linux, or macOS
- CPU is enough for this starter environment

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run a random agent

```powershell
python scripts/play_random.py
```

## Train an agent (optional)

Install the training extras:

```powershell
pip install -r requirements-train.txt
```

Train:

```powershell
python scripts/train_ppo.py
```

The trained model is saved under `models/`.

## Run tests

```powershell
pip install pytest
python -m pytest
```

## Roadmap

- [x] First Gymnasium-compatible prototype
- [x] Basic obstacle-jumping task
- [ ] Add observation and reward diagnostics
- [ ] Add a MuJoCo-based articulated humanoid
- [ ] Add balance and walking curriculum
- [ ] Add two-agent parkour race mode
- [ ] Add reproducible benchmarks and training videos

## Contributing

Issues and pull requests are welcome. Please describe the environment version, Python version, and steps to reproduce bugs.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
