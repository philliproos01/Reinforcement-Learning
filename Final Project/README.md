# Reinforcement learning for legged robots

- [Biped](Biped/README.md) contains the ROBOTIS OP3 environment and the original pilot checkpoints, plots, and replay.
- [hex](hex/README.md) contains the PhantomX-style six-legged environment, model, and training configurations.

Both robots use the shared MuJoCo walking task and Stable-Baselines3 PPO runner in this folder. Each robot has its own model, observations, action space, conditions, and checkpoints. The proposal is in [proposal.pdf](proposal.pdf).

## Run from Final Project

With 64-bit Python 3.12, create and populate the shared virtual environment once.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open either trained pilot in the viewer.

```powershell
.\.venv\Scripts\python.exe -m Biped.walk replay Biped/runs/op3_pilot/best.zip
.\.venv\Scripts\python.exe -m hex.walk replay hex/runs/phantomx_pilot/best.zip
```
