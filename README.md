# Wobble RL

My repo for learning reinforcement learning and robot learning from scratch.
I built a two-wheeled robot in MuJoCo, made its Gymnasium environment and trained it with PPO.
It learns to balance, follow speed and turn commands, and drive on a hill.

## Project structure
```
models/robot.xml      robot model (MJCF)
envs/my_arena.py      Gymnasium environment with a hill
scripts/my_train.py   PPO training
scripts/my_play.py    drive the trained policy
ppo_my_arena.zip      trained policy
Dockerfile            training container
```

## Setup
```bash
git clone https://github.com/vedant710/wobble_RL.git
cd wobble_RL
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m scripts.my_play     # drive (use mjpython on macOS)
python -m scripts.my_train    # train again
```
Up/down change speed, left/right change turn rate, space stops.

Training saves a model in the project folder and can overwrite an existing one.

## Docker (training)
```bash
docker build -t wobble_rl .
docker run --rm -it -v "$PWD:/app" wobble_rl
```

## Environment
| | |
|---|---|
| Observation (10) | tilt, tilt rate, speed, turn rate, 2 wheel speeds, 2 commands, 2 previous actions |
| Action (2) | left and right motor torque |
| Reward | stay up and follow commands, minus tilt and effort |
| Episode | 10 s, ends early on a fall |

## Result
Trained without noise, delay or pushes for 2 million steps:
mean episode length **997 / 1000**, mean reward **2320** (maximum about 2500).

## Limitations and next steps
- Simulation only, not tested on hardware
- Only one terrain shape (a hill)
- Robustness to noise, delay and pushes still to be measured
- Compare with a classical controller (PID or LQR)