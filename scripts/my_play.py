import time
import numpy as np
import mujoco.viewer
from stable_baselines3 import PPO
from envs.my_arena import ArenaEnv

env = ArenaEnv()
env.new_command = lambda: None              # you give the commands
policy = PPO.load("ppo_my_arena", device="cpu")
cmd = np.zeros(2)                           # [speed, turn]

def on_key(key):
    if key == 265:   cmd[0] += 0.1          # up
    elif key == 264: cmd[0] -= 0.1          # down
    elif key == 263: cmd[1] += 0.5          # left
    elif key == 262: cmd[1] -= 0.5          # right
    elif key == 32:  cmd[:] = 0             # space = stop
    cmd[:] = np.clip(cmd, [-0.3, -1.5], [0.3, 1.5])
    print(f"speed {cmd[0]:.1f}, turn {cmd[1]:.1f}")

env.reset()
with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
    while viewer.is_running():
        env.cmd = cmd.copy()
        action, _ = policy.predict(env.get_obs(), deterministic=True)
        _, _, fell, _, _ = env.step(action)
        if fell:
            env.reset()                     # starts again at a random place
            cmd[:] = 0
        viewer.sync()
        time.sleep(0.01)
        