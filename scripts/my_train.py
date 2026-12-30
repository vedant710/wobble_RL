from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.my_arena import ArenaEnv

env = make_vec_env(ArenaEnv, n_envs=8)        # 8 copies collect experience

model = PPO("MlpPolicy", env, verbose=1, device="cpu",
            n_steps=512,                      # steps per copy before each update
            batch_size=256,                   # samples per learning step
            policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.5))

model.learn(total_timesteps=2_000_000)
model.save("ppo_my_arena")