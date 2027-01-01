from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from openparkour import OpenParkourEnv

env = OpenParkourEnv()
check_env(env, warn=True)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    n_steps=512,
    batch_size=64,
    learning_rate=3e-4,
    device="cpu",
)
model.learn(total_timesteps=100_000)

Path("models").mkdir(exist_ok=True)
model.save("models/openparkour_ppo")
env.close()
print("Training complete. Model saved to models/openparkour_ppo.zip")
