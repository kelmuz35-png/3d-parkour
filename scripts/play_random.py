from openparkour import OpenParkourEnv

env = OpenParkourEnv(render_mode="human")
observation, info = env.reset(seed=7)

for _ in range(600):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
print(f"\nFinished. Obstacles cleared: {info['score']}")
