from openparkour import OpenParkourEnv


def test_environment_api():
    env = OpenParkourEnv()
    observation, info = env.reset(seed=123)
    assert env.observation_space.contains(observation)
    assert "score" in info

    observation, reward, terminated, truncated, info = env.step(
        env.action_space.sample()
    )
    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    env.close()
