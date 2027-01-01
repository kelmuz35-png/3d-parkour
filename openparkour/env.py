"""A tiny Gymnasium parkour task for experimenting with reinforcement learning.

The agent controls a runner moving along a flat track. The two continuous actions
control horizontal acceleration and jump strength. Obstacles are represented as
rectangles; collision and jumping are intentionally simplified for a first
learning prototype.
"""
from __future__ import annotations

import math
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class OpenParkourEnv(gym.Env):
    """Continuous-control obstacle-jumping environment."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 600):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")

        self.render_mode = render_mode
        self.max_steps = max_steps

        # [horizontal acceleration, jump impulse], both normalized to [-1, 1].
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # x position, vertical position, horizontal speed, vertical speed,
        # distance to next obstacle, obstacle height, grounded flag.
        high = np.array([1000, 10, 20, 20, 100, 3, 1], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-high, high=high, dtype=np.float32
        )

        self._window = None
        self._clock = None
        self._reset_state()

    def _reset_state(self):
        self.x = 0.0
        self.y = 0.5
        self.vx = 0.0
        self.vy = 0.0
        self.steps = 0
        self.grounded = True
        self.obstacle_x = 12.0
        self.obstacle_width = 1.0
        self.obstacle_height = 0.8
        self.score = 0
        self._passed_obstacle = False

    def _observation(self):
        distance = self.obstacle_x - self.x
        return np.array(
            [self.x, self.y, self.vx, self.vy, distance,
             self.obstacle_height, float(self.grounded)],
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_state()
        self.obstacle_x = float(self.np_random.uniform(10.0, 16.0))
        self.obstacle_height = float(self.np_random.uniform(0.55, 1.25))
        return self._observation(), {"score": self.score}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        accel = float(action[0]) * 8.0
        jump = float(action[1])

        dt = 1.0 / 30.0
        self.vx = float(np.clip(self.vx + accel * dt, 0.0, 9.0))
        self.x += self.vx * dt

        # A jump is triggered only while grounded. The policy learns when to jump.
        if self.grounded and jump > 0.35:
            self.vy = 6.0 + 2.0 * jump
            self.grounded = False

        self.vy -= 9.81 * dt
        self.y += self.vy * dt
        if self.y <= 0.5:
            self.y = 0.5
            self.vy = 0.0
            self.grounded = True

        reward = 0.02 * self.vx  # encourage forward progress
        terminated = False
        obstacle_left = self.obstacle_x
        obstacle_right = self.obstacle_x + self.obstacle_width
        runner_left = self.x - 0.25
        runner_right = self.x + 0.25

        overlaps_x = runner_right > obstacle_left and runner_left < obstacle_right
        clears_height = self.y - 0.5 > self.obstacle_height

        if overlaps_x and not clears_height:
            reward -= 5.0
            terminated = True

        if self.x > obstacle_right and not self._passed_obstacle:
            self._passed_obstacle = True
            self.score += 1
            reward += 3.0
            self.obstacle_x += float(self.np_random.uniform(9.0, 14.0))
            self.obstacle_height = float(self.np_random.uniform(0.55, 1.25))
            self._passed_obstacle = False

        self.steps += 1
        truncated = self.steps >= self.max_steps
        if truncated:
            reward += 1.0

        info = {"score": self.score, "distance": self.x}
        if self.render_mode == "human":
            self.render()

        return self._observation(), float(reward), terminated, truncated, info

    def render(self):
        # Keep the core environment dependency-light. A simple text renderer
        # makes it usable without a graphics package.
        print(
            f"\r x={self.x:6.2f}  y={self.y:4.2f}  "
            f"speed={self.vx:4.2f}  next obstacle={self.obstacle_x-self.x:5.2f}  "
            f"score={self.score}",
            end="",
            flush=True,
        )

    def close(self):
        if self.render_mode == "human":
            print()


if __name__ == "__main__":
    env = OpenParkourEnv()
    obs, info = env.reset(seed=7)
    total_reward = 0.0
    for _ in range(300):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        if terminated or truncated:
            break
    print({"total_reward": round(total_reward, 2), **info})
