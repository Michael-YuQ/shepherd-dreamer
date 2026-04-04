"""
Centralized two-dog environment.

Exposes a SINGLE joint action j = a_A * 12 + a_B  (0..143) so that one
central controller can coordinate both dogs simultaneously.

Observation (12-dim):
  [dogA_x/L, dogA_y/L, dogB_x/L, dogB_y/L,
   cx/L, cy/L, spread/L, fx/L, fy/L, frac, gx/L, gy/L]

For the world-model carry update we also expose a 10-dim projected obs
(mean dog position used as "the dog") so the frozen single-dog RSSM can
be driven:
  [mean_dog_x/L, mean_dog_y/L, cx/L, cy/L, spread/L, fx/L, fy/L, frac, gx/L, gy/L]
"""

import gym
import numpy as np
from gym import spaces

from .multi_dog_primitive_env import MultiDogPrimitiveEnv

N_ACTIONS_EACH = 12
N_JOINT        = N_ACTIONS_EACH * N_ACTIONS_EACH   # 144


class CentralizedTwoDogEnv(gym.Env):
    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self, n_sheep: int = 10, seed: int = 0, **kwargs):
        super().__init__()
        self._env = MultiDogPrimitiveEnv(n_sheep=n_sheep, seed=seed, **kwargs)
        self.L    = self._env.L
        self.goal = self._env.goal

        self.action_space      = spaces.Discrete(N_JOINT)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(12,), dtype=np.float32)

    def reset(self):
        obs_a, obs_b = self._env.reset()
        return self._merge(obs_a, obs_b)

    def step(self, joint_action: int):
        a_A = int(joint_action) // N_ACTIONS_EACH
        a_B = int(joint_action) %  N_ACTIONS_EACH
        (obs_a, obs_b), r, done, info = self._env.step((a_A, a_B))
        return self._merge(obs_a, obs_b), r, done, info

    def render(self, mode="rgb_array"):
        return self._env.render(mode)

    # ------------------------------------------------------------------
    def _merge(self, obs_a: np.ndarray, obs_b: np.ndarray) -> np.ndarray:
        """Combine two 10-dim per-dog obs into one 12-dim central obs."""
        # obs_a[0:2] = dogA pos,  obs_b[0:2] = dogB pos
        # obs_a[2:10] = shared flock stats (same in both)
        return np.array([
            obs_a[0], obs_a[1],   # dogA x, y
            obs_b[0], obs_b[1],   # dogB x, y
            obs_a[2], obs_a[3],   # flock cx, cy
            obs_a[4],             # spread
            obs_a[5], obs_a[6],   # farthest x, y
            obs_a[7],             # frac in goal
            obs_a[8], obs_a[9],   # goal x, y
        ], dtype=np.float32)

    def project_to_10dim(self, obs12: np.ndarray) -> np.ndarray:
        """Project 12-dim central obs → 10-dim single-dog obs (mean dog pos)."""
        mean_x = (obs12[0] + obs12[2]) * 0.5
        mean_y = (obs12[1] + obs12[3]) * 0.5
        return np.array([
            mean_x, mean_y,
            obs12[4], obs12[5],   # cx, cy
            obs12[6],             # spread
            obs12[7], obs12[8],   # farthest x, y
            obs12[9],             # frac
            obs12[10], obs12[11], # goal x, y
        ], dtype=np.float32)
