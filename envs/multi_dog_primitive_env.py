"""
Multi-dog macro-action environment (arbitrary K dogs).

Each macro-step, K dogs each independently pick one of N_ACTIONS=12 discrete
macro-actions and execute K_PRIMITIVES=15 low-level steps simultaneously.

Macro-actions (same as GeneralizedPrimitiveEnv):
  0        : MUSTER  — go behind sheep farthest from flock centroid
  1        : HOLD    — guard goal entrance
  2..11    : DRIVE rank-k — drive the k-th farthest sheep from goal (k=0..9)

Observation per dog (10-dim, compatible with trained single-dog world model):
  [dog_x/L, dog_y/L, flock_cx/L, flock_cy/L, flock_spread/L,
   farthest_x/L, farthest_y/L, fraction_in_goal, goal_x/L, goal_y/L]

step(actions) accepts a list/array of K integers.
reset() returns a tuple of K 10-dim observations.
"""

import gym
import numpy as np
from gym import spaces

from .sheep_env import SheepEnv

K_PRIMITIVES = 15
BEHIND_DIST  = 3.0
N_ACTIONS    = 12
BASE_STEPS   = 4000


class MultiDogPrimitiveEnv(gym.Env):
    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self, n_sheep: int = 10, n_dogs: int = 2,
                 seed: int = 0, **sheep_kwargs):
        super().__init__()
        self.n      = n_sheep
        self.n_dogs = n_dogs
        max_steps   = int(BASE_STEPS * max(1, n_sheep / 10))
        self._env   = SheepEnv(n_sheep=n_sheep, n_dogs=n_dogs,
                               max_steps=max_steps, seed=seed, **sheep_kwargs)
        self.L    = self._env.L
        self.goal = self._env.goal

        self.action_space      = spaces.Tuple(
            tuple(spaces.Discrete(N_ACTIONS) for _ in range(n_dogs)))
        self.observation_space = spaces.Tuple(
            tuple(spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)
                  for _ in range(n_dogs)))

    # ------------------------------------------------------------------
    def reset(self):
        self._env.reset()
        return self._upper_obs()

    def step(self, actions):
        actions = [int(a) for a in actions]
        total_reward = 0.0
        done = False
        info = {}
        for _ in range(K_PRIMITIVES):
            vels = np.stack(
                [self._primitive_action(d, actions[d]) for d in range(self.n_dogs)],
                axis=0)                                     # (K, 2)
            _, r, done, info = self._env.step(vels)
            total_reward += r
            if done:
                break
        return self._upper_obs(), total_reward, done, info

    def render(self, mode="rgb_array"):
        return self._env.render(mode)

    # ------------------------------------------------------------------
    def _upper_obs(self):
        sp       = self._env.sheep_pos
        dogs     = self._env.dog_pos           # (K, 2)
        centroid = sp.mean(axis=0)
        spread   = float(np.std(sp, axis=0).mean())
        dists    = np.linalg.norm(sp - self.goal, axis=1)
        farthest = sp[np.argmax(dists)]
        frac     = self._env._fraction_in_goal()

        def _obs_for(dp):
            return np.array([
                dp[0] / self.L, dp[1] / self.L,
                centroid[0] / self.L, centroid[1] / self.L,
                spread / self.L,
                farthest[0] / self.L, farthest[1] / self.L,
                frac,
                self.goal[0] / self.L, self.goal[1] / self.L,
            ], dtype=np.float32)

        return tuple(_obs_for(dogs[d]) for d in range(self.n_dogs))

    # ------------------------------------------------------------------
    def _primitive_action(self, dog_idx: int, action_id: int) -> np.ndarray:
        dp = self._env.dog_pos[dog_idx]
        sp = self._env.sheep_pos

        if action_id == 0:
            centroid = sp.mean(axis=0)
            dists    = np.linalg.norm(sp - centroid, axis=1)
            outlier  = sp[np.argmax(dists)]
            away     = outlier - centroid
            away_n   = np.linalg.norm(away) + 1e-8
            target   = outlier + away / away_n * BEHIND_DIST
            return self._move_toward(dp, target)

        elif action_id == 1:
            entrance = self.goal - np.array([self._env.goal_radius * 1.2, 0.0])
            return self._move_toward(dp, entrance)

        else:
            k = action_id - 2
            dists_to_goal = np.linalg.norm(sp - self.goal, axis=1)
            sorted_idx    = np.argsort(dists_to_goal)[::-1]
            i = int(sorted_idx[min(k, len(sorted_idx) - 1)])
            sheep  = sp[i]
            to_g   = self.goal - sheep
            to_g_n = np.linalg.norm(to_g) + 1e-8
            behind = sheep - to_g / to_g_n * BEHIND_DIST
            return self._move_toward(dp, behind)

    def _move_toward(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = target - current
        dist  = np.linalg.norm(delta) + 1e-8
        return (delta / dist).astype(np.float32)
