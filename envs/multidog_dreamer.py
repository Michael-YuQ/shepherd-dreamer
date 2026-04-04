"""
embodied.Env adapter for multi-dog shepherding.

Training scheme: parameter sharing via round-robin.
At each macro-step, ONE dog is selected (round-robin across K dogs).
That dog picks an action; all other dogs repeat their last action.
The RSSM receives a 12-dim observation from the selected dog's viewpoint
and the shared global reward.

Observation (12-dim, fixed regardless of K):
  [dog_x/L, dog_y/L,          <- selected dog position
   cx/L, cy/L,                 <- flock centroid
   spread/L,                   <- flock spread
   fx/L, fy/L,                 <- farthest sheep from goal
   frac,                       <- fraction in goal
   gx/L, gy/L,                 <- goal position
   dog_spread/L,               <- std of all dog positions (coordination signal)
   min_dog_goal_dist/L]        <- closest dog to goal (guard signal)

Action: 0..11  (single-dog macro-action, same as single-dog training)
"""

import sys
import pathlib
import functools

import elements
import numpy as np

_dreamer_root = pathlib.Path(__file__).parent.parent.parent / "minecraft" / "dreamerv3"
if str(_dreamer_root) not in sys.path:
    sys.path.insert(0, str(_dreamer_root))

import embodied

from .multi_dog_primitive_env import MultiDogPrimitiveEnv

OBS_DIM = 12


class MultiDogShepherdEnv(embodied.Env):

    def __init__(self, task: str = "default",
                 n_sheep: int = 100, n_dogs: int = 10, **kwargs):
        self._env     = MultiDogPrimitiveEnv(n_sheep=n_sheep, n_dogs=n_dogs,
                                             **kwargs)
        self._n_sheep = n_sheep
        self._n_dogs  = n_dogs
        self._done    = True
        self._cur_dog = 0                          # round-robin index
        self._last_actions = [0] * n_dogs          # last action per dog

    @functools.cached_property
    def obs_space(self):
        return {
            "vector":      elements.Space(np.float32, (OBS_DIM,)),
            "reward":      elements.Space(np.float32, ()),
            "is_first":    elements.Space(bool, ()),
            "is_last":     elements.Space(bool, ()),
            "is_terminal": elements.Space(bool, ()),
        }

    @functools.cached_property
    def act_space(self):
        return {
            "action": elements.Space(np.int32, (), 0, 12),
            "reset":  elements.Space(bool, ()),
        }

    def step(self, action):
        if action["reset"] or self._done:
            self._done        = False
            self._cur_dog     = 0
            self._last_actions = [0] * self._n_dogs
            obs_tuple         = self._env.reset()
            self._last_obs    = obs_tuple
            obs12             = self._make_obs12(obs_tuple, 0)
            return self._pack(obs12, 0.0, is_first=True)

        a = int(action["action"])
        self._last_actions[self._cur_dog] = a
        acts = list(self._last_actions)

        obs_tuple, reward, self._done, info = self._env.step(acts)
        self._last_obs = obs_tuple

        next_dog = (self._cur_dog + 1) % self._n_dogs
        self._cur_dog = next_dog

        obs12 = self._make_obs12(obs_tuple, next_dog)
        return self._pack(obs12, reward,
                          is_last=bool(self._done),
                          is_terminal=bool(self._done))

    # ------------------------------------------------------------------
    def _make_obs12(self, obs_tuple, dog_idx):
        obs_dog = obs_tuple[dog_idx]               # 10-dim per-dog obs
        dogs    = self._env._env.dog_pos           # (K, 2)
        L       = self._env.L

        dog_spread        = float(np.std(dogs, axis=0).mean()) / L
        min_dog_goal_dist = float(
            np.linalg.norm(dogs - self._env.goal, axis=1).min()) / L

        return np.array([
            obs_dog[0], obs_dog[1],   # dog_x, dog_y  (selected dog)
            obs_dog[2], obs_dog[3],   # cx, cy
            obs_dog[4],               # spread
            obs_dog[5], obs_dog[6],   # farthest x, y
            obs_dog[7],               # frac
            obs_dog[8], obs_dog[9],   # gx, gy
            dog_spread,
            min_dog_goal_dist,
        ], dtype=np.float32)

    def _pack(self, obs12, reward,
              is_first=False, is_last=False, is_terminal=False):
        return {
            "vector":      np.asarray(obs12, dtype=np.float32),
            "reward":      np.float32(reward),
            "is_first":    is_first,
            "is_last":     is_last,
            "is_terminal": is_terminal,
        }

    def render(self):
        return self._env.render("rgb_array")

    def close(self):
        pass
