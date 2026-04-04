"""
Factored CEM planner for K-dog centralized shepherding.

Solves the joint-action explosion by factoring the joint distribution into
K independent per-dog distributions:

  logits: (H, K, 12)  instead of (H, 12^K)

Each CEM iteration:
  1. Sample N candidate action matrices (N, H, K) — K independent draws
  2. Roll out each candidate: K sequential pure_imagine steps per macro-step
     carry_0 -[a_0]-> c_1 -[a_1]-> ... -[a_{K-1}]-> c_K -> rew/con
  3. Select top-k by return, update per-dog logits

Complexity: O(N * H * K)  vs  O(N * 12^K) for joint CEM.
K=10 dogs: ~15k ops vs ~610B — fully tractable on GPU.

Usage:
  from factored_cem import make_factored_cem_fn
  cem_fn, cem_params = make_factored_cem_fn(agent, n_dogs=10,
                           horizon=6, n_candidates=256, n_iter=3, top_k=32)
  # dyn_carry: mean-dog RSSM state {'deter':(1,512),'stoch':(1,32,4)}
  actions = cem_fn(cem_params, dyn_carry, rng_key)   # shape (K,) int32
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(1, "/root/minecraft/dreamerv3")

import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj

N_SINGLE = 12


def make_factored_cem_fn(agent, n_dogs: int, horizon: int = 6,
                          n_candidates: int = 256, n_iter: int = 3,
                          top_k: int = 32):
    """
    Returns (jit_fn, params_dict).

    jit_fn(params, dyn_carry, rng_key) -> actions  shape (n_dogs,) int32

    dyn_carry: {'deter': (1, deter), 'stoch': (1, stoch, classes)}
    Built from the mean-dog projected 10-dim observation.
    """
    model = agent.model
    dyn   = model.dyn
    rew   = model.rew
    con   = model.con

    params_np = {k: np.array(v, dtype=np.array(v).dtype)
                 for k, v in agent.params.items()}

    pure_imagine = nj.pure(dyn.imagine)
    pure_rew     = nj.pure(rew.__call__)
    pure_con     = nj.pure(con.__call__)

    def feat2tensor(feat):
        deter = feat["deter"]
        stoch = feat["stoch"].reshape(deter.shape[0], -1)
        return jnp.concatenate([deter, stoch], axis=-1)

    def _imagine_one(params, carry, act_idx):
        act_dict = {"action": act_idx[None].astype(jnp.int32)}
        _, (new_carry, (feat, _)) = pure_imagine(
            params, carry, act_dict, 1, False, single=True,
            create=False, modify=False, seed=0)
        return new_carry, feat2tensor(feat)

    def _rollout_return(params, carry0, action_mat):
        """
        action_mat: (H, K) int32
        Roll out H macro-steps; each macro-step = K sequential imagine steps.
        Reward/survival evaluated after the last dog in each macro-step.
        """
        def macro_step(state, actions_k):
            # actions_k: (K,)
            carry, total, disc = state

            def dog_step(carry, a):
                new_carry, _ = _imagine_one(params, carry, a)
                return new_carry, None

            carry, _ = jax.lax.scan(dog_step, carry, actions_k)

            # evaluate reward/continuation after all K dogs have acted
            ft = feat2tensor({"deter": carry["deter"],
                              "stoch": carry["stoch"]})
            _, rew_dist = pure_rew(params, ft, 1,
                                   create=False, modify=False, seed=0)
            _, con_dist = pure_con(params, ft, 1,
                                   create=False, modify=False, seed=0)
            r  = rew_dist.pred()[0].astype(jnp.float32)
            sv = jax.nn.sigmoid(con_dist.logit[0]).astype(jnp.float32)
            total = total + disc * r
            disc  = disc  * 0.99 * sv
            return (carry, total, disc), None

        (_, total_return, _), _ = jax.lax.scan(
            macro_step,
            (carry0, jnp.float32(0.0), jnp.float32(1.0)),
            action_mat)                  # action_mat: (H, K)
        return total_return

    def factored_cem(params, dyn_carry, rng_key):
        dyn_carry = jax.tree.map(lambda x: x.astype(jnp.bfloat16), dyn_carry)

        H = horizon
        N = n_candidates
        K = n_dogs
        A = N_SINGLE
        top = top_k

        # logits per dog per timestep: (H, K, A)
        logits = jnp.zeros((H, K, A), dtype=jnp.float32)

        def cem_iter(logits, iter_key):
            probs = jax.nn.softmax(logits, axis=-1)     # (H, K, A)

            # sample (N, H, K) action matrices — K independent per step
            step_keys = jax.random.split(iter_key, H * K).reshape(H, K, 2)

            def sample_step(hk_probs_keys):
                # hk_probs_keys: probs (K,A), keys (K,2)
                step_p, step_k = hk_probs_keys
                return jax.vmap(
                    lambda k, p: jax.random.choice(k, A, shape=(N,), p=p)
                )(step_k, step_p)                        # (K, N)

            # seqs_hkn: (H, K, N)
            seqs_hkn = jax.vmap(sample_step)(
                (probs, step_keys))
            seqs = seqs_hkn.transpose(2, 0, 1)          # (N, H, K)

            # evaluate N candidates in parallel
            returns = jax.vmap(
                lambda mat: _rollout_return(params, dyn_carry, mat)
            )(seqs)                                      # (N,)

            # elite: top-k indices
            elite_idx  = jnp.argsort(returns)[-top:]
            elite_seqs = seqs[elite_idx]                 # (top, H, K)

            # update logits: count per (h, k, a)
            def update_hk(h, k):
                acts = elite_seqs[:, h, k]               # (top,)
                counts = jnp.zeros(A).at[acts].add(1.0)
                return jnp.log(counts / top + 1e-8)

            new_logits = jax.vmap(
                lambda h: jax.vmap(
                    lambda k: update_hk(h, k)
                )(jnp.arange(K))
            )(jnp.arange(H))                             # (H, K, A)

            return new_logits, returns[elite_idx].mean()

        iter_keys = jax.random.split(rng_key, n_iter)
        logits, _ = jax.lax.scan(cem_iter, logits, iter_keys)

        # return best first-step actions for each dog
        return jnp.argmax(logits[0], axis=-1).astype(jnp.int32)  # (K,)

    return jax.jit(factored_cem), params_np
