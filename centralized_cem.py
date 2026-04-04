"""
Centralized CEM planner for two-dog shepherding.

One DreamerV3 world model acts as a central controller: it simultaneously
plans a joint action j = a_A * 12 + a_B (144 choices) for both dogs.

How the frozen single-dog world model is reused without retraining:
  - Observation fed to the RSSM encoder uses the *mean dog position*
    (average of dog A and dog B coordinates), keeping the input distribution
    close to training.
  - Each joint horizon step is unrolled as TWO sequential imagine steps
    inside the RSSM:
        carry_0 --[a_A]--> carry_mid --[a_B]--> carry_1 --> rew/con
    This lets the world model "feel" how a_A changes the world before a_B
    acts, giving it implicit coordination signal.

Usage:
  from centralized_cem import make_centralized_cem_fn
  cem_fn, cem_params = make_centralized_cem_fn(agent, horizon=6,
                           n_candidates=256, n_iter=3, top_k=32)
  joint_action = int(cem_fn(cem_params, dyn_carry, rng_key))
  a_A, a_B = joint_action // 12, joint_action % 12
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(1, "/root/minecraft/dreamerv3")

import numpy as np
import jax
import jax.numpy as jnp
import ninjax as nj

N_SINGLE  = 12          # actions per dog
N_JOINT   = N_SINGLE ** 2  # 144


def make_centralized_cem_fn(agent, horizon: int = 6, n_candidates: int = 256,
                             n_iter: int = 3, top_k: int = 32):
    """
    Returns (jit_fn, params_dict).

    jit_fn(params, dyn_carry, rng_key) -> best_joint_action (int scalar, 0..143)

    dyn_carry: {'deter': (1, deter), 'stoch': (1, stoch, classes)}
    The carry should be the RSSM state after encoding the latest
    projected-10-dim observation (mean dog position).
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
        """Single RSSM step; returns (new_carry, feat_tensor)."""
        act_dict = {"action": act_idx[None].astype(jnp.int32)}
        _, (new_carry, (feat, _)) = pure_imagine(
            params, carry, act_dict, 1, False, single=True,
            create=False, modify=False, seed=0)
        return new_carry, feat2tensor(feat)

    def _rollout_return(params, carry0, joint_seq):
        """
        Roll out H joint steps.  Each joint step j is split into a_A = j//12
        and a_B = j%12, executed sequentially inside the RSSM.
        Reward/continuation are evaluated after a_B.
        """
        def step_fn(state, j):
            carry, total, disc = state
            a_A = j // N_SINGLE
            a_B = j  % N_SINGLE

            # Dog A acts first
            carry_mid, _    = _imagine_one(params, carry,     a_A)
            # Dog B acts second
            carry_new, ft_b = _imagine_one(params, carry_mid, a_B)

            _, rew_dist = pure_rew(params, ft_b, 1,
                                   create=False, modify=False, seed=0)
            _, con_dist = pure_con(params, ft_b, 1,
                                   create=False, modify=False, seed=0)

            r  = rew_dist.pred()[0].astype(jnp.float32)
            sv = jax.nn.sigmoid(con_dist.logit[0]).astype(jnp.float32)

            total = total + disc * r
            disc  = disc  * 0.99 * sv
            return (carry_new, total, disc), None

        (_, total_return, _), _ = jax.lax.scan(
            step_fn,
            (carry0, jnp.float32(0.0), jnp.float32(1.0)),
            joint_seq)
        return total_return

    def centralized_cem(params, dyn_carry, rng_key):
        dyn_carry = jax.tree.map(lambda x: x.astype(jnp.bfloat16), dyn_carry)

        H = horizon
        N = n_candidates
        K = top_k
        A = N_JOINT   # 144

        logits = jnp.zeros((H, A), dtype=jnp.float32)

        def cem_iter(logits, iter_key):
            probs     = jax.nn.softmax(logits, axis=-1)       # (H, A)
            step_keys = jax.random.split(iter_key, H)
            seqs = jax.vmap(
                lambda k, p: jax.random.choice(k, A, shape=(N,), p=p)
            )(step_keys, probs)                                # (H, N)
            seqs = seqs.T                                      # (N, H)

            returns = jax.vmap(
                lambda seq: _rollout_return(params, dyn_carry, seq)
            )(seqs)                                            # (N,)

            elite_idx  = jnp.argsort(returns)[-K:]
            elite_seqs = seqs[elite_idx]                       # (K, H)
            counts = jax.vmap(
                lambda h: jnp.zeros(A).at[elite_seqs[:, h]].add(1.0)
            )(jnp.arange(H))                                   # (H, A)
            new_logits = jnp.log(counts / K + 1e-8)
            return new_logits, returns[elite_idx].mean()

        iter_keys = jax.random.split(rng_key, n_iter)
        logits, _ = jax.lax.scan(cem_iter, logits, iter_keys)

        return jnp.argmax(logits[0]).astype(jnp.int32)

    return jax.jit(centralized_cem), params_np
