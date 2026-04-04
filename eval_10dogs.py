"""
10-dog vs SOTA evaluation.

N=100 sheep, K=10 dogs, 100 episodes (resume-safe).

Methods:
  stromberg_multidog  — Strömbom-style coordinated multi-dog heuristic
  factored_cem        — Factored CEM centralized controller (ours)
                        Uses the multi-dog trained DreamerV3 world model.

Strömbom multi-dog heuristic (coordinated):
  - if spread > threshold: all dogs MUSTER
  - else: dog k drives sheep at rank k (strict partition, no overlap)
    rank 0..9 → dog 0..9 (one sheep per dog, 10 dogs / 100 sheep)
    each dog cycles through its assigned sheep ranks (k, k+10, k+20, ...)
  - if fraction > 0.8: all dogs HOLD

Results: results/10dogs/results_N{N}_K{K}.jsonl
"""

import sys, json, time, argparse, pathlib, warnings, pickle
warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(1, "/root/minecraft/dreamerv3")

import numpy as np
import jax
import jax.numpy as jnp

import ruamel.yaml as yaml
import elements

from envs.multi_dog_primitive_env  import MultiDogPrimitiveEnv
from envs.multidog_dreamer          import MultiDogShepherdEnv
from factored_cem                   import make_factored_cem_fn

RESULTS_DIR = pathlib.Path(__file__).parent / "results" / "10dogs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MULTIDOG_CKPT_DIR = pathlib.Path(__file__).parent / "results" / "multidog_dreamer" / "ckpt"
CONFIG_BASE       = "/root/minecraft/dreamerv3/dreamerv3/configs.yaml"
CONFIG_MULTIDOG   = str(pathlib.Path(__file__).parent / "configs" / "shepherd_multidog.yaml")

MUSTER_THRESH = 0.12
N_ACTIONS     = 12


# ------------------------------------------------------------------
# Build multi-dog agent from checkpoint
# ------------------------------------------------------------------
def build_multidog_agent():
    from dreamerv3.agent import Agent

    configs = yaml.YAML(typ="safe").load(elements.Path(CONFIG_BASE).read())
    configs.update(yaml.YAML(typ="safe").load(open(CONFIG_MULTIDOG).read()))
    config = elements.Config(configs["defaults"]).update(configs["shepherd_multidog"])

    dummy_env = MultiDogShepherdEnv(n_sheep=100, n_dogs=10)
    obs_space = dict(dummy_env.obs_space)
    act_space = {k: v for k, v in dummy_env.act_space.items() if k != "reset"}

    agent_cfg = elements.Config(
        **config.agent,
        logdir="/tmp/multidog_agent",
        seed=0,
        jax={**dict(config.jax), "precompile": False, "prealloc": False,
             "transfer_guard": False},
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=0,
        replicas=1,
    )
    pathlib.Path("/tmp/multidog_agent").mkdir(exist_ok=True)
    agent = Agent(obs_space, act_space, agent_cfg)

    # Find latest checkpoint (nested: ckpt/<timestamp>/ckpt/<timestamp>/agent.pkl)
    ckpt_dirs = sorted(MULTIDOG_CKPT_DIR.glob("**/agent.pkl"))
    if not ckpt_dirs:
        raise FileNotFoundError(f"No checkpoint found under {MULTIDOG_CKPT_DIR}")
    ckpt_path = ckpt_dirs[-1]
    ckpt_data = pickle.load(open(ckpt_path, "rb"))
    agent.load(ckpt_data)
    print(f"Loaded multi-dog checkpoint: {ckpt_path}")
    print(f"  counters: {ckpt_data['counters']}")
    return agent


def _make_obs(obs12, reward, is_first):
    return {
        "vector":      np.array([obs12], dtype=np.float32),
        "reward":      np.array([reward],  dtype=np.float32),
        "is_first":    np.array([is_first], dtype=bool),
        "is_last":     np.array([False],    dtype=bool),
        "is_terminal": np.array([False],    dtype=bool),
    }


# ------------------------------------------------------------------
# Strömbom coordinated heuristic
# ------------------------------------------------------------------
def stromberg_coord_actions(obs_list, n_dogs, dog_cycle):
    """
    dog_cycle[k]: which batch of ranks dog k is currently targeting.
    Returns (actions, updated dog_cycle).
    """
    obs0   = obs_list[0]
    spread = float(obs0[4])
    frac   = float(obs0[7])

    if spread > MUSTER_THRESH:
        return [0] * n_dogs, dog_cycle

    if frac > 0.8:
        return [1] * n_dogs, dog_cycle

    actions = []
    for k in range(n_dogs):
        rank = (k + dog_cycle[k] * n_dogs) % 10
        actions.append(2 + rank)
    return actions, dog_cycle


# ------------------------------------------------------------------
# Episode runners
# ------------------------------------------------------------------
def run_stromberg(seed, n_sheep, n_dogs):
    env       = MultiDogPrimitiveEnv(n_sheep=n_sheep, n_dogs=n_dogs, seed=seed)
    obs_list  = list(env.reset())
    done      = False
    total_r   = 0.0
    steps     = 0
    dog_cycle = [0] * n_dogs

    while not done:
        actions, dog_cycle = stromberg_coord_actions(obs_list, n_dogs, dog_cycle)
        obs_tuple, r, done, info = env.step(actions)
        obs_list = list(obs_tuple)
        total_r += r
        steps   += 1

    return _result("stromberg_multidog", seed, n_sheep, n_dogs, info, steps)


def run_factored_cem(seed, n_sheep, n_dogs, agent, cem_fn, cem_params, dummy_env):
    env       = MultiDogPrimitiveEnv(n_sheep=n_sheep, n_dogs=n_dogs, seed=seed)
    obs_list  = list(env.reset())
    done      = False
    total_r   = 0.0
    steps     = 0
    carry     = agent.init_policy(1)
    rng       = jax.random.PRNGKey(seed)
    cur_dog   = 0

    while not done:
        # Build 12-dim obs for current dog (same as MultiDogShepherdEnv._make_obs12)
        obs_dog = obs_list[cur_dog]
        dogs    = env._env.dog_pos
        L       = env.L
        dog_spread        = float(np.std(dogs, axis=0).mean()) / L
        min_dog_goal_dist = float(np.linalg.norm(dogs - env.goal, axis=1).min()) / L
        obs12 = np.array([
            obs_dog[0], obs_dog[1],
            obs_dog[2], obs_dog[3],
            obs_dog[4],
            obs_dog[5], obs_dog[6],
            obs_dog[7],
            obs_dog[8], obs_dog[9],
            dog_spread, min_dog_goal_dist,
        ], dtype=np.float32)

        od    = _make_obs(obs12, total_r, steps == 0)
        carry, _, _ = agent.policy(carry, od)
        dc    = {"deter": jnp.array(carry[1]["deter"]),
                 "stoch": jnp.array(carry[1]["stoch"])}
        rng, sk = jax.random.split(rng)
        actions  = cem_fn(cem_params, dc, sk)

        cur_dog = (cur_dog + 1) % n_dogs
        obs_tuple, r, done, info = env.step(actions.tolist())
        obs_list = list(obs_tuple)
        total_r += r
        steps   += 1

    return _result("factored_cem", seed, n_sheep, n_dogs, info, steps)


def _result(method, seed, n_sheep, n_dogs, info, steps):
    return {
        "method":           method,
        "success":          bool(info["fraction_in_goal"] >= 1.0),
        "fraction_in_goal": float(info["fraction_in_goal"]),
        "macro_steps":      steps,
        "low_level_steps":  steps * 15,
        "seed":             seed,
        "n_sheep":          n_sheep,
        "n_dogs":           n_dogs,
    }


def summarize(results):
    succ       = [r["success"]         for r in results]
    steps      = [r["macro_steps"]     for r in results]
    ll         = [r["low_level_steps"] for r in results]
    succ_steps = [r["macro_steps"] for r in results if r["success"]] or [0]
    return {
        "success_rate":          float(np.mean(succ)),
        "mean_macro_steps":      float(np.mean(steps)),
        "mean_macro_steps_succ": float(np.mean(succ_steps)),
        "mean_low_level_steps":  float(np.mean(ll)),
        "n_episodes":            len(results),
        "n_success":             int(sum(succ)),
    }


# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--n_sheep",    type=int, default=100)
    parser.add_argument("--n_dogs",     type=int, default=10)
    args = parser.parse_args()

    N = args.n_sheep
    K = args.n_dogs
    E = args.n_episodes

    print(f"Setup: N={N} sheep, K={K} dogs, {E} episodes")
    print("Loading multi-dog agent...")
    agent = build_multidog_agent()

    print(f"Compiling Factored CEM (K={K}, H=6, N=256)...")
    dummy_env  = MultiDogShepherdEnv(n_sheep=N, n_dogs=K)
    cem_fn, cem_params = make_factored_cem_fn(
        agent, n_dogs=K, horizon=6, n_candidates=256, n_iter=3, top_k=32)
    cem_fn(cem_params,
           {"deter": jnp.zeros((1, 512)), "stoch": jnp.zeros((1, 32, 4))},
           jax.random.PRNGKey(0))
    print("  Factored CEM compiled.")

    rng_np = np.random.default_rng(42 + N + K)
    seeds  = [int(rng_np.integers(0, 2**31)) for _ in range(E)]

    out_file  = RESULTS_DIR / f"results_N{N}_K{K}.jsonl"
    done_keys = set()
    all_results = {"stromberg_multidog": [], "factored_cem": []}

    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                m = r.get("method")
                key = (m, r["seed"])
                if key not in done_keys and m in all_results:
                    done_keys.add(key)
                    all_results[m].append(r)
        total_done = sum(len(v) for v in all_results.values())
        print(f"Resuming: {total_done} results already saved.")

    methods_fns = [
        ("stromberg_multidog",
         lambda s: run_stromberg(s, N, K)),
        ("factored_cem",
         lambda s: run_factored_cem(s, N, K, agent, cem_fn, cem_params, dummy_env)),
    ]

    with open(out_file, "a") as f:
        for ep_idx, seed in enumerate(seeds):
            for method, fn in methods_fns:
                if (method, seed) in done_keys:
                    continue
                r = fn(seed)
                all_results[method].append(r)
                done_keys.add((method, seed))
                f.write(json.dumps(r) + "\n")
                f.flush()

            if (ep_idx + 1) % 10 == 0 or ep_idx == E - 1:
                print(f"Episode {ep_idx+1}/{E}")
                for m in ("stromberg_multidog", "factored_cem"):
                    res = all_results[m]
                    if not res:
                        continue
                    s = summarize(res)
                    print(f"  {m:22s}  succ={s['success_rate']:.3f}  "
                          f"steps={s['mean_macro_steps']:.1f}  "
                          f"succ_steps={s['mean_macro_steps_succ']:.1f}")

    print("\n=== FINAL SUMMARY ===")
    print(f"{'Method':22s}  {'SuccRate':>8}  {'MeanSteps':>10}  "
          f"{'SuccSteps':>10}  {'LLSteps':>10}")
    print("-" * 70)
    for m in ("stromberg_multidog", "factored_cem"):
        s = summarize(all_results[m])
        print(f"{m:22s}  {s['success_rate']:8.3f}  "
              f"{s['mean_macro_steps']:10.1f}  "
              f"{s['mean_macro_steps_succ']:10.1f}  "
              f"{s['mean_low_level_steps']:10.0f}")

    summary_file = RESULTS_DIR / f"summary_N{N}_K{K}.json"
    with open(summary_file, "w") as f:
        json.dump({m: summarize(all_results[m])
                   for m in ("stromberg_multidog", "factored_cem")}, f, indent=2)
    print(f"\nSummary saved: {summary_file}")


if __name__ == "__main__":
    main()
