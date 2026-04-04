"""
Two-dog evaluation: parameter sharing vs centralized controller.

Compares four strategies on the same episodes (N=10 sheep, 100 episodes):
  single_cem        — single dog, CEM-H8-N512 (baseline)
  two_reactive      — two dogs, each independent reactive policy
  two_cem           — two dogs, each independent CEM (no coordination)
  centralized_cem   — ONE central DreamerV3 plans joint action (a_A, a_B)
                      simultaneously via CEM-H6-N256 over 144 joint actions

Results saved to results/two_dogs/results_N{N}.jsonl (resume-safe).

Usage:
  python eval_two_dogs.py [--n_episodes 100] [--n_sheep 10]
"""

import sys, json, time, argparse, pathlib, warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(1, "/root/minecraft/dreamerv3")

import numpy as np
import jax
import jax.numpy as jnp

from envs.generalized_primitive_env   import GeneralizedPrimitiveEnv
from envs.multi_dog_primitive_env      import MultiDogPrimitiveEnv
from envs.centralized_two_dog_env      import CentralizedTwoDogEnv
from cem_planner    import build_agent, make_cem_fn, _make_obs
from centralized_cem import make_centralized_cem_fn

RESULTS_DIR = pathlib.Path(__file__).parent / "results" / "two_dogs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_METHODS = ("single_cem", "two_reactive", "two_cem", "centralized_cem")


# ------------------------------------------------------------------
def run_single_cem(seed, n_sheep, agent, cem_fn, cem_params):
    env     = GeneralizedPrimitiveEnv(n_sheep=n_sheep, seed=seed)
    obs     = env.reset()
    done    = False
    total_r = 0.0
    steps   = 0
    carry   = agent.init_policy(1)
    rng     = jax.random.PRNGKey(seed)

    while not done:
        od = _make_obs(obs, total_r, steps == 0)
        carry, acts, _ = agent.policy(carry, od)
        dc = {"deter": jnp.array(carry[1]["deter"]),
              "stoch": jnp.array(carry[1]["stoch"])}
        rng, sk = jax.random.split(rng)
        action = int(cem_fn(cem_params, dc, sk))
        obs, r, done, info = env.step(action)
        total_r += r
        steps   += 1

    return _result("single_cem", seed, n_sheep, info, steps)


# ------------------------------------------------------------------
def run_two_dogs(method, seed, n_sheep, agent, cem_fn, cem_params):
    env          = MultiDogPrimitiveEnv(n_sheep=n_sheep, seed=seed)
    obs_a, obs_b = env.reset()
    done         = False
    total_r      = 0.0
    steps        = 0
    carry_a      = agent.init_policy(1)
    carry_b      = agent.init_policy(1)
    rng_a        = jax.random.PRNGKey(seed)
    rng_b        = jax.random.PRNGKey(seed + 100000)

    while not done:
        od_a = _make_obs(obs_a, total_r, steps == 0)
        od_b = _make_obs(obs_b, total_r, steps == 0)
        carry_a, acts_a, _ = agent.policy(carry_a, od_a)
        carry_b, acts_b, _ = agent.policy(carry_b, od_b)

        if method == "two_reactive":
            action_a = int(acts_a["action"][0])
            action_b = int(acts_b["action"][0])
        else:
            dc_a = {"deter": jnp.array(carry_a[1]["deter"]),
                    "stoch": jnp.array(carry_a[1]["stoch"])}
            dc_b = {"deter": jnp.array(carry_b[1]["deter"]),
                    "stoch": jnp.array(carry_b[1]["stoch"])}
            rng_a, sk_a = jax.random.split(rng_a)
            rng_b, sk_b = jax.random.split(rng_b)
            action_a = int(cem_fn(cem_params, dc_a, sk_a))
            action_b = int(cem_fn(cem_params, dc_b, sk_b))

        (obs_a, obs_b), r, done, info = env.step((action_a, action_b))
        total_r += r
        steps   += 1

    return _result(method, seed, n_sheep, info, steps)


# ------------------------------------------------------------------
def run_centralized_cem(seed, n_sheep, agent, cent_cem_fn, cent_cem_params):
    env   = CentralizedTwoDogEnv(n_sheep=n_sheep, seed=seed)
    obs12 = env.reset()
    done  = False
    total_r = 0.0
    steps   = 0
    carry   = agent.init_policy(1)
    rng     = jax.random.PRNGKey(seed)

    while not done:
        obs10 = env.project_to_10dim(obs12)
        od    = _make_obs(obs10, total_r, steps == 0)

        carry, _, _ = agent.policy(carry, od)
        dc = {"deter": jnp.array(carry[1]["deter"]),
              "stoch": jnp.array(carry[1]["stoch"])}
        rng, sk   = jax.random.split(rng)
        j         = int(cent_cem_fn(cent_cem_params, dc, sk))
        obs12, r, done, info = env.step(j)
        total_r  += r
        steps    += 1

    return _result("centralized_cem", seed, n_sheep, info, steps)


# ------------------------------------------------------------------
def _result(method, seed, n_sheep, info, steps):
    return {
        "method":           method,
        "success":          bool(info["fraction_in_goal"] >= 1.0),
        "fraction_in_goal": float(info["fraction_in_goal"]),
        "macro_steps":      steps,
        "seed":             seed,
        "n_sheep":          n_sheep,
    }


def summarize(results):
    succ       = [r["success"]     for r in results]
    steps      = [r["macro_steps"] for r in results]
    succ_steps = [r["macro_steps"] for r in results if r["success"]] or [0]
    return {
        "success_rate":          float(np.mean(succ)),
        "mean_macro_steps":      float(np.mean(steps)),
        "mean_macro_steps_succ": float(np.mean(succ_steps)),
        "n_episodes":            len(results),
        "n_success":             int(sum(succ)),
    }


# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--n_sheep",    type=int, default=10)
    args = parser.parse_args()

    N = args.n_sheep
    E = args.n_episodes

    print("Loading agent...")
    agent, _ = build_agent()

    print("Compiling single-dog CEM (H=8, N=512)...")
    cem_fn, cem_params = make_cem_fn(
        agent, horizon=8, n_candidates=512, n_iter=3, top_k=64, n_actions=12)
    cem_fn(cem_params,
           {"deter": jnp.zeros((1, 512)), "stoch": jnp.zeros((1, 32, 4))},
           jax.random.PRNGKey(0))
    print("  single-dog CEM compiled.")

    print("Compiling centralized CEM (H=6, N=256, A=144)...")
    cent_fn, cent_params = make_centralized_cem_fn(
        agent, horizon=6, n_candidates=256, n_iter=3, top_k=32)
    cent_fn(cent_params,
            {"deter": jnp.zeros((1, 512)), "stoch": jnp.zeros((1, 32, 4))},
            jax.random.PRNGKey(0))
    print("  centralized CEM compiled.")

    rng_np = np.random.default_rng(42)
    seeds  = [int(rng_np.integers(0, 2**31)) for _ in range(E)]

    out_file  = RESULTS_DIR / f"results_N{N}.jsonl"
    done_keys = set()
    all_results = {m: [] for m in ALL_METHODS}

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
        ("single_cem",
         lambda s: run_single_cem(s, N, agent, cem_fn, cem_params)),
        ("two_reactive",
         lambda s: run_two_dogs("two_reactive", s, N, agent, cem_fn, cem_params)),
        ("two_cem",
         lambda s: run_two_dogs("two_cem", s, N, agent, cem_fn, cem_params)),
        ("centralized_cem",
         lambda s: run_centralized_cem(s, N, agent, cent_fn, cent_params)),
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
                for m in ALL_METHODS:
                    res = all_results[m]
                    if not res:
                        continue
                    s = summarize(res)
                    print(f"  {m:18s}  succ={s['success_rate']:.3f}  "
                          f"steps={s['mean_macro_steps']:.1f}  "
                          f"succ_steps={s['mean_macro_steps_succ']:.1f}")

    print("\n=== FINAL SUMMARY ===")
    print(f"{'Method':18s}  {'SuccRate':>8}  {'MeanSteps':>10}  {'SuccSteps':>10}")
    print("-" * 55)
    for m in ALL_METHODS:
        s = summarize(all_results[m])
        print(f"{m:18s}  {s['success_rate']:8.3f}  "
              f"{s['mean_macro_steps']:10.1f}  "
              f"{s['mean_macro_steps_succ']:10.1f}")

    summary_file = RESULTS_DIR / f"summary_N{N}.json"
    with open(summary_file, "w") as f:
        json.dump({m: summarize(all_results[m]) for m in ALL_METHODS},
                  f, indent=2)
    print(f"\nSummary saved: {summary_file}")


if __name__ == "__main__":
    main()
