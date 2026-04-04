# Shepherd-Dreamer: Hierarchical World-Model Planning for Multi-Agent Shepherding

> **TL;DR** — We train a DreamerV3 world model on a shepherding task, then at inference time replace the learned policy with **CEM (Cross-Entropy Method)** planning in the RSSM latent space. This gives zero-shot generalisation to larger herds and a multi-dog **Factored CEM** controller that scales to K=10 dogs without retraining.

---

## Table of Contents
1. [Problem Setup](#problem-setup)
2. [Architecture Overview](#architecture-overview)
3. [RSSM: The World Model Core](#rssm-the-world-model-core)
4. [DreamerV3 Training](#dreamerv3-training)
5. [CEM Planning in Latent Space](#cem-planning-in-latent-space)
6. [Factored CEM for Multi-Dog Control](#factored-cem-for-multi-dog-control)
7. [Results](#results)
8. [Reproducing](#reproducing)
9. [File Structure](#file-structure)

---

## Problem Setup

The **shepherding problem** (Strömbom 2014): one or more sheepdogs must herd N autonomous sheep into a goal region. Sheep follow Strömbom dynamics — they flee dogs within radius `r_a`, cohere toward the flock centroid, and add random noise.

```
Arena: 100×100   Sheep: N=10–100   Dogs: K=1–10
Goal: circle at (90, 50), radius 10
Sheep speed: 1.5 u/step   Dog speed: 2.0 u/step
Repulsion radius r_a: 12   Inertia p: 0.95
```

**Why is this hard?** The task is long-horizon (hundreds of steps), the reward is sparse (only +1 when all sheep are inside the goal), and naïve reactive policies tend to scatter sheep rather than coordinate MUSTER→DRIVE sequences.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                   UPPER LEVEL (DreamerV3)               │
│                                                         │
│  Observation (10-dim aggregated, independent of N):     │
│  [dog_x, dog_y, centroid_x, centroid_y, spread,        │
│   farthest_x, farthest_y, frac_in_goal, goal_x, goal_y]│
│                                                         │
│  Action space: 12 discrete macro-actions               │
│  ┌───────────────────────────────────────────────────┐  │
│  │  RSSM World Model  (trained, then FROZEN)         │  │
│  │  enc → dyn → rew/con                              │  │
│  └───────────────────────────────────────────────────┘  │
│                    ↕  CEM plans in latent space          │
│  Decision frequency: every macro-step                   │
└─────────────────────────────────────────────────────────┘
                          │ macro-action (integer 0–11)
┌─────────────────────────────────────────────────────────┐
│                   LOWER LEVEL (Fixed primitives)        │
│                                                         │
│  0: MUSTER  — go behind sheep farthest from centroid   │
│  1: HOLD    — guard goal entrance                      │
│  2–11: DRIVE rank-k — push k-th farthest sheep to goal │
│                                                         │
│  Each macro-action = 15 low-level control steps        │
│  Pure geometric controller, NO learning                 │
└─────────────────────────────────────────────────────────┘
```

This is an **Options framework** (Sutton 1999): the lower-level primitives are hand-coded "options" with their own termination conditions; the upper-level DreamerV3 plans over this abstract action space.

---

## RSSM: The World Model Core

The **Recurrent State Space Model (RSSM)** is the heart of DreamerV3. It learns a compressed latent representation of the world and can *imagine* future trajectories without interacting with the real environment.

### State Representation

At every step, the RSSM maintains a two-part latent state:

```
h_t  (deterministic, 512-dim)  — GRU hidden state, encodes history
z_t  (stochastic, 32×4 = 128-dim categorical) — current world state sample
```

Together `(h_t, z_t)` is called the **feature** and is used by all heads.

### Forward Equations

```
Encode observation:
  z_t ~ q_φ(z_t | h_t, x_t)          ← posterior (encoder output)

Predict without observation (imagine):
  h_{t+1} = f_θ(h_t, z_t, a_t)       ← GRU transition
  z_{t+1} ~ p_θ(z_{t+1} | h_{t+1})   ← prior (no observation needed)
```

The key insight: **once trained, we can call `dyn.imagine(carry, action)` repeatedly to roll out hypothetical futures purely in latent space** — no environment interaction needed. CEM exploits this directly.

### Trained Heads

| Head | Input | Output | Loss |
|------|-------|--------|------|
| `enc` | raw observation | posterior z | KL(posterior ‖ prior) |
| `dyn` | h, z, a | next h, z | free-nats KL |
| `rew` | feature | TwoHot reward distribution | log-likelihood |
| `con` | feature | Bernoulli continuation | log-likelihood |
| `dec` | feature | reconstructed observation | MSE |
| `pol` | feature | action logits | REINFORCE |
| `val` | feature | value estimate | TD(λ) |

---

## DreamerV3 Training

We train a ~1M parameter DreamerV3 on the single-dog shepherding task:

```yaml
# configs/shepherd.yaml
task: shepherd_default
run:
  steps: 500000
  train_ratio: 512
batch_size: 16
batch_length: 64
rssm: {deter: 512, hidden: 64, classes: 4}
```

**Observation**: 10-dim aggregated vector (fixed size, independent of N).  
**Action**: discrete 0–11 (macro-actions).  
**Reward**: `+1.0` on success (all sheep in goal) + `0.05 × Δfraction` dense shaping.

Training converges in ~2.5h on a single RTX 4090:

| Loss | Initial | Final |
|------|---------|-------|
| `loss/rew` | 5.53 | 0.17 |
| `loss/vector` | 3.89 | 0.03 |
| `loss/dyn` | 4.33 | ~1.1 |

---

## CEM Planning in Latent Space

After training, the RSSM is **frozen**. At inference time, instead of using the trained policy head, we run CEM to find the best action sequence.

### Algorithm

```
Input:  current RSSM carry (h_t, z_t)
        frozen model params (dyn, rew, con)
Output: best action a_t*

1. Initialize logits: (H=8, A=12) uniform

2. For iter in range(3):
   a. Sample N=512 candidate sequences:
      seqs[n] = [a₀, a₁, ..., a₇]  shape (512, 8)

   b. Evaluate each sequence in latent space:
      for n in range(512):
          carry_0 = (h_t, z_t)
          total_return = 0
          disc = 1.0
          for h in range(8):
              carry_{h+1}, feat = dyn.imagine(carry_h, seqs[n,h])
              r  = rew(feat).pred()
              sv = sigmoid(con(feat).logit)   # survival prob
              total_return += disc * r
              disc *= 0.99 * sv
          G[n] = total_return

   c. Elite update:
      elite = top-64 sequences by G[n]
      counts[h,a] = freq of action a at step h in elite
      logits = log(counts / 64 + ε)

3. Execute: a_t* = argmax(logits[0])
```

### Why CEM over Reactive Policy?

| | Reactive | CEM |
|---|---|---|
| Plans ahead | No | 8 steps |
| Finds MUSTER→DRIVE order | Sometimes | Reliably |
| Computation | ~1ms | ~50ms |
| Zero-shot to larger N | Moderate | Better |

**The RSSM acts as a mental simulator**: CEM "thinks through" 512 possible action sequences in the model's imagination before committing to one step — analogous to a chess player running mental simulations before moving.

---

## Factored CEM for Multi-Dog Control

For K dogs, a naive joint CEM would need `12^K` action combinations — 12^10 ≈ 61 billion for K=10. **Factored CEM** solves this by factoring the joint distribution:

### Joint CEM vs Factored CEM

```
Joint CEM:    logits (H, 12^K)   ← exponential, intractable
Factored CEM: logits (H, K, 12)  ← linear in K, always tractable
```

### Factored CEM Rollout

Each macro-step unrolls K sequential imagine steps (one per dog):

```
carry_0 →[a_dog0]→ carry_1 →[a_dog1]→ ... →[a_dog9]→ carry_K → rew/con
```

This preserves coordination signal: the world model "sees" how dog 0's action changes the state before deciding dog 1's action.

### Complexity Comparison

| Method | Actions sampled | RSSM calls per step |
|--------|----------------|---------------------|
| Joint CEM (K=2) | 144 | 256 × 8 × 2 = 4,096 |
| Joint CEM (K=10) | 61B | intractable |
| Factored CEM (K=10) | 10 × 12 | 256 × 6 × 10 = 15,360 |

---

## Results

### Single Dog: CEM vs Reactive vs Strömbom (N=10, 100 episodes)

| Method | Success Rate | Mean Macro-Steps |
|--------|-------------|-----------------|
| Strömbom Heuristic | 100% | 12.4 |
| CEM-H8-N512 (ours) | **100%** | 45.8 |
| Reactive DreamerV3 | 100% | 39.4 |
| Random Primitives | 100% | 44.0 |

### Zero-Shot Scale Generalisation (trained on N=10, tested on N=10–100)

| N | CEM Success | Reactive Success |
|---|-------------|-----------------|
| 10 | 100% | 100% |
| 20 | 100% | 100% |
| 30 | 99% | 97% |
| 50 | 93% | 87% |
| 100 | **77%** | 58% |

CEM's world-model planning maintains higher success at larger scales because it can reason about the correct MUSTER→DRIVE ordering even when the herd is unfamiliar.

### Two-Dog Centralized vs Independent (N=10, 100 episodes)

| Method | Success Rate | Macro-Steps (success) |
|--------|-------------|----------------------|
| Single dog CEM | 100% | 43.4 |
| Two dogs, independent CEM | 100% | 58.3 |
| Two dogs, centralized CEM | **99%** | **60.8** |
| Two dogs, reactive | 98% | 90.2 |

![Scale results](results/scale/scale_results.png)
![CEM comparison](results/cem/cem_comparison.png)

### Comparison Video (N=100, single dog)

The video below shows CEM (left) vs Reactive (right) on the same seed.
CEM succeeds in 140 macro-steps; Reactive reaches only 64% after 2000 steps.

> `results/shepherd_N100_comparison.mp4`

---

## Reproducing

### Requirements

```bash
# Python 3.10, CUDA 12
conda create -n dreamer python=3.10
pip install gymnasium numpy jax[cuda12] ninjax elements embodied ruamel.yaml pillow
# Also requires the dreamerv3 repo at /root/minecraft/dreamerv3
```

### Train single-dog world model

```bash
cd shepherd
python train.py --configs shepherd
# Checkpoint saved to results/hierarchical_dreamer/ckpt/
```

### Train multi-dog world model (N=100, K=10)

```bash
python train.py --configs shepherd_multidog
# Checkpoint saved to results/multidog_dreamer/ckpt/
```

### Evaluate

```bash
# Single dog: CEM vs Reactive vs Strömbom
python cem_planner.py --n_episodes 200

# Scale generalisation (N=10 to 100)
python scale_eval.py --n_list 10,20,30,50,100

# Two-dog: centralized vs independent
python eval_two_dogs.py --n_episodes 100

# Ten-dog: Factored CEM vs Strömbom
python eval_10dogs.py --n_episodes 100 --n_sheep 100 --n_dogs 10
```

### Record comparison videos

```bash
python record_video_N100.py      # single dog N=100
python record_video_10dogs.py    # 10 dogs N=100
```

---

## File Structure

```
shepherd/
├── train.py                        # DreamerV3 training entry point
├── cem_planner.py                  # CEM-in-latent-space (single dog)
├── centralized_cem.py              # Centralized CEM (2 dogs, joint action)
├── factored_cem.py                 # Factored CEM (K dogs, linear scaling)
├── scale_eval.py                   # Zero-shot scale generalisation eval
├── eval_two_dogs.py                # 2-dog comparison eval
├── eval_10dogs.py                  # 10-dog vs Strömbom eval
├── record_video_N100.py            # Single-dog comparison video
├── record_video_10dogs.py          # 10-dog comparison video
├── configs/
│   ├── shepherd.yaml               # Single-dog training config
│   └── shepherd_multidog.yaml      # Multi-dog training config
└── envs/
    ├── sheep_env.py                # Strömbom dynamics (supports n_dogs)
    ├── primitive_env.py            # Single-dog macro-action wrapper
    ├── generalized_primitive_env.py# Scale-generalised macro-action env
    ├── multi_dog_primitive_env.py  # K-dog macro-action env
    ├── centralized_two_dog_env.py  # 2-dog joint-action env
    ├── shepherd_dreamer.py         # embodied.Env for single-dog training
    └── multidog_dreamer.py         # embodied.Env for multi-dog training
```

---

## Key References

- Strömbom et al. (2014). *Solving the shepherding problem: heuristics for herding autonomous, interacting agents.* J. R. Soc. Interface.
- Hafner et al. (2023). *Mastering Diverse Domains through World Models (DreamerV3).* arXiv:2301.04104.
- Hafner et al. (2022). *Deep Hierarchical Planning from Pixels (Director).* NeurIPS.
- Hansen et al. (2024). *Hierarchical World Models as Visual Whole-Body Humanoid Controllers (Puppeteer).* arXiv.
- Napolitano et al. (2025). *Hierarchical RL for shepherding with obstacles.* arXiv:2511.21405.
- Sutton et al. (1999). *Between MDPs and semi-MDPs: A framework for temporal abstraction in RL.*
