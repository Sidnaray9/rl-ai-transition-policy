"""
eval_stress.py
--------------------------------------------------------------------
Step 2A - Zero-shot stress evaluation.

Loads the 5 calm-trained PPO models (ppo_stable_seed{N}.zip) and
evaluates them in the STRESS scenario without any retraining.

Produces:
  results/stress_eval_plot.png
  results/stress_summary.txt

Nothing is trained or overwritten. Core env and reward are untouched.
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from gym_env import GovernmentGymEnv
from ai_transition_env import rule_based_policy, State

# ── Run suffix ─────────────────────────────────────────────────────────────────
# See the note in train_ppo.py. "_v2" = Calibration B (default); "" = the frozen
# Calibration-A arm.
SUFFIX = os.environ.get("SUFFIX", "_v2")

SEEDS       = [0, 1, 2, 3, 4]
N_EPISODES  = 20
HORIZON     = 80

# ── Calm reference numbers ─────────────────────────────────────────────────────
# Read from the Step 1 handoff for THIS suffix - never hardcoded. Hardcoding is
# how Calibration-A numbers previously leaked across calibration arms; if the
# matching Step 1 run has not happened, fail loudly instead of substituting
# numbers from a different calibration.
_calm_path = f"results/summary{SUFFIX}.json"
if not os.path.exists(_calm_path):
    sys.exit(
        f"ERROR: {_calm_path} not found.\n"
        f"  Step 2A needs the Step 1 results for suffix '{SUFFIX}'.\n"
        f"  Run:  SUFFIX={SUFFIX} python train_ppo.py"
    )
with open(_calm_path) as f:
    _calm = json.load(f)

CALM_REWARDS  = {int(k): float(v) for k, v in _calm["ppo_calm_per_seed"].items()}
RB_CALM_MEAN  = float(_calm["rule_based_calm"])
RND_CALM_MEAN = float(_calm["random_calm"])
print(f"Loaded calm reference from {_calm_path} (suffix '{_calm['suffix']}')")


# ── Rollout helpers ─────────────────────────────────────────────────────────────

def rollout(policy_fn, scenario, seed, n_episodes, record_trajectory=False):
    """
    Roll out policy_fn for n_episodes.
    If record_trajectory=True, also returns state history for episode 0.
    policy_fn(obs) -> action array shape (4,)
    """
    env = GovernmentGymEnv(scenario=scenario, horizon=HORIZON, seed=seed)
    rewards = []
    traj = None

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_r = 0.0
        ep_traj = {"u": [], "d": [], "Res": [], "r": [], "g": []}
        while True:
            if record_trajectory and ep == 0:
                s = env.core.s
                for k in ep_traj:
                    ep_traj[k].append(getattr(s, k))
            action = policy_fn(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_r += r
            if terminated or truncated:
                break
        rewards.append(ep_r)
        if record_trajectory and ep == 0:
            traj = ep_traj

    return np.array(rewards), traj


def rule_based_fn(obs):
    s = State(u=float(obs[0]), y=float(obs[1]), g=float(obs[2]),
              d=float(obs[3]), r=float(obs[4]), A=float(obs[5]),
              S=float(obs[6]), Res=float(obs[7]))
    d = rule_based_policy(s)
    return np.array([d["tax"], d["train"], d["transfer"], d["reg"]], dtype=np.float32)


def random_fn(obs):
    return np.random.uniform(0.0, 1.0, size=(4,)).astype(np.float32)


# ── Evaluate all seeds in stress ────────────────────────────────────────────────
print("=" * 60)
print("Step 2A - Zero-shot stress evaluation")
print(f"  Loading calm-trained models, evaluating in scenario='stress'")
print(f"  {N_EPISODES} episodes per seed, deterministic rollout")
print("=" * 60)

stress_seed_means = []
stress_seed_stds  = []
rep_traj = None   # trajectory for seed 0 (representative)

for seed in SEEDS:
    model = PPO.load(f"models/ppo_stable_seed{seed}{SUFFIX}")

    def ppo_fn(obs, _m=model):
        action, _ = _m.predict(obs, deterministic=True)
        return action

    record = (seed == 0)
    rewards, traj = rollout(ppo_fn, scenario="stress", seed=seed,
                            n_episodes=N_EPISODES, record_trajectory=record)
    if record:
        rep_traj = traj

    stress_seed_means.append(rewards.mean())
    stress_seed_stds.append(rewards.std())
    print(f"  Seed {seed}: stress mean = {rewards.mean():.3f}  std = {rewards.std():.3f}"
          f"  (calm was {CALM_REWARDS[seed]:.3f},"
          f" drop = {rewards.mean() - CALM_REWARDS[seed]:+.3f})")

stress_mean = float(np.mean(stress_seed_means))
stress_std_across_seeds = float(np.std(stress_seed_means))
calm_mean = float(np.mean(list(CALM_REWARDS.values())))
calm_std  = float(np.std(list(CALM_REWARDS.values())))

# ── Baselines in stress ─────────────────────────────────────────────────────────
print("\n── Baselines in stress ──────────────────────────────")
rb_stress_r,  _ = rollout(rule_based_fn, scenario="stress", seed=0, n_episodes=N_EPISODES)
rnd_stress_r, _ = rollout(random_fn,     scenario="stress", seed=0, n_episodes=N_EPISODES)
rb_stress_mean  = float(rb_stress_r.mean())
rnd_stress_mean = float(rnd_stress_r.mean())
# Calm baselines come from the Step 1 handoff for this suffix (see top of file).
rb_calm_mean    = RB_CALM_MEAN
rnd_calm_mean   = RND_CALM_MEAN
print(f"  Rule-based stress: {rb_stress_mean:.3f}  (calm: {rb_calm_mean:.3f})")
print(f"  Random     stress: {rnd_stress_mean:.3f}  (calm: {rnd_calm_mean:.3f})")

# ── Summary table ───────────────────────────────────────────────────────────────
drops = [stress_seed_means[i] - CALM_REWARDS[i] for i in range(len(SEEDS))]
total_drop = stress_mean - calm_mean

print("\n" + "=" * 70)
print("RESULTS SUMMARY - Step 2A")
print("=" * 70)
print(f"  {'Policy':<28} {'Calm':>8}  {'Stress':>8}  {'Drop':>8}")
print(f"  {'-'*60}")
print(f"  {'PPO (5-seed mean ± std)':<28} {calm_mean:>8.3f}  {stress_mean:>8.3f}  {total_drop:>+8.3f}")
print(f"  {'  std across seeds':<28} {calm_std:>8.3f}  {stress_std_across_seeds:>8.3f}  {'':>8}")
print(f"  {'Rule-based':<28} {rb_calm_mean:>8.3f}  {rb_stress_mean:>8.3f}  {rb_stress_mean-rb_calm_mean:>+8.3f}")
print(f"  {'Random':<28} {rnd_calm_mean:>8.3f}  {rnd_stress_mean:>8.3f}  {rnd_stress_mean-rnd_calm_mean:>+8.3f}")
print("=" * 70)

with open(f"results/stress_summary{SUFFIX}.txt", "w") as f:
    f.write("Step 2A - Zero-Shot Stress Evaluation\n")
    f.write(f"Suffix: {SUFFIX or '(none)'}\n")
    f.write(f"Calm-trained models evaluated in stress scenario (no retraining)\n\n")
    f.write(f"Per-seed stress results:\n")
    for i, seed in enumerate(SEEDS):
        f.write(f"  Seed {seed}: calm={CALM_REWARDS[seed]:.3f}  "
                f"stress={stress_seed_means[i]:.3f}  "
                f"drop={drops[i]:+.3f}\n")
    f.write(f"\nPPO 5-seed:  calm={calm_mean:.3f}±{calm_std:.3f}  "
            f"stress={stress_mean:.3f}±{stress_std_across_seeds:.3f}  "
            f"drop={total_drop:+.3f}\n")
    f.write(f"Rule-based:  calm={rb_calm_mean:.3f}  stress={rb_stress_mean:.3f}  "
            f"drop={rb_stress_mean-rb_calm_mean:+.3f}\n")
    f.write(f"Random:      calm={rnd_calm_mean:.3f}  stress={rnd_stress_mean:.3f}  "
            f"drop={rnd_stress_mean-rnd_calm_mean:+.3f}\n")
print(f"Summary saved → results/stress_summary{SUFFIX}.txt")

# ── Machine-readable handoff for Step 2B ───────────────────────────────────────
with open(f"results/stress_summary{SUFFIX}.json", "w") as f:
    json.dump({
        "suffix":            SUFFIX,
        "calm_trained_calm_per_seed":   {str(s): float(CALM_REWARDS[s]) for s in SEEDS},
        "calm_trained_stress_per_seed": {str(s): float(stress_seed_means[i])
                                         for i, s in enumerate(SEEDS)},
        "calm_trained_calm_mean":   calm_mean,
        "calm_trained_calm_std":    calm_std,
        "calm_trained_stress_mean": stress_mean,
        "calm_trained_stress_std":  stress_std_across_seeds,
        "rule_based_calm":   rb_calm_mean,
        "rule_based_stress": rb_stress_mean,
        "random_calm":       rnd_calm_mean,
        "random_stress":     rnd_stress_mean,
    }, f, indent=2)
print(f"Handoff saved  → results/stress_summary{SUFFIX}.json")


# ── Plot ────────────────────────────────────────────────────────────────────────
print(f"\n── Generating stress_eval_plot{SUFFIX}.png ──────────────────")

fig = plt.figure(figsize=(12, 10))
fig.suptitle(
    "Step 2A: Calm-Trained PPO Evaluated in Stress Scenario (Zero-Shot)\n"
    "Note: stylised model; coefficients are hand-calibrated placeholders.",
    fontsize=10,
)
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32)
ax1 = fig.add_subplot(gs[0, :])   # top: calm vs stress bars, full width
ax2 = fig.add_subplot(gs[1, 0])   # bottom-left: drop per seed
ax3 = fig.add_subplot(gs[1, 1])   # bottom-right: trajectory

# ── Panel 1: Calm vs Stress bar chart (all policies) ───────────────────────────
labels  = ["PPO\n(5-seed mean)", "Rule-based", "Random"]
calm_v  = [calm_mean,    rb_calm_mean,    rnd_calm_mean]
stress_v= [stress_mean,  rb_stress_mean,  rnd_stress_mean]
calm_e  = [calm_std,     0.0,             0.0]
stress_e= [stress_std_across_seeds, 0.0,  0.0]

x = np.arange(len(labels))
w = 0.35
b1 = ax1.bar(x - w/2, calm_v,   w, yerr=calm_e,   capsize=5,
             color="steelblue",  alpha=0.85, label="Calm (trained)")
b2 = ax1.bar(x + w/2, stress_v, w, yerr=stress_e, capsize=5,
             color="firebrick",  alpha=0.85, label="Stress (zero-shot)")
for bar, val in zip(list(b1) + list(b2), calm_v + stress_v):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax1.set_xticks(x); ax1.set_xticklabels(labels)
ax1.set_ylabel("Mean episode reward")
ax1.set_title("Calm vs Stress performance - all policies")
ax1.legend(fontsize=9); ax1.grid(True, axis="y", alpha=0.3)

# ── Panel 2: Per-seed drop ──────────────────────────────────────────────────────
seed_drops = drops
colors_drop = ["firebrick" if d < 0 else "steelblue" for d in seed_drops]
ax2.bar([f"Seed {s}" for s in SEEDS], seed_drops, color=colors_drop, alpha=0.85)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.axhline(total_drop, color="firebrick", linestyle="--", linewidth=1.2,
            label=f"Mean drop ({total_drop:+.2f})")
for i, (d, s) in enumerate(zip(seed_drops, SEEDS)):
    ax2.text(i, d - 0.15 if d < 0 else d + 0.05,
             f"{d:+.2f}", ha="center", va="top" if d < 0 else "bottom", fontsize=9)
ax2.set_ylabel("Stress − Calm reward")
ax2.set_title("PPO performance drop per seed")
ax2.legend(fontsize=8); ax2.grid(True, axis="y", alpha=0.3)

# ── Panel 3: Representative trajectory (seed 0, 1 stress episode) ──────────────
t_axis = np.arange(len(rep_traj["u"]))
ax3b = ax3.twinx()
ax3.plot(t_axis, rep_traj["u"],   color="firebrick",  linewidth=2,   label="Unemployment (u)")
ax3.plot(t_axis, rep_traj["Res"], color="steelblue",  linewidth=2,   label="Reserve adv. (Res)")
ax3b.plot(t_axis, rep_traj["d"],  color="darkorange", linewidth=1.8, linestyle="--", label="Debt/GDP (d)")
# shade shock windows
for (t0, t1) in [(20, 30), (50, 62)]:
    ax3.axvspan(t0, t1, alpha=0.12, color="gray")
ax3.set_xlabel("Quarter")
ax3.set_ylabel("u  /  Res  [0–1]")
ax3b.set_ylabel("Debt-to-GDP (d)")
ax3.set_title("Seed 0: state trajectory under stress\n(gray = shock windows)")
lines1, labs1 = ax3.get_legend_handles_labels()
lines2, labs2 = ax3b.get_legend_handles_labels()
ax3.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="upper left")
ax3.grid(True, alpha=0.3)

plt.savefig(f"results/stress_eval_plot{SUFFIX}.png", dpi=150, bbox_inches="tight")
print(f"Saved → results/stress_eval_plot{SUFFIX}.png")
print("\nDone.")
