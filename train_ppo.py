"""
train_ppo.py
--------------------------------------------------------------------
Dissertation Step 1 - Proper calm-regime training.

Trains PPO on the STABLE scenario (no external shocks) for 300,000
timesteps across 5 seeds. Evaluates against a random baseline and
the rule_based_policy baseline. Saves models, learning curves, and a
comparison plot.

ai_transition_env.py and gym_env.py are NOT modified.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from gym_env import GovernmentGymEnv
from ai_transition_env import rule_based_policy, State

# ── Run suffix ─────────────────────────────────────────────────────────────────
# Every model / results path is suffixed so calibration arms never collide.
#   ""     -> Calibration-A artefacts (Steps 1-3, produced before the Step 4
#             recalibration). These are FROZEN; do not regenerate them with the
#             current code, which now defaults to Calibration B.
#   "_v2"  -> Calibration-B artefacts. This is the default, precisely so that an
#             accidental bare `python train_ppo.py` cannot overwrite the
#             Calibration-A record.
# Override with e.g. SUFFIX=_v3 python train_ppo.py
SUFFIX = os.environ.get("SUFFIX", "_v2")

# ── Config ─────────────────────────────────────────────────────────────────────
SEEDS       = [0, 1, 2, 3, 4]
TOTAL_STEPS = 300_000
EVAL_FREQ   = 10_000   # evaluate every N timesteps during training
N_EVAL_EPS  = 5        # episodes per evaluation checkpoint
N_FINAL_EPS = 20       # episodes for final baseline comparison
SCENARIO    = "stable"
HORIZON     = 80

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)


# ── Rollout helpers ─────────────────────────────────────────────────────────────

def rollout(policy_fn, seed, n_episodes):
    """
    Roll out policy_fn for n_episodes on a fresh env.
    policy_fn(obs: np.ndarray) -> action: np.ndarray, shape (4,)
    Returns 1-D array of episode total rewards.
    """
    env = GovernmentGymEnv(scenario=SCENARIO, horizon=HORIZON, seed=seed)
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        ep_r = 0.0
        while True:
            action = policy_fn(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_r += r
            if terminated or truncated:
                break
        rewards.append(ep_r)
    return np.array(rewards)


def rule_based_fn(obs):
    """Reconstruct State from obs vector and apply rule_based_policy."""
    s = State(u=float(obs[0]), y=float(obs[1]), g=float(obs[2]),
              d=float(obs[3]), r=float(obs[4]), A=float(obs[5]),
              S=float(obs[6]), Res=float(obs[7]))
    d = rule_based_policy(s)
    return np.array([d["tax"], d["train"], d["transfer"], d["reg"]], dtype=np.float32)


def random_fn(obs):
    return np.random.uniform(0.0, 1.0, size=(4,)).astype(np.float32)


# ── Training loop ───────────────────────────────────────────────────────────────
print("=" * 60)
print(f"Training PPO - scenario='{SCENARIO}'   suffix='{SUFFIX}'")
print(f"  Seeds: {SEEDS}   Timesteps per seed: {TOTAL_STEPS:,}")
print("=" * 60)

all_timesteps    = None
all_mean_rewards = []   # (n_seeds, n_eval_checkpoints)
ppo_seed_means   = []   # final episode mean per seed

for seed in SEEDS:
    print(f"\n── Seed {seed} ──────────────────────────────")

    train_env = GovernmentGymEnv(scenario=SCENARIO, horizon=HORIZON, seed=seed)
    eval_env  = GovernmentGymEnv(scenario=SCENARIO, horizon=HORIZON, seed=seed)

    log_dir = f"results/eval_seed{seed}{SUFFIX}"
    os.makedirs(log_dir, exist_ok=True)

    callback = EvalCallback(
        eval_env,
        n_eval_episodes=N_EVAL_EPS,
        eval_freq=EVAL_FREQ,
        log_path=log_dir,
        best_model_save_path=f"models/best_seed{seed}{SUFFIX}",
        deterministic=True,
        verbose=0,
    )

    model = PPO(
        "MlpPolicy", train_env,
        n_steps=2048, batch_size=64, n_epochs=10,
        learning_rate=3e-4, gamma=0.99,
        verbose=0, seed=seed,
    )

    model.learn(total_timesteps=TOTAL_STEPS, callback=callback)
    model.save(f"models/ppo_stable_seed{seed}{SUFFIX}")
    print(f"  Saved → models/ppo_stable_seed{seed}{SUFFIX}.zip")

    # Load evaluation log written by EvalCallback
    data         = np.load(f"{log_dir}/evaluations.npz")
    timesteps    = data["timesteps"]           # (n_evals,)
    ep_results   = data["results"]             # (n_evals, N_EVAL_EPS)
    mean_rewards = ep_results.mean(axis=1)     # (n_evals,)

    if all_timesteps is None:
        all_timesteps = timesteps
    all_mean_rewards.append(mean_rewards)

    np.save(f"results/learning_curve_seed{seed}{SUFFIX}.npy", mean_rewards)
    print(f"  Saved → results/learning_curve_seed{seed}{SUFFIX}.npy")
    print(f"  Final checkpoint mean reward: {mean_rewards[-1]:.3f}")

    # Final deterministic evaluation for this seed
    def ppo_fn(obs, _m=model):
        action, _ = _m.predict(obs, deterministic=True)
        return action

    final_rewards = rollout(ppo_fn, seed=seed, n_episodes=N_FINAL_EPS)
    ppo_seed_means.append(float(final_rewards.mean()))
    print(f"  Final eval (20 eps, deterministic): {final_rewards.mean():.3f}")

all_mean_rewards = np.array(all_mean_rewards)  # (5, n_evals)


# ── Baseline evaluation ───────────────────────────────────────────────────────
print("\n── Baselines ─────────────────────────────────────────")

random_rewards = rollout(random_fn,     seed=0, n_episodes=N_FINAL_EPS)
rb_rewards     = rollout(rule_based_fn, seed=0, n_episodes=N_FINAL_EPS)
random_mean    = float(random_rewards.mean())
rb_mean        = float(rb_rewards.mean())
print(f"  Random policy:     mean = {random_mean:.3f}")
print(f"  Rule-based policy: mean = {rb_mean:.3f}")


# ── Summary ────────────────────────────────────────────────────────────────────
ppo_mean = float(np.mean(ppo_seed_means))
ppo_std  = float(np.std(ppo_seed_means))

print("\n" + "=" * 60)
print("RESULTS SUMMARY")
print("=" * 60)
print(f"  {'Policy':<24} {'Mean ep reward':>14}  {'Std':>8}")
print(f"  {'-'*48}")
print(f"  {'PPO (5-seed mean)':<24} {ppo_mean:>14.3f}  {ppo_std:>8.3f}")
print(f"  {'Rule-based':<24} {rb_mean:>14.3f}  {'-':>8}")
print(f"  {'Random':<24} {random_mean:>14.3f}  {'-':>8}")
print("=" * 60)

with open(f"results/summary{SUFFIX}.txt", "w") as f:
    f.write(f"Scenario: {SCENARIO}  Steps: {TOTAL_STEPS}  Seeds: {SEEDS}  Suffix: {SUFFIX or '(none)'}\n\n")
    f.write(f"PPO per-seed finals: {[round(r, 3) for r in ppo_seed_means]}\n")
    f.write(f"PPO mean ± std: {ppo_mean:.3f} ± {ppo_std:.3f}\n")
    f.write(f"Rule-based:     {rb_mean:.3f}\n")
    f.write(f"Random:         {random_mean:.3f}\n")
print(f"Summary saved → results/summary{SUFFIX}.txt")

# ── Machine-readable handoff ───────────────────────────────────────────────────
# Steps 2A and 2B read these numbers instead of hardcoding them. This is what
# guarantees no Calibration-A value can leak into a later stage: if this file is
# missing, the downstream script fails loudly rather than falling back.
with open(f"results/summary{SUFFIX}.json", "w") as f:
    json.dump({
        "suffix":        SUFFIX,
        "scenario":      SCENARIO,
        "total_steps":   TOTAL_STEPS,
        "seeds":         SEEDS,
        "ppo_calm_per_seed": {str(s): float(v) for s, v in zip(SEEDS, ppo_seed_means)},
        "ppo_calm_mean": ppo_mean,
        "ppo_calm_std":  ppo_std,
        "rule_based_calm": rb_mean,
        "random_calm":     random_mean,
    }, f, indent=2)
print(f"Handoff saved  → results/summary{SUFFIX}.json")


# ── Comparison plot ────────────────────────────────────────────────────────────
print(f"\n── Generating comparison_plot{SUFFIX}.png ────────────────────")

curve_mean = all_mean_rewards.mean(axis=0)
curve_q25  = np.percentile(all_mean_rewards, 25, axis=0)
curve_q75  = np.percentile(all_mean_rewards, 75, axis=0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))
fig.suptitle(
    f"PPO - '{SCENARIO}' scenario, {TOTAL_STEPS//1000}k steps × {len(SEEDS)} seeds\n"
    "Note: stylised model; coefficients are hand-calibrated placeholders.",
    fontsize=10,
)

# Panel 1: Learning curves
ax1.plot(all_timesteps, curve_mean, color="steelblue", linewidth=2,
         label="PPO mean (5 seeds)")
ax1.fill_between(all_timesteps, curve_q25, curve_q75,
                 alpha=0.25, color="steelblue", label="IQR (25–75%)")
ax1.axhline(rb_mean,     color="darkorange", linestyle="--", linewidth=1.5,
            label=f"Rule-based ({rb_mean:.2f})")
ax1.axhline(random_mean, color="gray",       linestyle=":",  linewidth=1.5,
            label=f"Random ({random_mean:.2f})")
ax1.set_xlabel("Timestep")
ax1.set_ylabel("Mean episode reward")
ax1.set_title("Learning curves (eval every 10k steps, 5 episodes per checkpoint)")
ax1.legend(loc="lower right", fontsize=9)
ax1.grid(True, alpha=0.3)

# Panel 2: Bar chart - final performance
labels = ["PPO\n(5-seed mean)", "Rule-based", "Random"]
means  = [ppo_mean,  rb_mean,     random_mean]
stds   = [ppo_std,   0.0,         0.0]
colors = ["steelblue", "darkorange", "gray"]

bars = ax2.bar(labels, means, yerr=stds, color=colors,
               capsize=6, width=0.5, alpha=0.85,
               error_kw={"elinewidth": 2})
for bar, val in zip(bars, means):
    # place label just above the top of the bar (or its error cap)
    y_top = val + (stds[list(means).index(val)] if val == ppo_mean else 0)
    ax2.text(bar.get_x() + bar.get_width() / 2, y_top + abs(y_top) * 0.015 + 0.03,
             f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_ylabel("Mean episode reward (20 episodes)")
ax2.set_title("Final policy comparison")
ax2.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"results/comparison_plot{SUFFIX}.png", dpi=150, bbox_inches="tight")
print(f"Saved → results/comparison_plot{SUFFIX}.png")

print("\nAll done. Outputs:")
print(f"  models/ppo_stable_seed{{0..4}}{SUFFIX}.zip")
print(f"  results/learning_curve_seed{{0..4}}{SUFFIX}.npy")
print(f"  results/comparison_plot{SUFFIX}.png")
print(f"  results/summary{SUFFIX}.txt")
print(f"  results/summary{SUFFIX}.json")
