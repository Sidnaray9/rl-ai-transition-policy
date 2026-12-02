"""
train_stress.py
--------------------------------------------------------------------
Dissertation Step 2B - Stress-regime training + cross-evaluation.

1. Train PPO from scratch in scenario='stress', 5 seeds × 300k timesteps.
   Saves models/ppo_stress_seed{N}{SUFFIX}.zip and learning-curve arrays.

2. Cross-evaluate all 4 regime×scenario combinations:
     calm-trained  in calm    (read from the Step 1 handoff JSON)
     calm-trained  in stress  (read from the Step 2A handoff JSON)
     stress-trained in calm   (freshly evaluated here)
     stress-trained in stress (freshly evaluated here)

   The first two cells were previously hardcoded as literals. They are now read
   from results/summary{SUFFIX}.json and results/stress_summary{SUFFIX}.json, so
   the 2x2 table cannot mix calibration arms: a missing handoff is a hard error,
   never a silent fallback to the other calibration's numbers.

3. Record full state trajectories for seed 0 in stress under both training
   regimes - the key doom-loop diagnostic.

4. Outputs (SUFFIX defaults to "_v2"):
     results/stress_train_learning_curves{SUFFIX}.png
     results/cross_eval_plot{SUFFIX}.png
     results/step2b_summary{SUFFIX}.txt / .json

ai_transition_env.py and gym_env.py are NOT modified.
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from gym_env import GovernmentGymEnv
from ai_transition_env import rule_based_policy, State

# ── Run suffix ─────────────────────────────────────────────────────────────────
# See the note in train_ppo.py. "_v2" = Calibration B (default); "" = the frozen
# Calibration-A arm.
SUFFIX = os.environ.get("SUFFIX", "_v2")

# ── Config ─────────────────────────────────────────────────────────────────────
SEEDS        = [0, 1, 2, 3, 4]
TOTAL_STEPS  = 300_000
EVAL_FREQ    = 10_000
N_EVAL_EPS   = 5
N_FINAL_EPS  = 20
HORIZON      = 80

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

# ── Calm-trained reference numbers (Steps 1 & 2A) ──────────────────────────────
# Previously hardcoded here as Calibration-A literals, which silently mixed
# calibration arms when the model was recalibrated. They are now read from the
# Step 1 / Step 2A handoffs for THIS suffix, so the 2x2 cross-evaluation table
# can only ever combine cells from one calibration.
_calm_path   = f"results/summary{SUFFIX}.json"
_stress_path = f"results/stress_summary{SUFFIX}.json"
for _p, _script in ((_calm_path, "train_ppo.py"), (_stress_path, "eval_stress.py")):
    if not os.path.exists(_p):
        sys.exit(
            f"ERROR: {_p} not found.\n"
            f"  Step 2B needs it for suffix '{SUFFIX}'.\n"
            f"  Run:  SUFFIX={SUFFIX} python {_script}"
        )
with open(_calm_path) as f:
    _calm_json = json.load(f)
with open(_stress_path) as f:
    _stress_json = json.load(f)

CALM_TRAINED_CALM   = {int(k): float(v)
                       for k, v in _stress_json["calm_trained_calm_per_seed"].items()}
CALM_TRAINED_STRESS = {int(k): float(v)
                       for k, v in _stress_json["calm_trained_stress_per_seed"].items()}
print(f"Loaded calm-trained reference from {_calm_path} and {_stress_path} "
      f"(suffix '{SUFFIX}')")


# ── Rollout helpers ─────────────────────────────────────────────────────────────

def rollout(policy_fn, scenario, seed, n_episodes, record_trajectory=False):
    """
    Roll out policy_fn for n_episodes.
    Returns (rewards_array, trajectory_dict_or_None).
    Trajectory is recorded for episode 0 only when record_trajectory=True.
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


# ── Phase 1: Train stress-regime PPO ───────────────────────────────────────────
print("=" * 60)
print("Step 2B - Phase 1: Stress-regime training")
print(f"  scenario='stress'  seeds={SEEDS}  steps={TOTAL_STEPS:,}")
print("=" * 60)

all_timesteps     = None
all_mean_rewards  = []   # (n_seeds, n_checkpoints)
stress_train_seed_finals = []   # final eval mean per seed (stress env)

for seed in SEEDS:
    print(f"\n── Seed {seed} ──────────────────────────────")

    train_env = GovernmentGymEnv(scenario="stress", horizon=HORIZON, seed=seed)
    eval_env  = GovernmentGymEnv(scenario="stress", horizon=HORIZON, seed=seed)

    log_dir = f"results/stress_eval_seed{seed}{SUFFIX}"
    os.makedirs(log_dir, exist_ok=True)

    callback = EvalCallback(
        eval_env,
        n_eval_episodes=N_EVAL_EPS,
        eval_freq=EVAL_FREQ,
        log_path=log_dir,
        best_model_save_path=f"models/best_stress_seed{seed}{SUFFIX}",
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
    model.save(f"models/ppo_stress_seed{seed}{SUFFIX}")
    print(f"  Saved → models/ppo_stress_seed{seed}{SUFFIX}.zip")

    data         = np.load(f"{log_dir}/evaluations.npz")
    timesteps    = data["timesteps"]
    ep_results   = data["results"]
    mean_rewards = ep_results.mean(axis=1)

    if all_timesteps is None:
        all_timesteps = timesteps
    all_mean_rewards.append(mean_rewards)
    np.save(f"results/stress_learning_curve_seed{seed}{SUFFIX}.npy", mean_rewards)
    print(f"  Final checkpoint mean reward: {mean_rewards[-1]:.3f}")

    def ppo_fn(obs, _m=model):
        action, _ = _m.predict(obs, deterministic=True)
        return action

    final_rewards, _ = rollout(ppo_fn, scenario="stress", seed=seed,
                               n_episodes=N_FINAL_EPS)
    stress_train_seed_finals.append(float(final_rewards.mean()))
    print(f"  Final eval (20 eps, det., stress): {final_rewards.mean():.3f}")

all_mean_rewards = np.array(all_mean_rewards)   # (5, n_checkpoints)

# Print Phase 1 summary
stress_train_mean = float(np.mean(stress_train_seed_finals))
stress_train_std  = float(np.std(stress_train_seed_finals))
print(f"\nStress-trained in stress: {stress_train_mean:.3f} ± {stress_train_std:.3f}")


# ── Phase 2: Cross-evaluation ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Step 2B - Phase 2: Cross-evaluation")
print("  Evaluating stress-trained models in calm and stress.")
print("  (Calm-trained results hardcoded from Steps 1 & 2A.)")
print("=" * 60)

stress_trained_calm   = []   # stress-trained evaluated in calm, per seed
stress_trained_stress = []   # stress-trained evaluated in stress, per seed

# Trajectories for seed 0 - doom-loop diagnostic
traj_calm_in_stress   = None   # calm-trained policy in stress (from 2A, re-record)
traj_stress_in_stress = None   # stress-trained policy in stress (new)

# Reload calm-trained seed 0 for trajectory re-recording
print("\n── Re-recording calm-trained seed 0 trajectory in stress ──")
calm_model_s0 = PPO.load(f"models/ppo_stable_seed0{SUFFIX}")
def calm_fn_s0(obs, _m=calm_model_s0):
    action, _ = _m.predict(obs, deterministic=True)
    return action
_, traj_calm_in_stress = rollout(calm_fn_s0, scenario="stress", seed=0,
                                  n_episodes=1, record_trajectory=True)

print("\n── Evaluating stress-trained models ──────────────────────")
for seed in SEEDS:
    stress_model = PPO.load(f"models/ppo_stress_seed{seed}{SUFFIX}")

    def stress_fn(obs, _m=stress_model):
        action, _ = _m.predict(obs, deterministic=True)
        return action

    # Stress-trained in calm ("stable" is the calm scenario label in GovernmentGymEnv)
    r_calm, _ = rollout(stress_fn, scenario="stable",
                        seed=seed, n_episodes=N_FINAL_EPS)
    # NOTE: "stable" is the calm scenario label in GovernmentGymEnv
    stress_trained_calm.append(float(r_calm.mean()))

    # Stress-trained in stress
    record = (seed == 0)
    r_stress, traj = rollout(stress_fn, scenario="stress", seed=seed,
                             n_episodes=N_FINAL_EPS, record_trajectory=record)
    stress_trained_stress.append(float(r_stress.mean()))
    if record:
        traj_stress_in_stress = traj

    print(f"  Seed {seed}: calm={r_calm.mean():.3f}  stress={r_stress.mean():.3f}")

stress_calm_mean  = float(np.mean(stress_trained_calm))
stress_calm_std   = float(np.std(stress_trained_calm))
stress_stress_mean = float(np.mean(stress_trained_stress))
stress_stress_std  = float(np.std(stress_trained_stress))

# Compile all four cells of the 2×2 table
calm_calm_mean   = float(np.mean(list(CALM_TRAINED_CALM.values())))
calm_calm_std    = float(np.std(list(CALM_TRAINED_CALM.values())))
calm_stress_mean = float(np.mean(list(CALM_TRAINED_STRESS.values())))
calm_stress_std  = float(np.std(list(CALM_TRAINED_STRESS.values())))

# Baselines - read from the Step 1 / Step 2A handoffs for this suffix, not
# hardcoded (they were Calibration-A literals before the Step 4 recalibration).
RB_CALM_MEAN    = float(_stress_json["rule_based_calm"])
RND_CALM_MEAN   = float(_stress_json["random_calm"])
RB_STRESS_MEAN  = float(_stress_json["rule_based_stress"])
RND_STRESS_MEAN = float(_stress_json["random_stress"])

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("RESULTS SUMMARY - Step 2B Cross-Evaluation")
print("=" * 70)
print(f"  {'Policy':<28} {'Calm eval':>12}  {'Stress eval':>12}")
print(f"  {'-'*56}")
print(f"  {'Calm-trained PPO':<28} {calm_calm_mean:>8.3f}±{calm_calm_std:.3f}"
      f"  {calm_stress_mean:>8.3f}±{calm_stress_std:.3f}")
print(f"  {'Stress-trained PPO':<28} {stress_calm_mean:>8.3f}±{stress_calm_std:.3f}"
      f"  {stress_stress_mean:>8.3f}±{stress_stress_std:.3f}")
print(f"  {'Rule-based':<28} {RB_CALM_MEAN:>12.3f}  {RB_STRESS_MEAN:>12.3f}")
print(f"  {'Random':<28} {RND_CALM_MEAN:>12.3f}  {RND_STRESS_MEAN:>12.3f}")
print("=" * 70)

gen_gap = stress_calm_mean - calm_calm_mean
stress_gain = stress_stress_mean - calm_stress_mean
print(f"\n  Generalisation gap (stress→calm vs calm→calm): {gen_gap:+.3f}")
print(f"  Stress improvement (stress-trained vs calm-trained in stress): {stress_gain:+.3f}")

with open(f"results/step2b_summary{SUFFIX}.txt", "w") as f:
    f.write("Step 2B - Stress Training + Cross-Evaluation\n")
    f.write(f"Suffix: {SUFFIX or '(none)'}\n")
    f.write(f"Training: scenario='stress', {TOTAL_STEPS} steps, {len(SEEDS)} seeds\n\n")
    f.write("Per-seed stress-training results:\n")
    for i, seed in enumerate(SEEDS):
        f.write(f"  Seed {seed}: calm={stress_trained_calm[i]:.3f}  "
                f"stress={stress_trained_stress[i]:.3f}\n")
    f.write(f"\n2×2 Cross-Evaluation Table (mean ± std across 5 seeds):\n")
    f.write(f"  {'Policy':<28} {'Calm eval':>14}  {'Stress eval':>14}\n")
    f.write(f"  {'Calm-trained PPO':<28} {calm_calm_mean:>8.3f}±{calm_calm_std:.3f}"
            f"  {calm_stress_mean:>8.3f}±{calm_stress_std:.3f}\n")
    f.write(f"  {'Stress-trained PPO':<28} {stress_calm_mean:>8.3f}±{stress_calm_std:.3f}"
            f"  {stress_stress_mean:>8.3f}±{stress_stress_std:.3f}\n")
    f.write(f"  {'Rule-based':<28} {RB_CALM_MEAN:>14.3f}  {RB_STRESS_MEAN:>14.3f}\n")
    f.write(f"  {'Random':<28} {RND_CALM_MEAN:>14.3f}  {RND_STRESS_MEAN:>14.3f}\n")
    f.write(f"\nGeneralisation gap (stress-trained in calm vs calm-trained in calm): {gen_gap:+.3f}\n")
    f.write(f"Stress improvement (stress-trained vs calm-trained in stress): {stress_gain:+.3f}\n")
print(f"Summary saved → results/step2b_summary{SUFFIX}.txt")

# ── Machine-readable handoff ───────────────────────────────────────────────────
with open(f"results/step2b_summary{SUFFIX}.json", "w") as f:
    json.dump({
        "suffix":      SUFFIX,
        "total_steps": TOTAL_STEPS,
        "seeds":       SEEDS,
        "stress_trained_calm_per_seed":   {str(s): stress_trained_calm[i]
                                           for i, s in enumerate(SEEDS)},
        "stress_trained_stress_per_seed": {str(s): stress_trained_stress[i]
                                           for i, s in enumerate(SEEDS)},
        "cross_eval": {
            "calm_trained_calm":     [calm_calm_mean,     calm_calm_std],
            "calm_trained_stress":   [calm_stress_mean,   calm_stress_std],
            "stress_trained_calm":   [stress_calm_mean,   stress_calm_std],
            "stress_trained_stress": [stress_stress_mean, stress_stress_std],
        },
        "rule_based_calm":   RB_CALM_MEAN,
        "rule_based_stress": RB_STRESS_MEAN,
        "random_calm":       RND_CALM_MEAN,
        "random_stress":     RND_STRESS_MEAN,
        "generalisation_gap": gen_gap,
        "stress_improvement": stress_gain,
    }, f, indent=2)
print(f"Handoff saved  → results/step2b_summary{SUFFIX}.json")


# ── Plot 1: Stress-training learning curves ────────────────────────────────────
print(f"\n── Generating stress_train_learning_curves{SUFFIX}.png ──────────")

curve_mean = all_mean_rewards.mean(axis=0)
curve_q25  = np.percentile(all_mean_rewards, 25, axis=0)
curve_q75  = np.percentile(all_mean_rewards, 75, axis=0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8))
fig.suptitle(
    f"PPO Stress Training - scenario='stress', {TOTAL_STEPS//1000}k steps × {len(SEEDS)} seeds\n"
    "Note: stylised model; coefficients are hand-calibrated placeholders.",
    fontsize=10,
)

ax1.plot(all_timesteps, curve_mean, color="firebrick", linewidth=2,
         label="PPO mean (5 seeds)")
ax1.fill_between(all_timesteps, curve_q25, curve_q75,
                 alpha=0.25, color="firebrick", label="IQR (25–75%)")
# Calm-trained stress baseline for comparison
ax1.axhline(calm_stress_mean, color="steelblue", linestyle="--", linewidth=1.5,
            label=f"Calm-trained in stress ({calm_stress_mean:.2f})")
ax1.axhline(RB_STRESS_MEAN, color="darkorange", linestyle="--", linewidth=1.2,
            label=f"Rule-based in stress ({RB_STRESS_MEAN:.2f})")
ax1.set_xlabel("Timestep")
ax1.set_ylabel("Mean episode reward (stress env)")
ax1.set_title("Stress-training learning curves (eval every 10k steps, 5 eps per checkpoint)")
ax1.legend(loc="lower right", fontsize=9)
ax1.grid(True, alpha=0.3)

# Bar chart: per-seed stress-trained final results
colors_seeds = ["#c0392b", "#e74c3c", "#e67e22", "#8e44ad", "#16a085"]
ax2.bar([f"Seed {s}" for s in SEEDS], stress_trained_stress,
        color=colors_seeds, alpha=0.85)
ax2.axhline(stress_stress_mean, color="firebrick", linestyle="--", linewidth=1.5,
            label=f"Mean ({stress_stress_mean:.3f})")
ax2.axhline(calm_stress_mean, color="steelblue", linestyle=":", linewidth=1.5,
            label=f"Calm-trained in stress ({calm_stress_mean:.3f})")
for i, val in enumerate(stress_trained_stress):
    ax2.text(i, val - 0.08, f"{val:.3f}", ha="center", va="top", fontsize=9)
ax2.set_ylabel("Final mean episode reward (stress env)")
ax2.set_title("Per-seed stress-trained final performance")
ax2.legend(fontsize=9)
ax2.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"results/stress_train_learning_curves{SUFFIX}.png", dpi=150, bbox_inches="tight")
print(f"Saved → results/stress_train_learning_curves{SUFFIX}.png")


# ── Plot 2: Cross-evaluation + trajectory comparison ──────────────────────────
print(f"\n── Generating cross_eval_plot{SUFFIX}.png ────────────────────────")

fig2 = plt.figure(figsize=(14, 10))
fig2.suptitle(
    "Step 2B: Cross-Evaluation - Calm-Trained vs Stress-Trained PPO\n"
    "Note: stylised model; coefficients are hand-calibrated placeholders.",
    fontsize=10,
)
gs = fig2.add_gridspec(2, 2, hspace=0.40, wspace=0.32)
ax_bar  = fig2.add_subplot(gs[0, :])    # top: 2×2 grouped bar chart
ax_seed = fig2.add_subplot(gs[1, 0])    # bottom-left: per-seed in stress
ax_traj = fig2.add_subplot(gs[1, 1])    # bottom-right: doom-loop trajectories

# ── Panel 1: 2×2 grouped bar chart ────────────────────────────────────────────
group_labels = ["Eval: Calm", "Eval: Stress"]
calm_vals    = [calm_calm_mean,   calm_stress_mean]
stress_vals  = [stress_calm_mean, stress_stress_mean]
calm_errs    = [calm_calm_std,    calm_stress_std]
stress_errs  = [stress_calm_std,  stress_stress_std]

x = np.arange(len(group_labels))
w = 0.28
b_calm   = ax_bar.bar(x - w/2, calm_vals,   w, yerr=calm_errs,   capsize=5,
                      color="steelblue", alpha=0.85, label="Calm-trained PPO")
b_stress = ax_bar.bar(x + w/2, stress_vals, w, yerr=stress_errs, capsize=5,
                      color="firebrick", alpha=0.85, label="Stress-trained PPO")
# Baseline reference lines (per eval scenario, shown as horizontal markers)
ax_bar.plot([-0.5, 0.5], [RB_CALM_MEAN,   RB_CALM_MEAN],   color="darkorange",
            linestyle="--", linewidth=1.2)
ax_bar.plot([ 0.5, 1.5], [RB_STRESS_MEAN, RB_STRESS_MEAN], color="darkorange",
            linestyle="--", linewidth=1.2, label="Rule-based")
ax_bar.plot([-0.5, 0.5], [RND_CALM_MEAN,  RND_CALM_MEAN],  color="gray",
            linestyle=":",  linewidth=1.2)
ax_bar.plot([ 0.5, 1.5], [RND_STRESS_MEAN,RND_STRESS_MEAN],color="gray",
            linestyle=":",  linewidth=1.2, label="Random")
for bar, val in zip(list(b_calm) + list(b_stress), calm_vals + stress_vals):
    ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax_bar.set_xticks(x); ax_bar.set_xticklabels(group_labels, fontsize=11)
ax_bar.set_ylabel("Mean episode reward (20 episodes, deterministic)")
ax_bar.set_title("2×2 Cross-Evaluation: Training Regime × Evaluation Scenario")
ax_bar.legend(fontsize=9, loc="lower right")
ax_bar.grid(True, axis="y", alpha=0.3)

# ── Panel 2: Per-seed comparison in stress ─────────────────────────────────────
calm_stress_per_seed   = list(CALM_TRAINED_STRESS.values())
stress_stress_per_seed = stress_trained_stress

x_seeds = np.arange(len(SEEDS))
w2 = 0.35
ax_seed.bar(x_seeds - w2/2, calm_stress_per_seed,   w2,
            color="steelblue", alpha=0.85, label="Calm-trained")
ax_seed.bar(x_seeds + w2/2, stress_stress_per_seed, w2,
            color="firebrick", alpha=0.85, label="Stress-trained")
ax_seed.set_xticks(x_seeds)
ax_seed.set_xticklabels([f"Seed {s}" for s in SEEDS], fontsize=9)
ax_seed.set_ylabel("Mean episode reward (stress eval)")
ax_seed.set_title("Per-seed: calm-trained vs stress-trained in stress")
ax_seed.legend(fontsize=9)
ax_seed.grid(True, axis="y", alpha=0.3)

# ── Panel 3: Trajectory comparison - doom loop diagnostic ─────────────────────
t_ax = np.arange(len(traj_calm_in_stress["u"]))
t_ax2 = np.arange(len(traj_stress_in_stress["u"]))

ax_traj.plot(t_ax,  traj_calm_in_stress["Res"],   color="steelblue",  linewidth=2,
             label="Res - calm-trained", linestyle="-")
ax_traj.plot(t_ax2, traj_stress_in_stress["Res"],  color="firebrick",  linewidth=2,
             label="Res - stress-trained", linestyle="-")
ax_traj.plot(t_ax,  traj_calm_in_stress["u"],     color="steelblue",  linewidth=1.5,
             linestyle="--", label="u - calm-trained", alpha=0.75)
ax_traj.plot(t_ax2, traj_stress_in_stress["u"],    color="firebrick",  linewidth=1.5,
             linestyle="--", label="u - stress-trained", alpha=0.75)
for (t0, t1) in [(20, 30), (50, 62)]:
    ax_traj.axvspan(t0, t1, alpha=0.10, color="gray")
ax_traj.set_xlabel("Quarter")
ax_traj.set_ylabel("Res / u  [0–1]")
ax_traj.set_title("Seed 0 in stress: reserve (solid) & unemployment (dashed)\n(gray = shock windows)")
ax_traj.legend(fontsize=7.5, loc="upper right")
ax_traj.grid(True, alpha=0.3)

plt.savefig(f"results/cross_eval_plot{SUFFIX}.png", dpi=150, bbox_inches="tight")
print(f"Saved → results/cross_eval_plot{SUFFIX}.png")

print("\nAll done. Step 2B outputs:")
print(f"  models/ppo_stress_seed{{0..4}}{SUFFIX}.zip")
print(f"  results/stress_learning_curve_seed{{0..4}}{SUFFIX}.npy")
print(f"  results/stress_train_learning_curves{SUFFIX}.png")
print(f"  results/cross_eval_plot{SUFFIX}.png")
print(f"  results/step2b_summary{SUFFIX}.txt")
print(f"  results/step2b_summary{SUFFIX}.json")
