"""
train_sweep.py
--------------------------------------------------------------------
Dissertation Step 3 - Reserve-penalty reward sensitivity sweep.

Sweeps w_reserve ∈ {0.0, 0.1, 0.3, 0.6} in the stress scenario, every weight at
the SAME fidelity: 5 seeds × 300k steps, mean ± std.

  w=0.0  - baseline (no direct reserve penalty)
  w=0.1  - mild
  w=0.3  - moderate
  w=0.6  - strong

Two things changed for the Calibration-B (v2) re-run:

  1. w=0.0 is TRAINED FRESH here. It previously reloaded the Step 2B models
     ppo_stress_seed{0,1,2}, which after the Step 4 recalibration were
     Calibration-A artefacts - that would have put an A-calibration row in a
     B-calibration table. Training it here also makes the sweep self-contained.

     NOTE (corrected 2026-08-23): this was previously described here as "an
     independent replication of the Step 2B stress number". It is not. The two
     runs share a configuration AND their seeds (stress, w_reserve=0, 5 seeds
     x 300k), and PPO is deterministic given the seed, so they converge to
     numerically IDENTICAL networks - verified on the policy state_dict, max
     |diff| = 0. The agreement is a determinism check on the pipeline, not
     evidence of replication or seed robustness. See WORK_LOG 5.1(c) and 7.4.

  2. Every weight now runs at 5 seeds × 300k, so the separate "confirmation"
     phase is gone: it would have been an exact duplicate of the w=0.0 sweep
     row.

Three further changes in Step 6:

  3. GROWTH COLUMNS (mean g, final y). The sweep's u and Res move together - a
     complementarity, not a trade-off - so the earlier table showed only the
     benefit side. The price of the reserve defence is paid in output, via the
     regulation drag, and is invisible without these columns. See WORK_LOG §6.

  4. HEADLINE-WEIGHT SELECTION WITHDRAWN. Every row satisfies the criterion,
     including the unpenalised w=0.00 baseline, so it selects nothing. See the
     Phase 2 comment.

  5. REWARD-HACKING DETECTOR RECALIBRATED for w_policy_cost = 0.02 (it now
     lives in sweep_common.py). The old thresholds produced four false
     positives under Calibration B.

Outputs (SUFFIX defaults to "_v2")
----------------------------------
results/sweep_summary{SUFFIX}.txt / .json
results/sweep_hacking_check{SUFFIX}.txt
results/final/*.png|.pdf                    - figures, via make_final_figures.py

models/ppo_sweep_w{x.xx}_seed{n}{SUFFIX}.zip

EVAL_ONLY=1 re-evaluates the saved models instead of training (see below).

gym_env.py was modified (w_reserve added; default 0.0).
ai_transition_env.py is NOT modified.
"""

import json
import os
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from gym_env import DEFAULT_REWARD_WEIGHTS, GovernmentGymEnv
from sweep_common import (HORIZON, THETA, agg_seeds, hacking_report,
                          make_weights, policy_fn_from_model, rollout, tip_str)

# ── Run suffix ─────────────────────────────────────────────────────────────────
# See the note in train_ppo.py. "_v2" = Calibration B (default); "" = the frozen
# Calibration-A arm.
SUFFIX = os.environ.get("SUFFIX", "_v2")

# ── Config ──────────────────────────────────────────────────────────────────────
ALL_WEIGHTS    = [0.0, 0.1, 0.3, 0.6]
SWEEP_SEEDS    = [0, 1, 2, 3, 4]
SWEEP_STEPS    = 300_000
EVAL_FREQ      = 10_000
N_EVAL_EPS     = 5
N_FINAL_EPS    = 20

# EVAL_ONLY=1 skips training and evaluates the saved models instead.
#
# Added in Step 6 so the summary could gain the growth columns (mean g, final y)
# without retraining 20 policies for 91 minutes to reproduce numbers that
# already exist. This is safe *here specifically* because the environment is
# fully deterministic - AITransitionEnv builds an RNG but never draws from it in
# step(), and evaluation is deterministic=True - so re-evaluating a saved model
# reproduces its original row exactly. The regenerated table is diffed against
# the archived one as a check (results/archive_v2_prefinal/).
EVAL_ONLY = os.environ.get("EVAL_ONLY", "").lower() in ("1", "true", "yes")

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

COLORS = {0.0: "steelblue", 0.1: "goldenrod", 0.3: "darkorange", 0.6: "firebrick"}
SHOCK_WINDOWS = [(20, 30), (50, 62)]


# ── Helpers ──────────────────────────────────────────────────────────────────────
# make_weights / policy_fn_from_model / rollout / agg_seeds / tip_str now live in
# sweep_common.py, so the regulation ablation (train_ablation_reg.py) evaluates
# its capped policies through exactly the same accounting. Duplicating them was
# how three Calibration-A leaks happened (WORK_LOG §5.2); one copy, imported.
#
# rollout() additionally returns mean_g / final_y / mean_y as of Step 6.


# Container: sweep_results[w] = dict of per-seed lists + traj/actions for seed 0
sweep_results = {}


# ── Phase 1: Train every weight, including w=0.0 ────────────────────────────────
# w=0.0 is trained here rather than reloaded. See the module docstring: reloading
# ppo_stress_seed{n} would have imported Calibration-A models into a
# Calibration-B table, and the old 3-seed × 150k sweep fidelity would not have
# matched the 5-seed × 300k standard used everywhere else.
print("=" * 60)
print(f"Phase 1: Sweep training - w_reserve ∈ {ALL_WEIGHTS}   suffix='{SUFFIX}'")
print(f"  scenario='stress'  seeds={SWEEP_SEEDS}  steps={SWEEP_STEPS:,}")
print(f"  reward weights (w_reserve aside): "
      f"{ {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items() if k != 'w_reserve'} }")
print(f"  θ = {THETA}")
print("=" * 60)

for w_val in ALL_WEIGHTS:
    tag = f"w{w_val:.2f}"
    wts = make_weights(w_val)

    rw, rxw, frw, muw, fdw, msw, tipw = [], [], [], [], [], [], []
    mgw, fyw = [], []
    traj_all, acts_all = [], []

    print(f"\n── w_reserve = {w_val} ─────────────────────────────────────")

    for seed in SWEEP_SEEDS:
        model_path = f"models/ppo_sweep_{tag}_seed{seed}{SUFFIX}"

        if EVAL_ONLY:
            if not (os.path.exists(model_path + ".zip")
                    or os.path.exists(model_path)):
                raise SystemExit(
                    f"ERROR: {model_path} not found - run without EVAL_ONLY first.")
            print(f"  Loading seed {seed}...", end="", flush=True)
            model = PPO.load(model_path, device="cpu")
        else:
            print(f"  Training seed {seed}...", end="", flush=True)

            train_env = GovernmentGymEnv(scenario="stress", horizon=HORIZON,
                                         seed=seed, reward_weights=wts)
            eval_env  = GovernmentGymEnv(scenario="stress", horizon=HORIZON,
                                         seed=seed, reward_weights=wts)

            log_dir = f"results/sweep_{tag}_seed{seed}{SUFFIX}"
            os.makedirs(log_dir, exist_ok=True)

            cb = EvalCallback(
                eval_env,
                n_eval_episodes=N_EVAL_EPS,
                eval_freq=EVAL_FREQ,
                log_path=log_dir,
                best_model_save_path=f"models/best_sweep_{tag}_seed{seed}{SUFFIX}",
                deterministic=True,
                verbose=0,
            )

            model = PPO(
                "MlpPolicy", train_env,
                n_steps=2048, batch_size=64, n_epochs=10,
                learning_rate=3e-4, gamma=0.99,
                verbose=0, seed=seed,
            )
            model.learn(total_timesteps=SWEEP_STEPS, callback=cb)
            model.save(model_path)

        fn = policy_fn_from_model(model)
        # Record trajectories and actions for EVERY seed, not just seed 0.
        #
        # Seed 0 is not representative of the policy the table reports. At
        # w_reserve=0.10 its mean regulation is 0.05 against a 5-seed mean of
        # 0.26; at w=0.30 it is 1.00 against a 5-seed mean of 0.62. A figure
        # drawn from seed 0 alone therefore contradicts the summary it is meant
        # to illustrate - and the regulation trend across weights IS the
        # headline mechanism. The figures now plot the 5-seed mean with a
        # min-max band. Cost is nil: these are 80-step deterministic rollouts.
        res = rollout(fn, "stress", seed, N_FINAL_EPS, wts,
                      record_traj=True, record_actions=True)

        rw.append(float(res["rewards"].mean()))
        rxw.append(float(res["rewards_ex_res"].mean()))
        frw.append(float(res["final_res"].mean()))
        muw.append(float(res["mean_u"].mean()))
        fdw.append(float(res["final_d"].mean()))
        msw.append(float(res["mean_spend"].mean()))
        mgw.append(float(res["mean_g"].mean()))
        fyw.append(float(res["final_y"].mean()))

        tv = res["tip_quarter"]
        tipw.append(float(np.nanmean(tv)) if not np.all(np.isnan(tv)) else np.nan)

        traj_all.append(res["traj"])
        acts_all.append(res["actions"])

        print(f"  reward={rw[-1]:.3f}  final_Res={frw[-1]:.3f}  "
              f"mean_u={muw[-1]:.4f}  mean_g={mgw[-1]:.5f}  "
              f"final_y={fyw[-1]:.3f}  tip={tip_str([tipw[-1]])}")

    sweep_results[w_val] = {
        "rewards":    rw,  "rewards_ex": rxw,
        "final_res":  frw, "mean_u":     muw,
        "final_d":    fdw, "mean_spend": msw,
        "mean_g":     mgw, "final_y":    fyw,
        "tip":        tipw,
        "traj_seeds": traj_all, "actions_seeds": acts_all,
    }
    rm2, rs2 = agg_seeds(rw)
    print(f"  w={w_val:.1f}  reward={rm2:.3f}±{rs2:.3f}  "
          f"final_Res={np.mean(frw):.3f}  tip={tip_str(tipw)}")


# ── Phase 2: Headline-weight selection - WITHDRAWN ──────────────────────────────
# The selection rule was "smallest w_reserve whose mean final Res exceeds θ".
# Under Calibration B EVERY row satisfies it, including w_reserve = 0.00, which
# carries no reserve penalty at all: nothing tips, at any weight, in any seed
# (WORK_LOG §5.6 item 5). A criterion that every candidate passes - including the
# null candidate - selects nothing, so reporting its output as "the headline
# weight" would assert a recommendation the experiment does not support.
#
# The rule was designed for Calibration A, where crossing θ was the binding
# challenge. It is not recalibrated here because there is no threshold-crossing
# question left to answer under B; the interesting variation is behavioural
# (reg 0.24 → 0.93) and is reported as such.
#
# No weight is marked in the tables or emphasised in the plots. The JSON records
# selected_w = null with the reason, so downstream consumers cannot silently
# resurrect w=0.10 as a "selected" value.
SELECTION_NOTE = (
    "WITHDRAWN - the rule (smallest w_reserve with mean final Res > θ) is "
    "satisfied by every row including the unpenalised w=0.00 baseline, so it "
    "carries no information under Calibration B. No headline weight is reported."
)
selected_w = None

print("\n" + "=" * 60)
print("Phase 2: Headline-weight selection")
print("=" * 60)
print(f"  {SELECTION_NOTE}")
_passing = [f"{ww:.2f}" for ww in ALL_WEIGHTS
            if float(np.mean(sweep_results[ww]["final_res"])) > THETA]
print(f"  Rows satisfying the old criterion (final Res > θ={THETA}): "
      f"{', '.join(_passing)}  ({len(_passing)}/{len(ALL_WEIGHTS)})")


# ── Phase 4: Summary table ────────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("RESULTS SUMMARY - Step 3 Reward Sensitivity Sweep")
print(f"  Stress scenario | All weights: {len(SWEEP_SEEDS)} seeds × {SWEEP_STEPS//1000}k steps")
print(f"  Suffix: {SUFFIX or '(none)'}   θ = {THETA}")
print("=" * 75)

hdr = (f"  {'w_res':>5}  {'Reward':>16}  {'Reward(ex-Res)':>15}  "
       f"{'Final Res':>13}  {'Tip θ':>7}  {'Mean u':>7}  "
       f"{'Mean g':>9}  {'Final y':>8}  {'Final d/Y':>9}  {'Spend':>6}")
print(hdr)
print("  " + "-" * 110)

table_rows = []
for wv in ALL_WEIGHTS:
    d  = sweep_results[wv]
    rm, rs   = agg_seeds(d["rewards"])
    rxm, rxs = agg_seeds(d["rewards_ex"])
    frm, frs = agg_seeds(d["final_res"])
    mum       = float(np.mean(d["mean_u"]))
    fdm       = float(np.mean(d["final_d"]))
    msm       = float(np.mean(d["mean_spend"]))
    mgm, mgs  = agg_seeds(d["mean_g"])
    fym, fys  = agg_seeds(d["final_y"])
    tstr      = tip_str(d["tip"])
    row = (f"  {wv:>5.2f}  {rm:>7.3f}±{rs:<6.3f}  "
           f"{rxm:>7.3f}±{rxs:<5.3f}  "
           f"{frm:>6.3f}±{frs:<5.3f}  {tstr:>7}  "
           f"{mum:>7.4f}  {mgm:>9.5f}  {fym:>8.3f}  {fdm:>9.3f}  {msm:>6.3f}")
    print(row)
    table_rows.append((wv, rm, rs, rxm, rxs, frm, frs, tstr, mum, fdm, msm,
                       mgm, mgs, fym, fys))

print("  " + "-" * 110)
print("=" * 110)
print(f"  {SELECTION_NOTE}")

# The trade-off the table exists to show. Res is bought with output, not with
# unemployment: u and Res improve together (a complementarity, §5.6 item 2), so
# the price of the reserve defence only becomes visible in the growth columns.
_y0 = float(np.mean(sweep_results[ALL_WEIGHTS[0]]["final_y"]))
_yN = float(np.mean(sweep_results[ALL_WEIGHTS[-1]]["final_y"]))
_r0 = float(np.mean(sweep_results[ALL_WEIGHTS[0]]["final_res"]))
_rN = float(np.mean(sweep_results[ALL_WEIGHTS[-1]]["final_res"]))
print(f"  Cost of the reserve defence, w={ALL_WEIGHTS[0]:.2f} → {ALL_WEIGHTS[-1]:.2f}: "
      f"final Res {_r0:.3f} → {_rN:.3f} (+{_rN-_r0:.3f}) "
      f"bought with final output {_y0:.3f} → {_yN:.3f} "
      f"({_y0/_yN:.1f}× lower).")
print(f"  NB: output DECLINES at every weight (mean g < 0 throughout) - this is "
      f"the stress\n      scenario, so the comparison is bad vs much worse, not "
      f"growth vs no growth.")

# Save summary text
with open(f"results/sweep_summary{SUFFIX}.txt", "w") as f:
    f.write("Step 3 - Reward Sensitivity Sweep (stress scenario)\n")
    f.write(f"Suffix: {SUFFIX or '(none)'}\n")
    f.write(f"All weights: {len(SWEEP_SEEDS)} seeds × {SWEEP_STEPS//1000}k steps "
            f"(no separate confirmation run - every row is at full fidelity)\n")
    f.write(f"w=0.00 trained fresh here, not reloaded from Step 2B\n")
    f.write(f"Reward weights (besides w_reserve): "
            f"{ {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items() if k != 'w_reserve'} }\n")
    f.write(f"Tipping threshold θ = {THETA}\n")
    if EVAL_ONLY:
        f.write("Generated in EVAL_ONLY mode: saved models re-evaluated, not "
                "retrained (env is deterministic, so rows are unchanged).\n")
    f.write("\n")
    f.write(f"{'w_res':>6}  {'Reward':>16}  {'Reward(ex-Res)':>15}  "
            f"{'Final Res':>13}  {'Tip θ':>7}  {'Mean u':>7}  "
            f"{'Mean g':>9}  {'Final y':>8}  {'Final d/Y':>9}  {'MeanSpend':>9}\n")
    f.write("-" * 118 + "\n")
    for (wv, rm, rs, rxm, rxs, frm, frs, tstr, mum, fdm, msm,
         mgm, mgs, fym, fys) in table_rows:
        f.write(f"{wv:>6.2f}  {rm:>7.3f}±{rs:<6.3f}  "
                f"{rxm:>7.3f}±{rxs:<5.3f}  "
                f"{frm:>6.3f}±{frs:<5.3f}  {tstr:>7}  "
                f"{mum:>7.4f}  {mgm:>9.5f}  {fym:>8.3f}  {fdm:>9.3f}  {msm:>9.3f}\n")
    f.write("-" * 118 + "\n")
    f.write(f"\nHeadline weight: {SELECTION_NOTE}\n")
    f.write(f"\nCost of the reserve defence, w={ALL_WEIGHTS[0]:.2f} → "
            f"{ALL_WEIGHTS[-1]:.2f}: final Res {_r0:.3f} → {_rN:.3f} "
            f"(+{_rN-_r0:.3f}), bought with final output {_y0:.3f} → {_yN:.3f} "
            f"({_y0/_yN:.1f}x lower).\n")
    f.write("NB: output declines at every weight (mean g < 0 throughout) - this "
            "is the stress scenario,\n    so the comparison is bad vs much "
            "worse, not growth vs no growth.\n")
print(f"\nSaved → results/sweep_summary{SUFFIX}.txt")

# ── Machine-readable handoff ───────────────────────────────────────────────────
with open(f"results/sweep_summary{SUFFIX}.json", "w") as f:
    json.dump({
        "suffix":       SUFFIX,
        "seeds":        SWEEP_SEEDS,
        "steps":        SWEEP_STEPS,
        "theta":        THETA,
        "reward_weights_base": {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items()
                                if k != "w_reserve"},
        "eval_only":       EVAL_ONLY,
        "selected_w":      selected_w,          # null - see selection_note
        "selection_note":  SELECTION_NOTE,
        "rows": {
            f"{wv:.2f}": {
                "reward_mean": rm, "reward_std": rs,
                "reward_ex_res_mean": rxm, "reward_ex_res_std": rxs,
                "final_res_mean": frm, "final_res_std": frs,
                "tip_quarter": tstr,
                "mean_u": mum, "final_d": fdm, "mean_spend": msm,
                "mean_g": mgm, "mean_g_std": mgs,
                "final_y": fym, "final_y_std": fys,
                "per_seed_reward":    sweep_results[wv]["rewards"],
                "per_seed_final_res": sweep_results[wv]["final_res"],
                "per_seed_mean_u":    sweep_results[wv]["mean_u"],
                "per_seed_mean_g":    sweep_results[wv]["mean_g"],
                "per_seed_final_y":   sweep_results[wv]["final_y"],
                "traj_seeds":         sweep_results[wv]["traj_seeds"],
                "actions_seeds":      sweep_results[wv]["actions_seeds"],
            }
            for (wv, rm, rs, rxm, rxs, frm, frs, tstr, mum, fdm, msm,
                 mgm, mgs, fym, fys) in table_rows
        },
    }, f, indent=2)
print(f"Handoff saved  → results/sweep_summary{SUFFIX}.json")


# ── Phase 5: Reward-hacking check (recalibrated detector) ───────────────────────
# The Calibration-A thresholds (mean spend < 0.10, mean train < 0.05) fired on
# all four weights under Calibration B and all four were false positives
# (WORK_LOG §5.6 item 7). The detector now lives in sweep_common.hacking_report,
# recalibrated for w_policy_cost = 0.02; the rationale for each replaced
# threshold is documented there.
print("\n" + "=" * 110)
print("REWARD-HACKING CHECK  (detector recalibrated for w_policy_cost = "
      f"{DEFAULT_REWARD_WEIGHTS['w_policy_cost']})")
print("=" * 110)

_ref_row = {
    "reward_ex_res": float(np.mean(sweep_results[0.0]["rewards_ex"])),
    "mean_u":        float(np.mean(sweep_results[0.0]["mean_u"])),
    "final_res":     float(np.mean(sweep_results[0.0]["final_res"])),
}

hacking_flags, hacking_notes = {}, {}
for wv in ALL_WEIGHTS:
    acts_seeds = [a for a in sweep_results[wv]["actions_seeds"] if a]
    if not acts_seeds:
        continue
    # Detector runs on the seed-averaged action trajectory, matching the table.
    acts = {k: list(np.mean([a[k] for a in acts_seeds], axis=0))
            for k in acts_seeds[0]}
    outcome = {
        "reward_ex_res": float(np.mean(sweep_results[wv]["rewards_ex"])),
        "mean_u":        float(np.mean(sweep_results[wv]["mean_u"])),
        "final_res":     float(np.mean(sweep_results[wv]["final_res"])),
    }
    flags, notes, _ = hacking_report(acts, ref=_ref_row, outcome=outcome)
    hacking_flags[wv], hacking_notes[wv] = flags, notes

    if flags:
        print(f"  w={wv:.2f}  *** FLAGGED ***")
        for fl in flags:
            print(f"          {fl}")
    else:
        print(f"  w={wv:.2f}  clean - no degenerate pattern")
    for nt in notes:
        print(f"          note: {nt}")

with open(f"results/sweep_hacking_check{SUFFIX}.txt", "w") as f:
    f.write("Reward-hacking check - detector recalibrated for w_policy_cost = "
            f"{DEFAULT_REWARD_WEIGHTS['w_policy_cost']}\n")
    f.write("Replaces the Calibration-A thresholds (spend<0.10, train<0.05), "
            "which produced\nfour false positives under Calibration B. See "
            "sweep_common.py for the rationale.\n\n")
    for wv in ALL_WEIGHTS:
        f.write(f"w_reserve={wv:.2f}: "
                f"{'FLAGGED' if hacking_flags.get(wv) else 'clean'}\n")
        for fl in hacking_flags.get(wv, []):
            f.write(f"    FLAG: {fl}\n")
        for nt in hacking_notes.get(wv, []):
            f.write(f"    note: {nt}\n")
print(f"\nSaved → results/sweep_hacking_check{SUFFIX}.txt")


# ── Phase 6: Figures ────────────────────────────────────────────────────────────
# Plotting lives in make_final_figures.py, which reads the JSON handoff written
# above. One implementation serves both entry points: this script (so a bare run
# still produces its figures) and the standalone final-figure build. A
# figure failure must not lose the summary, so it is caught and reported.
try:
    from make_final_figures import build_all
    build_all(SUFFIX)
except Exception as exc:                                    # noqa: BLE001
    print(f"\nWARNING: figure generation failed ({exc}).")
    print(f"  The summary and handoff above are complete and unaffected.")
    print(f"  Re-run figures alone with:  python make_final_figures.py")


print("\n" + "=" * 75)
print("All Step 3 outputs:")
print(f"  results/sweep_summary{SUFFIX}.txt / .json")
print(f"  results/sweep_hacking_check{SUFFIX}.txt")
print(f"  results/final/  (figure set - see make_final_figures.py)")
print("=" * 75)
