"""
train_ablation_reg.py
--------------------------------------------------------------------
Step 6 - REGULATION ABLATION. Fulfils the ablation commitment in DESIGN_DOC §8.

The question
------------
The Step 3 v2 sweep (WORK_LOG §5.6) shows that as w_reserve rises the agent
raises regulation (0.242 → 0.929), unemployment falls (8.45% → 7.27%), the
u-excess erosion term shrinks (0.0405 → 0.0213) and final Res rises
(0.539 → 0.558). That is a *correlation across weights*. It is consistent with
"the agent defends the reserve by slowing the AI transition", but it does not
establish that regulation is the channel - w_reserve could in principle be
acting through some other route that happens to move reg along with it.

The test
--------
Retrain at w_reserve = 0.60 - the weight with the strongest observed defence -
with the regulation lever CAPPED at 0.20, and change nothing else. If
regulation is the mechanism, removing it must remove the defence.

The cap is deliberately a CLEAN KNOCKOUT rather than a matched control: 0.20
sits *below* the 0.242 that even the unpenalised w=0.00 agent uses, so the cap
removes the regulation channel outright rather than only the incremental
defence. Final Res is therefore predicted to fall to or BELOW the w=0.00
baseline of 0.539, not merely back to it.

Predictions (two-sided, so the test can fail in an informative direction)
------------------------------------------------------------------------
  1. final Res falls from 0.558 back toward (or below) 0.539
  2. mean u rises from 0.0726 back toward (or above) 0.0845
  3. mean growth IMPROVES relative to uncapped w=0.60 - the regulation drag
     (0.02·reg directly, plus reg → A ↓ → productivity ↓) is what the defence
     was being paid for. This is the other half of the causal claim: it pins
     the growth cost on regulation too, not just the Res gain.
  4. the erosion decomposition shifts back: u-excess erosion rises from 0.0213
     toward 0.0405, with debt erosion still 0.0000.

RESULT (run 2026-08-06; full write-up in WORK_LOG §6.3)
------------------------------------------------------
Prediction 1 FAILED, and informatively. Final Res fell only 0.558 → 0.550,
staying ABOVE the 0.539 baseline: capping regulation removed only ~41% of the
reserve gain. Prediction 3 passed (growth recovered −0.0407 → −0.0310).

The reason is a SUBSTITUTION the prediction did not anticipate. Denied
regulation, the agent switches to TRAINING (mean 0.411, against 0.000 when
regulation is available), funded by near-maximal taxation (0.995). Both levers
close the same displacement gap `lam·max(0, dA − dS)` - regulation by
suppressing dA, training by raising dS. So regulation is the channel an
unconstrained optimiser PREFERS, not the only channel available, and the
Step 3 headline must be stated that way.

Design
------
5 seeds × 300k steps, stress scenario - identical to every sweep row, so the
capped and uncapped w=0.60 rows differ in exactly one thing.

The cap is applied in TWO places on purpose: inside the env (so PPO trains
against it) and around the policy at evaluation (so the recorded action
trajectory shows the EFFECTIVE reg, not the raw pre-clip network output). Both
give the same effective action; recording the raw output would have made the
actions plot claim a regulation level the environment never saw.

Nothing else is modified: ai_transition_env.py and gym_env.py are untouched,
and the reward weights come from gym_env.DEFAULT_REWARD_WEIGHTS via
sweep_common.make_weights - this file holds no calibration constants.

Outputs (SUFFIX defaults to "_v2")
----------------------------------
results/ablation_reg_summary{SUFFIX}.txt / .json
models/ppo_ablation_regcap_w0.60_seed{n}{SUFFIX}.zip
"""

import json
import os
import sys

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from gym_env import GovernmentGymEnv, DEFAULT_REWARD_WEIGHTS
from sweep_common import (HORIZON, THETA, agg_seeds, make_weights,
                          policy_fn_from_model, rollout, tip_str)

SUFFIX = os.environ.get("SUFFIX", "_v2")

# ── Config ─────────────────────────────────────────────────────────────────────
W_RESERVE   = 0.60     # the weight with the strongest observed reserve defence
REG_CAP     = 0.20     # clean knockout: below even the w=0.00 agent's 0.242
SEEDS       = [0, 1, 2, 3, 4]
STEPS       = 300_000
EVAL_FREQ   = 10_000
N_EVAL_EPS  = 5
N_FINAL_EPS = 20

# Skip training and evaluate saved models (for re-generating the summary).
EVAL_ONLY = os.environ.get("EVAL_ONLY", "").lower() in ("1", "true", "yes")

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

TAG = f"ablation_regcap_w{W_RESERVE:.2f}"


class RegCappedGymEnv(GovernmentGymEnv):
    """GovernmentGymEnv with the regulation lever clipped to [0, reg_cap].

    Subclassed rather than edited into gym_env.py so the ablation cannot leak
    into any other experiment: every other script keeps the uncapped env.
    """

    def __init__(self, *args, reg_cap=REG_CAP, **kwargs):
        super().__init__(*args, **kwargs)
        self.reg_cap = float(reg_cap)

    def step(self, action):
        a = np.array(action, dtype=np.float32).copy()
        a[3] = np.clip(a[3], 0.0, self.reg_cap)
        return super().step(a)


def capped_env_factory(scenario, horizon, seed, weights):
    return RegCappedGymEnv(scenario=scenario, horizon=horizon, seed=seed,
                           reward_weights=weights, reg_cap=REG_CAP)


def capped_policy_fn(model):
    """Policy wrapper that applies the same cap, so recorded actions are the
    effective ones."""
    base = policy_fn_from_model(model)

    def fn(obs):
        a = np.array(base(obs), dtype=np.float32).copy()
        a[3] = np.clip(a[3], 0.0, REG_CAP)
        return a
    return fn


# ── Reference rows from the uncapped sweep ─────────────────────────────────────
# Read from the sweep handoff for THIS suffix rather than restated here. A
# missing or growth-less handoff is a hard exit with the command to run, never
# a fallback (WORK_LOG §5.1b).
_sweep_path = f"results/sweep_summary{SUFFIX}.json"
if not os.path.exists(_sweep_path):
    sys.exit(f"ERROR: {_sweep_path} not found.\n"
             f"  The ablation is reported against the uncapped sweep rows.\n"
             f"  Run:  SUFFIX={SUFFIX} python train_sweep.py")
with open(_sweep_path) as f:
    _sweep = json.load(f)

_ref_key = f"{W_RESERVE:.2f}"
if _ref_key not in _sweep["rows"]:
    sys.exit(f"ERROR: {_sweep_path} has no w_reserve={_ref_key} row.")
if "mean_g" not in _sweep["rows"][_ref_key]:
    sys.exit(f"ERROR: {_sweep_path} predates the growth columns.\n"
             f"  Run:  EVAL_ONLY=1 SUFFIX={SUFFIX} python train_sweep.py")

REF_UNCAPPED = _sweep["rows"][_ref_key]      # uncapped w=0.60
REF_BASELINE = _sweep["rows"]["0.00"]        # unpenalised baseline

print("=" * 78)
print(f"Step 6: REGULATION ABLATION   suffix='{SUFFIX}'")
print(f"  w_reserve = {W_RESERVE}   reg capped at {REG_CAP}   scenario='stress'")
print(f"  {len(SEEDS)} seeds × {STEPS:,} steps"
      + ("   [EVAL_ONLY: loading saved models]" if EVAL_ONLY else ""))
print(f"  reward weights (w_reserve aside): "
      f"{ {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items() if k != 'w_reserve'} }")
print(f"  θ = {THETA}")
print(f"  reference: uncapped w=0.60 (Res {REF_UNCAPPED['final_res_mean']:.3f}), "
      f"baseline w=0.00 (Res {REF_BASELINE['final_res_mean']:.3f})")
print("=" * 78)

wts = make_weights(W_RESERVE)

rw, rxw, frw, muw, fdw, msw, mgw, fyw, tipw = [], [], [], [], [], [], [], [], []
# Recorded for every seed, not just seed 0: seed 0 is not representative of the
# policy the table reports (see the note in train_sweep.py), and the figures
# plot 5-seed means.
traj_all, acts_all = [], []

for seed in SEEDS:
    model_path = f"models/ppo_{TAG}_seed{seed}{SUFFIX}"

    if EVAL_ONLY:
        if not (os.path.exists(model_path + ".zip") or os.path.exists(model_path)):
            sys.exit(f"ERROR: {model_path} not found - run without EVAL_ONLY first.")
        print(f"  Loading seed {seed}...", end="", flush=True)
        model = PPO.load(model_path, device="cpu")
    else:
        print(f"  Training seed {seed}...", end="", flush=True)

        train_env = capped_env_factory("stress", HORIZON, seed, wts)
        eval_env  = capped_env_factory("stress", HORIZON, seed, wts)

        log_dir = f"results/{TAG}_seed{seed}{SUFFIX}"
        os.makedirs(log_dir, exist_ok=True)

        cb = EvalCallback(
            eval_env,
            n_eval_episodes=N_EVAL_EPS,
            eval_freq=EVAL_FREQ,
            log_path=log_dir,
            best_model_save_path=f"models/best_{TAG}_seed{seed}{SUFFIX}",
            deterministic=True,
            verbose=0,
        )

        model = PPO(
            "MlpPolicy", train_env,
            n_steps=2048, batch_size=64, n_epochs=10,
            learning_rate=3e-4, gamma=0.99,
            verbose=0, seed=seed,
        )
        model.learn(total_timesteps=STEPS, callback=cb)
        model.save(model_path)

    res = rollout(capped_policy_fn(model), "stress", seed, N_FINAL_EPS, wts,
                  record_traj=True, record_actions=True,
                  env_factory=capped_env_factory)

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
          f"mean_u={muw[-1]:.4f}  mean_g={mgw[-1]:.5f}  tip={tip_str([tipw[-1]])}")

rm,  rs  = agg_seeds(rw)
rxm, rxs = agg_seeds(rxw)
frm, frs = agg_seeds(frw)
mum, mus = agg_seeds(muw)
fdm, _   = agg_seeds(fdw)
msm, _   = agg_seeds(msw)
mgm, mgs = agg_seeds(mgw)
fym, fys = agg_seeds(fyw)
tstr     = tip_str(tipw)
reg_eff  = (float(np.mean([np.mean(a["reg"]) for a in acts_all if a]))
            if any(acts_all) else float("nan"))

# ── Comparison table ───────────────────────────────────────────────────────────
rows = [
    ("w=0.60, reg CAPPED ≤0.20", frm, frs, mum, mgm, fym, rxm, tstr),
    ("w=0.60, uncapped",
     REF_UNCAPPED["final_res_mean"], REF_UNCAPPED["final_res_std"],
     REF_UNCAPPED["mean_u"], REF_UNCAPPED["mean_g"], REF_UNCAPPED["final_y"],
     REF_UNCAPPED["reward_ex_res_mean"], REF_UNCAPPED["tip_quarter"]),
    ("w=0.00, unpenalised baseline",
     REF_BASELINE["final_res_mean"], REF_BASELINE["final_res_std"],
     REF_BASELINE["mean_u"], REF_BASELINE["mean_g"], REF_BASELINE["final_y"],
     REF_BASELINE["reward_ex_res_mean"], REF_BASELINE["tip_quarter"]),
]

lines = []
def out(s=""):
    print(s)
    lines.append(s)

out()
out("=" * 100)
out("REGULATION ABLATION - RESULT")
out("=" * 100)
out(f"  {'run':<30} {'final Res':>14}  {'mean u':>8}  {'mean g':>9}  "
    f"{'final y':>8}  {'reward ex-Res':>14}  {'tip':>6}")
out("  " + "-" * 96)
for (name, fr, fsd, mu, mg, fy, rx, tp) in rows:
    out(f"  {name:<30} {fr:>7.3f}±{fsd:<6.3f} {mu:>8.4f}  {mg:>9.5f}  "
        f"{fy:>8.3f}  {rx:>14.3f}  {tp:>6}")
out("  " + "-" * 96)

d_res = frm - REF_UNCAPPED["final_res_mean"]
d_u   = mum - REF_UNCAPPED["mean_u"]
d_g   = mgm - REF_UNCAPPED["mean_g"]
vs_base_res = frm - REF_BASELINE["final_res_mean"]

out()
out(f"  Effective mean reg under the cap: {reg_eff:.3f}  (uncapped w=0.60: 0.929)")
out(f"  Δ final Res vs uncapped w=0.60 : {d_res:+.4f}")
out(f"  Δ final Res vs w=0.00 baseline : {vs_base_res:+.4f}")
out(f"  Δ mean u    vs uncapped w=0.60 : {d_u:+.4f}")
out(f"  Δ mean g    vs uncapped w=0.60 : {d_g:+.5f}  "
    f"({'growth recovers' if d_g > 0 else 'growth does NOT recover'})")
out()
out("  Prediction check:")
out(f"    1. Res falls back to/below 0.539 baseline .... "
    f"{'PASS' if frm <= REF_BASELINE['final_res_mean'] + 1e-9 else 'FAIL'} "
    f"({frm:.3f})")
out(f"    2. mean u rises toward/above 0.0845 ......... "
    f"{'PASS' if mum >= REF_BASELINE['mean_u'] - 1e-9 else 'PARTIAL'} "
    f"({mum:.4f})")
out(f"    3. growth improves vs uncapped w=0.60 ....... "
    f"{'PASS' if d_g > 0 else 'FAIL'} ({mgm:.5f} vs {REF_UNCAPPED['mean_g']:.5f})")
out("=" * 100)

with open(f"results/ablation_reg_summary{SUFFIX}.txt", "w") as f:
    f.write(f"Step 6 - Regulation ablation (stress scenario)\n")
    f.write(f"Suffix: {SUFFIX or '(none)'}\n")
    f.write(f"w_reserve = {W_RESERVE}, regulation capped at {REG_CAP}\n")
    f.write(f"{len(SEEDS)} seeds × {STEPS//1000}k steps\n")
    f.write(f"Reward weights (besides w_reserve): "
            f"{ {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items() if k != 'w_reserve'} }\n")
    f.write(f"Tipping threshold θ = {THETA}\n\n")
    f.write("\n".join(lines) + "\n")
print(f"\nSaved → results/ablation_reg_summary{SUFFIX}.txt")

with open(f"results/ablation_reg_summary{SUFFIX}.json", "w") as f:
    json.dump({
        "suffix": SUFFIX,
        "w_reserve": W_RESERVE,
        "reg_cap": REG_CAP,
        "seeds": SEEDS,
        "steps": STEPS,
        "theta": THETA,
        "reward_weights_base": {k: v for k, v in DEFAULT_REWARD_WEIGHTS.items()
                                if k != "w_reserve"},
        "capped": {
            "reward_mean": rm, "reward_std": rs,
            "reward_ex_res_mean": rxm, "reward_ex_res_std": rxs,
            "final_res_mean": frm, "final_res_std": frs,
            "mean_u": mum, "mean_u_std": mus,
            "mean_g": mgm, "mean_g_std": mgs,
            "final_y": fym, "final_y_std": fys,
            "final_d": fdm, "mean_spend": msm,
            "tip_quarter": tstr,
            "effective_mean_reg": reg_eff,
            "per_seed_final_res": frw,
            "per_seed_mean_u": muw,
            "per_seed_mean_g": mgw,
            "per_seed_reward": rw,
            "traj_seeds": traj_all,
            "actions_seeds": acts_all,
        },
        "reference_uncapped_w060": REF_UNCAPPED,
        "reference_baseline_w000": REF_BASELINE,
        "deltas": {
            "res_vs_uncapped": d_res,
            "res_vs_baseline": vs_base_res,
            "u_vs_uncapped": d_u,
            "g_vs_uncapped": d_g,
        },
    }, f, indent=2)
print(f"Handoff saved  → results/ablation_reg_summary{SUFFIX}.json")
print("\nRun `python diagnose_v2.py` to add the erosion decomposition for this family.")
