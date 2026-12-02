"""
diagnose_v2.py
--------------------------------------------------------------------
Step 5 diagnostic - what did the Calibration-B (v2) policies actually DO?

The reward tables in summary_v2 / step2b_summary_v2 / sweep_summary_v2 say how
well each policy scored. They do not say whether the agent defended the reserve,
whether the endogenous debt-erosion channel fired, or which instruments it used.
Those are the questions Calibration B was rebuilt to be able to answer (§4.9),
so they are measured here directly.

Read-only: loads existing _v2 models, trains nothing, overwrites no model.

For each policy family it reports, per seed and averaged:
  final Res, min Res, tipping quarter, max/final debt, mean unemployment,
  mean spend, and the erosion decomposition (exogenous / u-excess / DEBT),
  reusing the same instrumented rollout as the Step 4 verification so the
  numbers are directly comparable with §4.5's hand-crafted policies.

Run:  SUFFIX=_v2 python diagnose_v2.py
Output: results/diagnostics{SUFFIX}.txt / .json
"""

import json
import os
import sys

import numpy as np
from stable_baselines3 import PPO

from ai_transition_env import Params, State, rule_based_policy
from gym_env import DEFAULT_REWARD_WEIGHTS
from verify_calibration_A import rollout, tip_quarter

SUFFIX  = os.environ.get("SUFFIX", "_v2")
SEEDS   = [0, 1, 2, 3, 4]
HORIZON = 80

os.makedirs("results", exist_ok=True)

P = Params()                    # Calibration B (module defaults)
W = DEFAULT_REWARD_WEIGHTS      # w_policy_cost = 0.02, w_reserve = 0.0


def ppo_policy_fn(model, reg_cap=None):
    """Adapt an SB3 model to the (state, t) -> action-dict interface used by
    verify_calibration_A.rollout. Observation order matches GovernmentGymEnv.

    reg_cap applies the regulation ablation's cap. It MUST be passed for the
    ablation family: those policies were trained inside a capped environment,
    so evaluating them uncapped would let them regulate at a level the
    environment never allowed during training - and would report an ablation
    that did not happen."""
    def fn(s: State, t=None):
        obs = np.array([s.u, s.y, s.g, s.d, s.r, s.A, s.S, s.Res],
                       dtype=np.float32)
        a, _ = model.predict(obs, deterministic=True)
        a = np.clip(a, 0.0, 1.0)
        reg = float(a[3]) if reg_cap is None else float(min(a[3], reg_cap))
        return {"tax": float(a[0]), "train": float(a[1]),
                "transfer": float(a[2]), "reg": reg}
    return fn


def summarise(tr):
    return {
        "final_Res": float(tr["Res"][-1]),
        "min_Res":   float(tr["Res"].min()),
        "tip":       tip_quarter(tr["Res"], P.theta),
        "max_d":     float(tr["d"].max()),
        "final_d":   float(tr["d"][-1]),
        "mean_u":    float(tr["u"].mean()),
        # Growth accounting (Step 6). The reserve defence is bought with output
        # via the regulation drag, so the diagnostics have to price it: mean_g
        # and final_y are what make the cost side of the trade-off visible.
        # mean_A is included because it is the intermediate link in the chain
        # reg ↑ → A ↓ → productivity ↓ → g ↓.
        "mean_g":    float(tr["g"].mean()),
        "final_y":   float(tr["y"][-1]),
        "mean_y":    float(tr["y"].mean()),
        "mean_A":    float(tr["A"].mean()),
        "final_A":   float(tr["A"][-1]),
        "mean_tax":      float(tr["tax"].mean()),
        "mean_train":    float(tr["train"].mean()),
        "mean_transfer": float(tr["transfer"].mean()),
        "mean_reg":      float(tr["reg"].mean()),
        "mean_spend":    float((tr["train"] + tr["transfer"]).mean()),
        "e_shock": float(tr["e_shock"].sum()),
        "e_uexc":  float(tr["e_uexc"].sum()),
        "e_debt":  float(tr["e_debt"].sum()),
        "e_total": float(tr["e_total"].sum()),
    }


def model_exists(path):
    """SB3 omits the .zip extension when the path already looks like it has a
    suffix - which it does for the sweep models, whose names contain 'w0.10'.
    So both spellings have to be accepted."""
    return os.path.exists(path + ".zip") or os.path.exists(path)


def family(name, model_tmpl, scenario, reg_cap=None):
    """Roll out one model family (5 seeds) and return per-seed summaries."""
    rows = []
    for seed in SEEDS:
        path = model_tmpl.format(seed=seed)
        if not model_exists(path):
            sys.exit(f"ERROR: {path} not found - run the {name} stage first.")
        model = PPO.load(path)
        tr = rollout(ppo_policy_fn(model, reg_cap=reg_cap), params=P,
                     scenario=scenario, horizon=HORIZON, weights=W)
        rows.append(summarise(tr))
    return rows


def agg(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return float(v.mean()), float(v.std())


def tip_summary(rows):
    tips = [r["tip"] for r in rows]
    finite = [t for t in tips if t is not None]
    if not finite:
        return "never (all 5 seeds)"
    if len(finite) < len(tips):
        return f"Q{int(round(float(np.mean(finite))))} in {len(finite)}/{len(tips)} seeds"
    return f"Q{int(round(float(np.mean(finite))))} (all seeds)"


# (name, model template, scenario, reg_cap)
FAMILIES = [
    ("calm-trained, stress eval",   f"models/ppo_stable_seed{{seed}}{SUFFIX}", "stress", None),
    ("calm-trained, calm eval",     f"models/ppo_stable_seed{{seed}}{SUFFIX}", "stable", None),
    ("stress-trained, stress eval", f"models/ppo_stress_seed{{seed}}{SUFFIX}", "stress", None),
    ("stress-trained, calm eval",   f"models/ppo_stress_seed{{seed}}{SUFFIX}", "stable", None),
]

# Sweep families, if the sweep has finished
for wv in [0.0, 0.1, 0.3, 0.6]:
    tmpl = f"models/ppo_sweep_w{wv:.2f}_seed{{seed}}{SUFFIX}"
    if model_exists(tmpl.format(seed=0)):
        FAMILIES.append((f"sweep w_reserve={wv:.2f}, stress eval", tmpl, "stress", None))

# Step 6 regulation ablation, if it has finished. The cap is read from the
# ablation's own handoff rather than restated, so the two can never disagree
# about what was actually ablated.
_abl_path = f"results/ablation_reg_summary{SUFFIX}.json"
if os.path.exists(_abl_path):
    with open(_abl_path) as _f:
        _abl = json.load(_f)
    _cap = float(_abl["reg_cap"])
    _w   = float(_abl["w_reserve"])
    _tmpl = f"models/ppo_ablation_regcap_w{_w:.2f}_seed{{seed}}{SUFFIX}"
    if model_exists(_tmpl.format(seed=0)):
        FAMILIES.append(
            (f"ABLATION w_reserve={_w:.2f}, reg<={_cap:.2f}, stress eval",
             _tmpl, "stress", _cap))

lines = []
def out(s=""):
    print(s)
    lines.append(s)

out("=" * 100)
out(f"Step 5 diagnostic - Calibration-B (v2) policy behaviour   [suffix '{SUFFIX}']")
out(f"  Params: eps1={P.eps1}  eps2={P.eps2}  d_safe={P.d_safe}  "
    f"theta={P.theta}  tip_mult={P.tip_mult}")
out(f"  Reward: {W}")
out(f"  {len(SEEDS)} seeds, deterministic, horizon={HORIZON}")
out("=" * 100)

results = {}
for name, tmpl, scen, cap in FAMILIES:
    rows = results[name] = family(name, tmpl, scen, reg_cap=cap)
    fr_m, fr_s = agg(rows, "final_Res")
    mu_m, _    = agg(rows, "mean_u")
    md_m, _    = agg(rows, "max_d")
    ed_m, ed_s = agg(rows, "e_debt")
    es_m, _    = agg(rows, "e_shock")
    tr_m, _    = agg(rows, "mean_train")
    tf_m, _    = agg(rows, "mean_transfer")
    tx_m, _    = agg(rows, "mean_tax")
    rg_m, _    = agg(rows, "mean_reg")
    mg_m, mg_s = agg(rows, "mean_g")
    fy_m, _    = agg(rows, "final_y")
    mA_m, _    = agg(rows, "mean_A")

    out()
    out(f"── {name} " + "─" * max(0, 70 - len(name)))
    out(f"   final Res      {fr_m:.3f} ± {fr_s:.3f}     tipping: {tip_summary(rows)}")
    out(f"   mean u         {mu_m:.4f}          max debt/GDP: {md_m:.3f}  "
        f"(d_safe={P.d_safe})")
    out(f"   growth         mean g {mg_m:+.5f} ± {mg_s:.5f}   final y {fy_m:.3f}   "
        f"mean AI adoption A {mA_m:.3f}")
    out(f"   erosion        exogenous {es_m:.4f} | u-excess "
        f"{agg(rows,'e_uexc')[0]:.4f} | DEBT {ed_m:.4f} ± {ed_s:.4f}")
    out(f"   actions        tax {tx_m:.3f}  train {tr_m:.3f}  "
        f"transfer {tf_m:.3f}  reg {rg_m:.3f}")
    out(f"   per-seed Res   " + "  ".join(f"{r['final_Res']:.3f}" for r in rows))

# ── Baselines, same instrumentation ────────────────────────────────────────────
out()
out("=" * 100)
out("Baselines (same rollout, same params/weights)")
out("=" * 100)
for scen in ["stable", "stress"]:
    tr = rollout(lambda s, t=None: rule_based_policy(s), params=P,
                 scenario=scen, horizon=HORIZON, weights=W)
    r = summarise(tr)
    results[f"rule_based, {scen} eval"] = [r]
    out(f"  rule_based / {scen:<6}  final Res {r['final_Res']:.3f}  "
        f"tip {r['tip']}  max d {r['max_d']:.3f}  mean u {r['mean_u']:.4f}  "
        f"e_debt {r['e_debt']:.4f}  spend {r['mean_spend']:.3f}")

with open(f"results/diagnostics{SUFFIX}.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
with open(f"results/diagnostics{SUFFIX}.json", "w") as f:
    json.dump(results, f, indent=2)
out()
out(f"Saved → results/diagnostics{SUFFIX}.txt / .json")
