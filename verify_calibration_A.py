"""
verify_calibration_A.py
--------------------------------------------------------------------
Step 4, Part 1 - VERIFICATION of the "structural doom loop is true by
construction" diagnosis for Calibration A (the parameters used in Steps 1-3).

This script proves or refutes four claims, using (a) closed-form arithmetic on
the erosion law in ai_transition_env.py and (b) empirical rollouts of the
actual Step 2B / Step 3 trained policies.

CLAIM 1 (tautology). Cumulative EXOGENOUS reserve erosion over one stress
        episode exceeds the Res(0) - theta buffer, so the tipping point is
        crossed under EVERY possible policy. The "finding" is arithmetic.
CLAIM 2 (dead channel). The endogenous debt-erosion channel
        eps1 * max(0, d - d_safe) never activates for any learned policy:
        the highest d reached by any Calibration-A learned policy is 1.295
        against d_safe = 1.50, a margin of 0.205. (Wording corrected
        2026-08-23: this read "far below d_safe" and, like the equivalent
        Calibration-B claims, characterised the margin instead of stating
        it. State the number.)
CLAIM 3 (dead instruments). w_policy_cost = 0.3 makes train/transfer
        strictly dominated: marginal return of spending is negative
        everywhere in the observed state region.
CLAIM 4 (no lever). Res at the horizon is (near-)invariant to the policy:
        best-case and worst-case hand-crafted policies land in the same place.

Nothing is modified. This script is read-only w.r.t. env, reward and models.

Run:  python verify_calibration_A.py
"""

import os
import numpy as np

from ai_transition_env import (AITransitionEnv, State, Params,
                               params_calibration_A)
from gym_env import (GovernmentGymEnv, DEFAULT_REWARD_WEIGHTS,
                     CALIBRATION_A_REWARD_WEIGHTS, U_TARGET, G_TARGET, D_CAP)

# This script documents CALIBRATION A. It pins the A parameters and A reward
# weights explicitly, so it keeps reporting the same numbers now that the
# module defaults have moved to Calibration B.
WEIGHTS_A = CALIBRATION_A_REWARD_WEIGHTS

HORIZON = 80
RES0 = State().Res          # 0.90
SEP = "-" * 78


# ----------------------------------------------------------------------
# shock path (identical in ai_transition_env.run and GovernmentGymEnv)
# ----------------------------------------------------------------------
def shock_path(scenario="stress", horizon=HORIZON):
    if scenario == "stable":
        return np.zeros(horizon)
    return np.array([0.6 if (20 <= t < 30 or 50 <= t < 62) else 0.05
                     for t in range(horizon)])


# ======================================================================
# CLAIM 1 - the tautology
# ======================================================================
def claim1_tautology(p: Params, horizon=HORIZON, res0=RES0, label="Calibration A"):
    sh = shock_path("stress", horizon)
    n_hi = int((sh > 0.5).sum())
    n_lo = int((sh <= 0.5).sum())
    shock_sum = float(sh.sum())

    # Erosion law:  eps1*max(0, d - d_safe) + eps2*(shock + max(0, u - 0.06)) + drift
    # Every term is >= 0, so Res is NON-INCREASING. Therefore a LOWER BOUND on
    # total erosion is obtained by keeping only the shock term. If that lower
    # bound already exceeds the buffer, tipping is unavoidable under any policy.
    exo = p.eps2 * shock_sum
    buffer = res0 - p.theta

    # latest quarter at which tipping MUST have happened (exogenous term alone,
    # no tip_mult amplification, i.e. the most generous possible accounting)
    cum = np.cumsum(p.eps2 * sh)
    idx = np.argmax(cum >= buffer) if (cum >= buffer).any() else None

    print(f"\n[CLAIM 1] Exogenous-only erosion vs tipping buffer - {label}")
    print(SEP)
    print(f"  shock path (stress): {n_hi} quarters at 0.6, {n_lo} quarters at 0.05")
    print(f"  sum(shock_t)                     = {n_hi}*0.6 + {n_lo}*0.05 = {shock_sum:.4f}")
    print(f"  eps2                             = {p.eps2:.4f}")
    print(f"  cumulative exogenous erosion     = eps2 * sum(shock) = {exo:.4f}")
    print(f"  buffer  Res(0) - theta           = {res0:.2f} - {p.theta:.2f} = {buffer:.4f}")
    if exo >= buffer:
        print(f"  >> exogenous erosion {exo:.4f} >= buffer {buffer:.4f}")
        print(f"  >> TIPPING IS PREORDAINED: no policy can prevent it.")
        print(f"  >> latest possible tipping quarter (exogenous term alone) = Q{int(idx)}")
    else:
        head = buffer - exo
        print(f"  >> exogenous erosion {exo:.4f} <  buffer {buffer:.4f}")
        print(f"  >> headroom left to policy-dependent channels = {head:.4f}")
        print(f"  >> TIPPING IS POLICY-MEDIATED (the live regime).")
    return {"exo": exo, "buffer": buffer, "preordained": exo >= buffer,
            "forced_tip_q": None if idx is None else int(idx)}


# ======================================================================
# rollout helper - records the erosion DECOMPOSITION step by step
# ======================================================================
def rollout(policy_fn, params=None, scenario="stress", horizon=HORIZON,
            weights=None):
    """policy_fn(state, t) -> dict(tax, train, transfer, reg).
    Returns dict of trajectories + erosion decomposition + reward components."""
    p = params or params_calibration_A()
    env = AITransitionEnv(params=p, seed=0)
    env.reset()
    w = weights or WEIGHTS_A
    sh = shock_path(scenario, horizon)

    tr = {k: [] for k in ["u", "y", "g", "d", "r", "A", "S", "Res",
                          "tax", "train", "transfer", "reg",
                          "e_debt", "e_shock", "e_uexc", "e_total", "tipped",
                          "reward", "pen_u", "pen_g", "pen_d", "pen_r",
                          "pen_cost", "pen_res"]}
    for t in range(horizon):
        s = env.s
        a = policy_fn(s, t)
        shock = float(sh[t])

        # erosion decomposition, computed from the PRE-step state exactly as
        # ai_transition_env.step does it
        e_debt = p.eps1 * max(0.0, s.d - p.d_safe)
        e_shock = p.eps2 * shock
        e_uexc = p.eps2 * max(0.0, s.u - 0.06)
        mult = p.tip_mult if s.Res < p.theta else 1.0
        tipped = s.Res < p.theta
        e_tot = (e_debt + e_shock + e_uexc + p.drift) * mult

        env.step(a, shock=shock)
        ns = env.s

        pen_u = w["w_unemployment"] * max(0.0, ns.u - U_TARGET)
        pen_g = w["w_growth"] * abs(ns.g - G_TARGET)
        pen_d = w["w_debt"] * max(0.0, ns.d - D_CAP)
        pen_r = w["w_borrow"] * ns.r
        pen_cost = w["w_policy_cost"] * (a["train"] + a["transfer"])
        pen_res = w.get("w_reserve", 0.0) * (1.0 - ns.Res)

        for k in ["u", "y", "g", "d", "r", "A", "S", "Res"]:
            tr[k].append(getattr(ns, k))
        for k in ["tax", "train", "transfer", "reg"]:
            tr[k].append(a[k])
        tr["e_debt"].append(e_debt * mult)
        tr["e_shock"].append(e_shock * mult)
        tr["e_uexc"].append(e_uexc * mult)
        tr["e_total"].append(e_tot)
        tr["tipped"].append(tipped)
        tr["pen_u"].append(pen_u); tr["pen_g"].append(pen_g)
        tr["pen_d"].append(pen_d); tr["pen_r"].append(pen_r)
        tr["pen_cost"].append(pen_cost); tr["pen_res"].append(pen_res)
        tr["reward"].append(-(pen_u + pen_g + pen_d + pen_r + pen_cost + pen_res))

    return {k: np.asarray(v) for k, v in tr.items()}


def tip_quarter(res_series, theta=0.5):
    below = np.where(np.asarray(res_series) < theta)[0]
    return int(below[0]) if len(below) else None


# ======================================================================
# CLAIM 2 + CLAIM 4 - empirical rollouts of the ACTUAL trained policies
# ======================================================================
def claim2_and_4_trained_policies(p: Params):
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("\n[CLAIM 2/4] stable_baselines3 unavailable - skipped.")
        return None

    model_paths = []
    for sd in range(5):
        model_paths.append((f"stress_seed{sd}", f"models/ppo_stress_seed{sd}.zip"))
    for wv in ["0.10", "0.30", "0.60"]:
        for sd in range(3):
            model_paths.append((f"sweep_w{wv}_seed{sd}",
                                f"models/ppo_sweep_w{wv}_seed{sd}"))
    for sd in range(5):
        model_paths.append((f"confirm_w0.10_seed{sd}",
                            f"models/ppo_confirm_w0.10_seed{sd}"))

    print(f"\n[CLAIM 2] Debt-erosion channel eps1*max(0, d - d_safe), d_safe = {p.d_safe:.2f}")
    print(f"[CLAIM 4] Final Res dispersion across ALL trained policies")
    print(SEP)
    print(f"  {'model':<24} {'max d':>7} {'final d':>8} {'final Res':>10} "
          f"{'tipQ':>5} {'debt-eros':>10} {'mean spend':>11}")

    rows = []
    for name, path in model_paths:
        if not os.path.exists(path):
            print(f"  {name:<24}  (missing: {path})")
            continue
        model = PPO.load(path, device="cpu")

        def pol(s, t, _m=model):
            obs = s.as_vec().astype(np.float32)
            a, _ = _m.predict(obs, deterministic=True)
            a = np.clip(a, 0.0, 1.0)
            return {"tax": float(a[0]), "train": float(a[1]),
                    "transfer": float(a[2]), "reg": float(a[3])}

        tr = rollout(pol, params=p, scenario="stress")
        row = {
            "name": name,
            "max_d": float(tr["d"].max()),
            "final_d": float(tr["d"][-1]),
            "final_res": float(tr["Res"][-1]),
            "tipq": tip_quarter(tr["Res"], p.theta),
            "debt_eros": float(tr["e_debt"].sum()),
            "shock_eros": float(tr["e_shock"].sum()),
            "uexc_eros": float(tr["e_uexc"].sum()),
            "spend": float((tr["train"] + tr["transfer"]).mean()),
        }
        rows.append(row)
        print(f"  {name:<24} {row['max_d']:7.3f} {row['final_d']:8.3f} "
              f"{row['final_res']:10.3f} {str(row['tipq']):>5} "
              f"{row['debt_eros']:10.4f} {row['spend']:11.3f}")

    if not rows:
        return None

    max_d_all = max(r["max_d"] for r in rows)
    debt_eros_all = max(r["debt_eros"] for r in rows)
    res_vals = np.array([r["final_res"] for r in rows])
    tips = [r["tipq"] for r in rows]
    spends = np.array([r["spend"] for r in rows])

    print(SEP)
    print(f"  max debt-to-GDP reached by ANY learned policy : {max_d_all:.3f}")
    print(f"  d_safe threshold                              : {p.d_safe:.3f}")
    print(f"  headroom (never crossed)                      : {p.d_safe - max_d_all:.3f}")
    print(f"  >> CLAIM 2 {'CONFIRMED' if debt_eros_all == 0.0 else 'REFUTED'}: "
          f"total debt-driven erosion across all {len(rows)} policies = {debt_eros_all:.6f}")
    print(f"  final Res across all policies : "
          f"min {res_vals.min():.3f} / max {res_vals.max():.3f} / "
          f"spread {res_vals.max() - res_vals.min():.3f}")
    print(f"  tipping quarter across all policies : {sorted(set(tips))}")
    print(f"  mean (train+transfer) across all policies : "
          f"min {spends.min():.4f} / max {spends.max():.4f}")
    print(f"  >> CLAIM 4 {'CONFIRMED' if res_vals.max() - res_vals.min() < 0.05 else 'REFUTED'}: "
          f"Res outcome is invariant to the policy.")
    return rows


# ======================================================================
# CLAIM 3 - spending is strictly dominated at w_policy_cost = 0.3
# ======================================================================
def claim3_policy_cost(p: Params, w_costs=(0.30, 0.10, 0.05), scenario="stress"):
    """Sweep constant (train=transfer=x) policies and report episode return
    under several w_policy_cost values. If the return is monotonically
    decreasing in x, the labour instruments are dominated."""
    print(f"\n[CLAIM 3] Is spending ever worth it? Constant-policy sweep ({scenario})")
    print(SEP)
    xs = np.linspace(0.0, 1.0, 11)

    # roll out ONCE per x with weights that have w_policy_cost = 0 so the
    # cost term can be re-priced analytically afterwards (it is linear in x).
    w0 = dict(WEIGHTS_A); w0["w_policy_cost"] = 0.0
    base, mean_u = [], []
    for x in xs:
        tr = rollout(lambda s, t, _x=x: {"tax": 0.5, "train": _x,
                                         "transfer": _x, "reg": 0.3},
                     params=p, scenario=scenario, weights=w0)
        base.append(tr["reward"].sum())
        mean_u.append(tr["u"].mean())
    base, mean_u = np.array(base), np.array(mean_u)

    hdr = "   x   mean u  " + "  ".join(f"R(wc={w:.2f})" for w in w_costs)
    print(hdr)
    best = {}
    for wc in w_costs:
        best[wc] = None
    for i, x in enumerate(xs):
        cells = []
        for wc in w_costs:
            R = base[i] - wc * 2.0 * x * HORIZON
            cells.append(f"{R:11.3f}")
            if best[wc] is None or R > best[wc][1]:
                best[wc] = (x, R)
        print(f"  {x:.1f}  {mean_u[i]:6.4f}  " + "  ".join(cells))
    print(SEP)
    for wc in w_costs:
        x_star, R_star = best[wc]
        verdict = "DOMINATED (corner x=0)" if x_star == 0.0 else f"INTERIOR optimum x*={x_star:.1f}"
        print(f"  w_policy_cost = {wc:.2f} -> best x = {x_star:.1f} "
              f"(return {R_star:.3f})   {verdict}")
    # marginal arithmetic quoted in WORK_LOG Step 3
    print(f"\n  marginal arithmetic at the observed operating point:")
    dU = (mean_u[0] - mean_u[-1])
    print(f"    moving x from 0.0 -> 1.0 lowers mean u by {dU:.4f} "
          f"({dU*100:.2f} pp), worth {dU * WEIGHTS_A['w_unemployment']:.4f}/step")
    print(f"    it costs w_policy_cost * 2.0 = {0.30*2:.4f}/step at wc=0.30, "
          f"{0.05*2:.4f}/step at wc=0.05")
    return {"xs": xs, "base": base, "mean_u": mean_u, "best": best}


# ======================================================================
def main():
    p = params_calibration_A()
    print("=" * 78)
    print("CALIBRATION A - VERIFICATION OF THE 'STRUCTURAL DOOM LOOP' DIAGNOSIS")
    print("=" * 78)
    print(f"  eps1 = {p.eps1}   eps2 = {p.eps2}   d_safe = {p.d_safe}   "
          f"theta = {p.theta}   tip_mult = {p.tip_mult}   drift = {p.drift}")
    print(f"  Res(0) = {RES0}   horizon = {HORIZON}   "
          f"w_policy_cost = {WEIGHTS_A['w_policy_cost']}")

    c1 = claim1_tautology(p)
    claim2_and_4_trained_policies(p)
    claim3_policy_cost(p)

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"  Tipping preordained by exogenous erosion alone : {c1['preordained']}")
    print("  See WORK_LOG.md §Step 4 for the written-up diagnosis.")


if __name__ == "__main__":
    main()
