"""
sanity_calibration_B.py
--------------------------------------------------------------------
Step 4, Part 2 - NO-LEARNING SANITY CHECK for Calibration B.

This is the gate that must pass BEFORE any RL is re-run. It verifies the two
design constraints that Calibration A failed:

  (a) CALM REGIME IS STABLE. Under a sensible policy in scenario='stable',
      the reserve advantage Res holds near its initial 0.90, debt stays below
      d_safe, and the tipping threshold theta is never approached.

  (b) TIPPING IS POLICY-MEDIATED. Under scenario='stress', a PRUDENT
      hand-crafted policy keeps Res above theta for the whole episode, while an
      IMPRUDENT high-spending policy crosses it. Both policies are stable in
      calm, so the difference is not a policy that is simply broken - it is the
      stress interaction that separates them.

The imprudent policy is deliberately TEMPTING, not stupid: it delivers LOWER
unemployment than the prudent policy in both regimes. It fails only through the
financing channel. That is what makes the tipping point a genuine trade-off the
RL agent has to discover rather than an outcome fixed by arithmetic.

Run:  python sanity_calibration_B.py
Outputs: results/sanity_calibration_B.txt
         results/sanity_calibration_B.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai_transition_env import Params, params_calibration_A, rule_based_policy
from gym_env import DEFAULT_REWARD_WEIGHTS
from verify_calibration_A import rollout, tip_quarter, claim1_tautology, shock_path

HORIZON = 80
os.makedirs("results", exist_ok=True)


def _clip(x, lo, hi):
    return float(np.clip(x, lo, hi))


# ----------------------------------------------------------------------
# Two hand-crafted policies. Neither is tuned to win; both are plausible
# stances a government could take.
# ----------------------------------------------------------------------
def prudent_policy(s, t=None):
    """Debt-anchored activism. Trains into rising unemployment, but taxes back
    hard as debt approaches the reserve-safe ceiling, and runs no transfers."""
    return {
        "tax":      _clip(0.25 + 2.5 * (s.d - 1.00), 0.0, 1.0),
        "train":    _clip(0.15 + 3.0 * (s.u - 0.05), 0.0, 0.50),
        "transfer": 0.0,
        "reg":      0.25,
    }


def imprudent_policy(s, t=None):
    """Deficit-financed activism. Spends harder on BOTH labour instruments and
    lets debt drift, taxing back only weakly. Buys lower unemployment."""
    return {
        "tax":      _clip(0.20 + 1.0 * (s.d - 1.00), 0.0, 1.0),
        "train":    _clip(0.35 + 4.0 * (s.u - 0.05), 0.0, 1.0),
        "transfer": _clip(0.15 + 4.0 * (s.u - 0.05), 0.0, 1.0),
        "reg":      0.25,
    }


POLICIES = [("prudent", prudent_policy),
            ("imprudent", imprudent_policy),
            ("rule_based (existing baseline)", lambda s, t=None: rule_based_policy(s))]


def summarise(tr, p):
    return {
        "R": float(tr["reward"].sum()),
        "finRes": float(tr["Res"][-1]),
        "minRes": float(tr["Res"].min()),
        "tip": tip_quarter(tr["Res"], p.theta),
        "maxd": float(tr["d"].max()),
        "find": float(tr["d"][-1]),
        "meanu": float(tr["u"].mean()),
        "maxu": float(tr["u"].max()),
        "spend": float((tr["train"] + tr["transfer"]).mean()),
        "e_debt": float(tr["e_debt"].sum()),
        "e_shock": float(tr["e_shock"].sum()),
        "e_uexc": float(tr["e_uexc"].sum()),
    }


def main():
    p = Params()                       # Calibration B (module defaults)
    pA = params_calibration_A()
    w = DEFAULT_REWARD_WEIGHTS         # w_policy_cost = 0.02
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 84)
    out("CALIBRATION B - NO-LEARNING SANITY CHECK (gate before re-running RL)")
    out("=" * 84)
    out(f"  Calibration A : eps2={pA.eps2:.3f}  d_safe={pA.d_safe:.2f}  w_policy_cost=0.30")
    out(f"  Calibration B : eps2={p.eps2:.3f}  d_safe={p.d_safe:.2f}  w_policy_cost="
        f"{w['w_policy_cost']:.2f}")
    out(f"  unchanged     : eps1={p.eps1:.3f}  theta={p.theta:.2f}  "
        f"tip_mult={p.tip_mult:.1f}  drift={p.drift:.1f}  Res(0)=0.90")

    # ---- the arithmetic that motivated the recalibration, re-run on B -----
    c1 = claim1_tautology(p, label="Calibration B")
    assert not c1["preordained"], "Calibration B still preordains tipping!"

    # ---- run every policy in both regimes ---------------------------------
    res = {}
    for name, pol in POLICIES:
        for scen in ["stable", "stress"]:
            tr = rollout(pol, params=p, scenario=scen, weights=w)
            res[(name, scen)] = (tr, summarise(tr, p))

    out("\n[A] CALM REGIME - does Res hold?")
    out("-" * 84)
    out(f"  {'policy':<32} {'finRes':>7} {'tipQ':>5} {'max d':>7} {'mean u':>7} "
        f"{'debt-eros':>10} {'return':>9}")
    for name, _ in POLICIES:
        m = res[(name, "stable")][1]
        out(f"  {name:<32} {m['finRes']:7.3f} {str(m['tip']):>5} {m['maxd']:7.3f} "
            f"{m['meanu']:7.4f} {m['e_debt']:10.4f} {m['R']:9.3f}")
    mp = res[("prudent", "stable")][1]
    mi = res[("imprudent", "stable")][1]
    ok_a = (mp["tip"] is None and mi["tip"] is None
            and mp["finRes"] > 0.85 and mi["finRes"] > 0.85)
    out(f"  >> CONSTRAINT (a) {'PASS' if ok_a else 'FAIL'}: in calm both policies hold "
        f"Res at {mp['finRes']:.3f} / {mi['finRes']:.3f} (start 0.90), neither tips.")

    out("\n[B] STRESS REGIME - is tipping policy-mediated?")
    out("-" * 84)
    out(f"  {'policy':<32} {'finRes':>7} {'tipQ':>5} {'max d':>7} {'mean u':>7} "
        f"{'spend':>6} {'debt-eros':>10} {'return':>9}")
    for name, _ in POLICIES:
        m = res[(name, "stress")][1]
        out(f"  {name:<32} {m['finRes']:7.3f} {str(m['tip']):>5} {m['maxd']:7.3f} "
            f"{m['meanu']:7.4f} {m['spend']:6.3f} {m['e_debt']:10.4f} {m['R']:9.3f}")
    sp = res[("prudent", "stress")][1]
    si = res[("imprudent", "stress")][1]
    ok_b = (sp["tip"] is None and sp["finRes"] > p.theta
            and si["tip"] is not None and si["finRes"] < p.theta)
    out(f"  >> CONSTRAINT (b) {'PASS' if ok_b else 'FAIL'}: prudent holds Res at "
        f"{sp['finRes']:.3f} (> theta={p.theta}); imprudent crosses at Q{si['tip']} "
        f"and ends at {si['finRes']:.3f}.")

    out("\n[C] THE TRADE-OFF IS REAL (why the imprudent policy is tempting)")
    out("-" * 84)
    out(f"  mean unemployment, stress : prudent {sp['meanu']:.4f} vs "
        f"imprudent {si['meanu']:.4f}  "
        f"({'imprudent LOWER' if si['meanu'] < sp['meanu'] else 'prudent lower'})")
    out(f"  mean unemployment, calm   : prudent {mp['meanu']:.4f} vs "
        f"imprudent {mi['meanu']:.4f}  "
        f"({'imprudent LOWER' if mi['meanu'] < mp['meanu'] else 'prudent lower'})")
    out(f"  >> The imprudent policy BUYS lower unemployment "
        f"({(sp['meanu']-si['meanu'])*100:.2f} pp under stress) and pays for it with "
        f"the reserve. That is the trade-off the RL agent must now discover.")

    out("\n[D] EROSION DECOMPOSITION, STRESS (which channel does the work?)")
    out("-" * 84)
    out(f"  {'policy':<32} {'exogenous':>10} {'u-excess':>10} {'debt':>10} {'total':>10}")
    for name, _ in POLICIES:
        m = res[(name, "stress")][1]
        tot = m["e_shock"] + m["e_uexc"] + m["e_debt"]
        out(f"  {name:<32} {m['e_shock']:10.4f} {m['e_uexc']:10.4f} "
            f"{m['e_debt']:10.4f} {tot:10.4f}")
    out(f"  >> Under Calibration A the 'debt' column was identically 0.0000 for all "
        f"19 trained\n     policies. It is now the channel that decides the outcome.")

    out("\n" + "=" * 84)
    out(f"GATE: constraint (a) {'PASS' if ok_a else 'FAIL'}   "
        f"constraint (b) {'PASS' if ok_b else 'FAIL'}   "
        f"-> {'CLEARED for RL re-run' if (ok_a and ok_b) else 'DO NOT PROCEED'}")
    out("=" * 84)

    with open("results/sanity_calibration_B.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    _plot(res, p)
    print("\nWrote results/sanity_calibration_B.txt and "
          "results/sanity_calibration_B.png")
    return ok_a and ok_b


def _plot(res, p):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    colours = {"prudent": "#2A9D8F", "imprudent": "#E76F51",
               "rule_based (existing baseline)": "#8D99AE"}
    panels = [("Res", "Reserve advantage"), ("d", "Debt / GDP"),
              ("u", "Unemployment")]

    for row, scen in enumerate(["stable", "stress"]):
        for col, (key, title) in enumerate(panels):
            ax = axes[row][col]
            for name, _ in POLICIES:
                tr = res[(name, scen)][0]
                ax.plot(tr[key], color=colours[name], lw=1.9,
                        label=name if (row == 0 and col == 0) else None)
            if key == "Res":
                ax.axhline(p.theta, ls="--", c="k", lw=1,
                           label="theta = 0.50" if (row == 0 and col == 0) else None)
                ax.set_ylim(-0.02, 0.95)
            if key == "d":
                ax.axhline(p.d_safe, ls="--", c="k", lw=1,
                           label="d_safe = 1.05" if (row == 0 and col == 0) else None)
            if scen == "stress":
                for a, b in [(20, 30), (50, 62)]:
                    ax.axvspan(a, b, color="#FFD166", alpha=0.25, lw=0)
            ax.set_title(f"{title} - {scen}", fontsize=10)
            ax.grid(alpha=0.25)
            if row == 1:
                ax.set_xlabel("quarter")
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Calibration B sanity check - tipping is policy-mediated\n"
                 "shaded = stress-shock windows | stylised model; "
                 "coefficients are hand-calibrated placeholders", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("results/sanity_calibration_B.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
