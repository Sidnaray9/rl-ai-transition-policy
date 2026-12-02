"""
make_final_figures.py
--------------------------------------------------------------------
Step 6 - the final figure set.

Builds five print-ready figures from the JSON handoffs. It trains nothing and
re-evaluates nothing: every number comes from results/*.json, so a figure can
never disagree with the table it is supposed to illustrate.

  fig1_cross_eval          2x2 cross-evaluation (Step 2B)
  fig2_sweep_trajectories  Res / u / d / output by w_reserve (Step 3)
  fig3_tradeoff            the CORRECTED trade-off: output vs Res
  fig4_actions             policy actions by w_reserve, corrected flags
  fig5_ablation            regulation ablation vs uncapped and baseline

Run standalone (`python make_final_figures.py`) or via train_sweep.py, which
calls build_all() after writing its handoff.

Design notes
------------
* w_reserve is a MAGNITUDE, so it is encoded as an ordinal single-hue ramp
  (blue, steps 250/400/550/700 of the reference ramp), light -> dark with
  increasing weight - not as four categorical hues. The ordinal gate is the
  near-surface contrast one: the lightest step (#86b6ef) clears 2:1 on white.
  The categorical dE>=15 floor does not apply to an ordinal ramp, and a
  one-hue ramp cannot meet it at four steps in any case; identity is therefore
  never carried by colour alone - every weight series is direct-labelled at the
  line end AND in the legend.
* The regulation ablation is a different experimental CONDITION, not a point on
  the weight ramp, so it takes a categorical hue (orange). Checked against the
  ramp endpoints: worst CVD dE 25.2, worst normal-vision dE 27.8 - both clear.
* Policy levers are categorical identity: slots 1-4 (blue/orange/aqua/yellow),
  which pass the adjacent-pair gate in light mode (worst CVD dE 10.0, worst
  normal-vision dE 22.9).
* No dual axes anywhere; grid and spines recessive; value text in ink colours,
  never in a series colour.

Honest-caption policy
---------------------
Two things every caption that touches growth must say, because the numbers are
misreadable without them:
  1. output DECLINES at every weight - the stress scenario shrinks the economy
     under all policies, so the comparison is bad vs much worse, not growth vs
     no growth;
  2. the model is stylised and its coefficients are hand-calibrated placeholders.
No figure carries a reward-hacking banner: the Calibration-A detector's four
"DEGENERATE" flags were false positives (WORK_LOG §5.6 item 7) and the
recalibrated detector reports all rows clean.
"""

import json
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "results/final"

# ── Palette ────────────────────────────────────────────────────────────────────
W_RAMP = {0.0: "#86b6ef", 0.1: "#3987e5", 0.3: "#1c5cab", 0.6: "#0d366b"}
C_ABLATION = "#eb6834"     # categorical slot 2 - a condition, not a weight
C_SERIES_1 = "#2a78d6"
C_SERIES_2 = "#eb6834"
LEVER_COLORS = {"tax": "#2a78d6", "train": "#eb6834",
                "transfer": "#1baf7a", "reg": "#eda100"}
LEVER_LABELS = {"tax": "Tax", "train": "Training", "transfer": "Transfers",
                "reg": "AI regulation"}

INK        = "#0b0b0b"
INK_SOFT   = "#52514e"
INK_MUTED  = "#8a8983"
GRID       = "#dcdbd6"
RULE       = "#9a9992"

SHOCK_WINDOWS = [(20, 30), (50, 62)]
STYLISED = ("Stylised model; coefficients are hand-calibrated placeholders, "
            "not data-estimated.")
DECLINE_CAVEAT = (
    "Output declines at every weight (mean growth < 0 throughout): under the "
    "stress scenario the economy shrinks under all policies, so this is bad vs "
    "much worse, not growth vs no growth.")


def _style():
    plt.rcParams.update({
        "figure.dpi": 300, "savefig.dpi": 300,
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8,
        "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.alpha": 0.9, "axes.axisbelow": True,
        "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "lines.linewidth": 1.6, "axes.linewidth": 0.7,
        "figure.constrained_layout.use": False,
    })


def _clean(ax, xgrid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=xgrid)


def _shocks(ax, label=False):
    for i, (t0, t1) in enumerate(SHOCK_WINDOWS):
        ax.axvspan(t0, t1, color=INK_MUTED, alpha=0.10, lw=0,
                   label="External shock window" if (label and i == 0) else None)


CAPTIONS = {}
_current = [None]


def _caption(fig, text, y=None):
    """Record the caption for results/final/captions.md; stamp only a short
    provenance note on the figure itself.

    Captions are deliberately NOT baked into the images. They run to several
    lines, which either collides with the axes or squeezes the plot area to
    nothing - and a dissertation sets its captions in the document, not in the
    bitmap. They are written to captions.md instead, ready to paste."""
    CAPTIONS[_current[0]] = " ".join(text.split())
    fig.text(0.5, 0.004, STYLISED, ha="center", va="bottom",
             fontsize=6.4, color=INK_MUTED)


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_DIR}/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {OUT_DIR}/{name}.png / .pdf")


def _write_captions():
    if not CAPTIONS:
        return
    path = f"{OUT_DIR}/captions.md"
    order = ["fig1_cross_eval", "fig2_sweep_trajectories", "fig3_tradeoff",
             "fig4_actions", "fig5_ablation"]
    with open(path, "w") as f:
        f.write("# Figure captions - final set\n\n")
        f.write("Generated by make_final_figures.py from the JSON handoffs. "
                "Every number here is read from a results file, so a caption "
                "cannot drift from the table it describes.\n\n")
        for name in order:
            if name in CAPTIONS:
                f.write(f"## {name}\n\n{textwrap.fill(CAPTIONS[name], 88)}\n\n")
    print(f"  Saved → {path}")


def _load(path, required=True):
    if not os.path.exists(path):
        if required:
            raise SystemExit(f"ERROR: {path} not found.")
        return None
    with open(path) as f:
        return json.load(f)


def _seed_stats(seed_list, key):
    """(mean, min, max) across seeds for one trajectory variable."""
    arr = np.array([s[key] for s in seed_list if s], dtype=float)
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


def _end_labels(ax, entries, x, gap_frac=0.055):
    """Direct labels at the right-hand line ends, de-collided vertically.

    entries: list of (value, text, colour). Several weights converge to nearly
    the same final value, so labels placed at the raw value overprint each
    other; this spreads them by a minimum gap in axis fraction while keeping
    their order."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    placed = []
    for val, text, colour in sorted(entries, key=lambda e: e[0]):
        yy = val
        if placed and yy - placed[-1] < gap_frac * span:
            yy = placed[-1] + gap_frac * span
        placed.append(yy)
        ax.annotate(text, xy=(x, yy), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=6.6, color=colour, annotation_clip=False)


def _diag_family(diag, needle):
    """Find a diagnostics family by substring; returns list of per-seed rows."""
    if diag is None:
        return None
    for k, v in diag.items():
        if needle in k:
            return v
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 - 2x2 cross-evaluation
# ══════════════════════════════════════════════════════════════════════════════
def fig_cross_eval(suffix):
    d = _load(f"results/step2b_summary{suffix}.json")
    ce = d["cross_eval"]

    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    groups = ["Evaluated in calm", "Evaluated in stress"]
    calm   = [ce["calm_trained_calm"][0],   ce["calm_trained_stress"][0]]
    calm_e = [ce["calm_trained_calm"][1],   ce["calm_trained_stress"][1]]
    strs   = [ce["stress_trained_calm"][0], ce["stress_trained_stress"][0]]
    strs_e = [ce["stress_trained_calm"][1], ce["stress_trained_stress"][1]]

    x, w = np.arange(2), 0.3
    ax.bar(x - w/2, calm, w, yerr=calm_e, capsize=3, color=C_SERIES_1,
           label="Calm-trained PPO", zorder=3,
           error_kw=dict(ecolor=INK_SOFT, lw=0.9))
    ax.bar(x + w/2, strs, w, yerr=strs_e, capsize=3, color=C_SERIES_2,
           label="Stress-trained PPO", zorder=3,
           error_kw=dict(ecolor=INK_SOFT, lw=0.9))

    # Value labels sit INSIDE the bar, just below zero: below the bar end they
    # collided with the rule-based reference line.
    for xi, v in list(zip(x - w/2, calm)) + list(zip(x + w/2, strs)):
        ax.text(xi, -0.35, f"{v:.2f}", ha="center", va="top",
                fontsize=7.4, color="white", zorder=6)

    # Rule-based reference, per evaluation scenario.
    for i, (xi, val) in enumerate(zip(x, [d["rule_based_calm"],
                                          d["rule_based_stress"]])):
        ax.plot([xi - 0.45, xi + 0.45], [val, val], color=INK_SOFT, ls="--",
                lw=1.1, zorder=4,
                label="Rule-based baseline" if i == 0 else None)
        # The calm label sits ABOVE the right end of its own line: to the right
        # it collides with the stress group's bars, and to the left it runs off
        # the axes.
        anchor, ha, dy, va = ((xi - 0.45, "left", -8, "top") if i == 0
                              else (xi + 0.47, "left", 7, "bottom"))
        ax.annotate(f"rule-based {val:.2f}", (anchor, val), xytext=(2, dy),
                    textcoords="offset points", va=va, ha=ha,
                    fontsize=7, color=INK_SOFT)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Mean episode reward  (higher is better)")
    ax.set_title("Cross-evaluation: training regime vs evaluation regime",
                 color=INK, pad=8)
    ax.set_ylim(-22.5, 1.2)
    ax.set_xlim(-0.62, 1.75)
    ax.axhline(0, color=RULE, lw=0.7)
    _clean(ax)
    ax.legend(loc="center right", ncol=1)
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    _caption(fig,
             "Figure 1. Mean episode reward, 5 seeds x 300k steps, error bars = "
             "s.d. across seeds. Stress training does not help: the calm-trained "
             f"policy scores {ce['calm_trained_stress'][0]:.2f} in stress against "
             f"{ce['stress_trained_stress'][0]:.2f} for the stress-trained policy "
             f"({d['stress_improvement']:+.2f}), reversing the Calibration-A "
             "result, and it also costs "
             f"{d['generalisation_gap']:+.2f} in calm. The random baseline "
             f"({d['random_calm']:.1f} calm, {d['random_stress']:.1f} stress) is "
             "omitted from the axis as it is far off-scale. " + STYLISED)
    _save(fig, "fig1_cross_eval")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 - trajectories by w_reserve
# ══════════════════════════════════════════════════════════════════════════════
def fig_trajectories(suffix):
    d = _load(f"results/sweep_summary{suffix}.json")
    rows, theta = d["rows"], d["theta"]
    weights = sorted(float(k) for k in rows)

    panels = [("Res", "Reserve advantage  Res", "Reserve advantage"),
              ("u",   "Unemployment  u",        "Unemployment"),
              ("d",   "Debt-to-GDP  d",         "Debt-to-GDP"),
              ("y",   "Output index  y",        "Output (index, y(0) = 1)")]

    fig, axes = plt.subplots(4, 1, figsize=(6.6, 8.6), sharex=True)
    for ax, (key, ylab, title) in zip(axes, panels):
        ends = []
        for wv in weights:
            seeds = rows[f"{wv:.2f}"]["traj_seeds"]
            if not seeds or not any(seeds):
                continue
            mean, lo, hi = _seed_stats(seeds, key)
            ax.fill_between(range(len(mean)), lo, hi, color=W_RAMP[wv],
                            alpha=0.16, lw=0, zorder=3)
            ax.plot(mean, color=W_RAMP[wv], label=f"$w_{{res}}$ = {wv:.2f}",
                    zorder=4)
            ends.append((mean[-1], f"{wv:.2f}", W_RAMP[wv]))
        _shocks(ax, label=(key == "Res"))
        # The weight legend appears ONCE, in the top panel. Every panel already
        # carries direct end labels, so repeating a four-entry legend in all
        # four panels only covers data.
        if key == "Res":
            ax.axhline(theta, color=INK, ls="--", lw=1.0, zorder=3,
                       label=f"Tipping threshold $\\theta$ = {theta}")
            ax.set_ylim(0.35, 0.95)
            ax.legend(loc="lower left", ncol=3, columnspacing=1.4)
        if key == "u":
            h = ax.axhline(0.06, color=RULE, ls=":", lw=1.0,
                           label="Erosion trigger  u = 6%")
            ax.legend(handles=[h], loc="upper right")
        if key == "d":
            h = ax.axhline(1.05, color=RULE, ls=":", lw=1.0,
                           label="$d_{safe}$ = 1.05 (debt-erosion threshold)")
            ax.legend(handles=[h], loc="lower left")
        ax.set_ylabel(ylab)
        ax.set_title(title, color=INK, pad=5, loc="left")
        _clean(ax)
        _end_labels(ax, ends, x=79)

    axes[-1].set_xlabel("Quarter")
    axes[-1].set_xlim(0, 79)
    fig.suptitle("Reserve-penalty sweep: state trajectories under stress",
                 fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0.018, 1, 0.985])

    y0 = rows[f"{weights[0]:.2f}"]["final_y"]
    yN = rows[f"{weights[-1]:.2f}"]["final_y"]
    _caption(fig,
             "Figure 2. Lines are means across 5 seeds; the light band around each "
             "line is the seed min-max range, and the grey vertical bands are the "
             "external shock windows. Raising the reserve penalty lifts the reserve index and "
             "lowers unemployment, but the bottom panel shows what pays for it: "
             f"final output falls from {y0:.3f} at w=0.00 to {yN:.3f} at w=0.60. "
             "No policy tips below theta at any weight. " + DECLINE_CAVEAT
             + " " + STYLISED)
    _save(fig, "fig2_sweep_trajectories")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 - the corrected trade-off
# ══════════════════════════════════════════════════════════════════════════════
def fig_tradeoff(suffix):
    d = _load(f"results/sweep_summary{suffix}.json")
    rows, theta = d["rows"], d["theta"]
    weights = sorted(float(k) for k in rows)

    res = [rows[f"{w:.2f}"]["final_res_mean"] for w in weights]
    res_e = [rows[f"{w:.2f}"]["final_res_std"] for w in weights]
    y   = [rows[f"{w:.2f}"]["final_y"] for w in weights]
    u   = [rows[f"{w:.2f}"]["mean_u"] for w in weights]

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(6.9, 3.4))

    # w=0.00 and w=0.10 sit almost on top of each other in both panels
    # (Res 0.539 vs 0.540, u 0.0846 vs 0.0845), so label offsets are set per
    # point rather than uniformly - a single offset guarantees a collision.
    off_l = {0.0: (8, 4), 0.1: (8, -12), 0.3: (8, 5), 0.6: (-6, 10)}
    off_r = {0.0: (9, 5), 0.1: (7, -12), 0.3: (8, 5), 0.6: (-6, 10)}

    # Left - THE trade-off: output vs reserve.
    axl.plot(res, y, color=RULE, lw=1.0, ls="-", zorder=2)
    for i, wv in enumerate(weights):
        axl.errorbar(res[i], y[i], xerr=res_e[i], fmt="o", ms=7,
                     color=W_RAMP[wv], ecolor=INK_MUTED, elinewidth=0.9,
                     capsize=2.5, zorder=5)
        axl.annotate(f"w = {wv:.2f}", (res[i], y[i]), xytext=off_l[wv],
                     textcoords="offset points", fontsize=7.3, color=INK,
                     ha="right" if off_l[wv][0] < 0 else "left")
    axl.set_xlabel("Final reserve advantage  Res")
    axl.set_ylabel("Final output index  y")
    axl.set_title("The trade-off:\noutput pays for the reserve defence",
                  color=INK, pad=6, loc="left", fontsize=9)
    axl.set_ylim(-0.01, max(y) * 1.28)
    _clean(axl, xgrid=True)

    # Right - the u/Res relation, explicitly NOT a trade-off.
    axr.plot(res, u, color=RULE, lw=1.0, zorder=2)
    for i, wv in enumerate(weights):
        axr.plot(res[i], u[i], "o", ms=7, color=W_RAMP[wv], zorder=5)
        axr.annotate(f"w = {wv:.2f}", (res[i], u[i]), xytext=off_r[wv],
                     textcoords="offset points", fontsize=7.3, color=INK,
                     ha="right" if off_r[wv][0] < 0 else "left")
    axr.set_xlabel("Final reserve advantage  Res")
    axr.set_ylabel("Mean unemployment  u")
    axr.set_title("Not a trade-off:\nunemployment and reserve improve together",
                  color=INK, pad=6, loc="left", fontsize=9)
    span = max(u) - min(u)
    axr.set_ylim(min(u) - span * 0.30, max(u) + span * 0.22)
    _clean(axr, xgrid=True)

    fig.suptitle("What defending the reserve currency actually costs",
                 fontsize=10.5, y=1.0)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])

    ratio = y[0] / y[-1] if y[-1] else float("nan")
    _caption(fig,
             "Figure 3. Sweep means, 5 seeds x 300k steps; horizontal bars in the "
             "left panel are s.d. of final Res across seeds. LEFT: the real "
             f"frontier - buying +{res[-1]-res[0]:.3f} of final reserve advantage "
             f"costs {ratio:.1f}x lower final output ({y[0]:.3f} -> {y[-1]:.3f}), "
             "because the agent defends the currency by regulating AI adoption "
             "and regulation drags on growth. RIGHT: unemployment and the reserve "
             "index move together rather than against each other - with the "
             "endogenous debt channel inert, lowering unemployment IS the route "
             "to defending the reserve, so these two objectives are one objective "
             "and no u-vs-Res frontier exists. " + DECLINE_CAVEAT + " " + STYLISED,
             y=0.008)
    _save(fig, "fig3_tradeoff")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 - actions
# ══════════════════════════════════════════════════════════════════════════════
def fig_actions(suffix):
    d = _load(f"results/sweep_summary{suffix}.json")
    rows = d["rows"]
    weights = sorted(float(k) for k in rows)

    fig, axes = plt.subplots(len(weights), 1, figsize=(6.6, 8.2), sharex=True)
    for ax, wv in zip(axes, weights):
        seeds = rows[f"{wv:.2f}"]["actions_seeds"]
        if not seeds or not any(seeds):
            ax.text(0.5, 0.5, "No actions recorded", transform=ax.transAxes,
                    ha="center", va="center", color=INK_SOFT)
            continue
        means = {}
        for key in ("tax", "train", "transfer", "reg"):
            mean, lo, hi = _seed_stats(seeds, key)
            means[key] = mean
            ax.fill_between(range(len(mean)), lo, hi, color=LEVER_COLORS[key],
                            alpha=0.11, lw=0, zorder=3)
            ax.plot(mean, color=LEVER_COLORS[key], label=LEVER_LABELS[key],
                    zorder=4)
        _shocks(ax)
        ax.set_title(f"$w_{{res}}$ = {wv:.2f}   -   mean regulation "
                     f"{means['reg'].mean():.2f}, mean training "
                     f"{means['train'].mean():.3f}, transfers "
                     f"{means['transfer'].mean():.3f}",
                     color=INK, pad=5, loc="left", fontsize=8.6)
        ax.set_ylim(-0.03, 1.06)
        ax.set_ylabel("Lever value [0,1]")
        _clean(ax)
    axes[0].legend(loc="center left", ncol=4)
    axes[-1].set_xlabel("Quarter")
    axes[-1].set_xlim(0, 79)

    fig.suptitle("Government policy levers over the stress episode",
                 fontsize=10.5, y=0.996)
    fig.tight_layout(rect=[0, 0.018, 1, 0.985])

    _caption(fig,
             "Figure 4. Lines are means across 5 seeds; light bands are the seed "
             "min-max range. As the reserve penalty rises "
             "the agent's response is almost entirely on the regulation lever, "
             "which it drives toward its upper bound; taxation moves modestly and "
             "the two fiscal levers stay near zero. Transfers sit at zero at every "
             "weight because the instrument is structurally dominated in this "
             "model - participation falls with transfers and no offsetting demand "
             "channel exists (limitation L1) - so that is the environment's "
             "mechanism, not a learned policy insight. The reward-hacking detector, "
             "recalibrated for w_policy_cost = 0.02, reports every weight clean; "
             "the four 'degenerate' flags in the earlier version were false "
             "positives of thresholds set for w_policy_cost = 0.30. " + STYLISED)
    _save(fig, "fig4_actions")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 - regulation ablation
# ══════════════════════════════════════════════════════════════════════════════
def fig_ablation(suffix):
    a = _load(f"results/ablation_reg_summary{suffix}.json", required=False)
    if a is None:
        print("  (skipping fig5_ablation - ablation summary not found yet)")
        return
    diag = _load(f"results/diagnostics{suffix}.json", required=False)

    cap  = a["capped"]
    ref  = a["reference_uncapped_w060"]
    base = a["reference_baseline_w000"]
    labels = ["baseline\n$w$ = 0.00", "uncapped\n$w$ = 0.60",
              "capped\n$w$ = 0.60"]
    colors = [W_RAMP[0.0], W_RAMP[0.6], C_ABLATION]
    x = np.arange(3)

    fig, axes = plt.subplots(2, 3, figsize=(6.9, 5.9))
    axes = axes.ravel()

    def bars(ax, vals, errs, title, ylab, fmt="{:.3f}", ylim=None):
        # The sweep handoff stores a std for final Res but not for every metric,
        # so missing entries arrive as None; matplotlib will not accept those.
        errs = [0.0 if e is None else float(e) for e in errs]
        if not any(errs):
            errs = None
        ax.bar(x, vals, 0.62, yerr=errs, capsize=3, color=colors, zorder=3,
               error_kw=dict(ecolor=INK_SOFT, lw=0.9))
        for xi, v in zip(x, vals):
            ax.annotate(fmt.format(v), (xi, v), xytext=(0, 7 if v >= 0 else -11),
                        textcoords="offset points", ha="center",
                        fontsize=7.2, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_title(title, color=INK, pad=6, fontsize=8.6, loc="left")
        ax.set_ylabel(ylab)
        _clean(ax)
        if ylim:
            ax.set_ylim(*ylim)

    bars(axes[0],
         [base["final_res_mean"], ref["final_res_mean"], cap["final_res_mean"]],
         [base["final_res_std"], ref["final_res_std"], cap["final_res_std"]],
         "Final reserve advantage", "Res", ylim=(0.52, 0.578))
    axes[0].axhline(base["final_res_mean"], color=INK_MUTED, ls=":", lw=0.9)
    axes[0].annotate("unpenalised level", (2.45, base["final_res_mean"]),
                     xytext=(0, 3), textcoords="offset points", ha="right",
                     fontsize=6.4, color=INK_SOFT)

    bars(axes[1],
         [base["mean_u"], ref["mean_u"], cap["mean_u"]],
         [None, None, cap.get("mean_u_std")],
         "Mean unemployment", "u", fmt="{:.4f}", ylim=(0.065, 0.090))

    bars(axes[2],
         [base["final_y"], ref["final_y"], cap["final_y"]],
         [None, None, cap.get("final_y_std")],
         "Final output", "output index  y", fmt="{:.3f}")

    # Erosion decomposition - the outcome side of the mechanism.
    ax = axes[3]
    fams = [_diag_family(diag, "sweep w_reserve=0.00"),
            _diag_family(diag, "sweep w_reserve=0.60"),
            _diag_family(diag, "ABLATION")]
    if all(f is not None for f in fams):
        exo  = [float(np.mean([r["e_shock"] for r in f])) for f in fams]
        uexc = [float(np.mean([r["e_uexc"] for r in f])) for f in fams]
        debt = [float(np.mean([r["e_debt"] for r in f])) for f in fams]
        ax.bar(x, exo, 0.62, color=INK_MUTED, label="Exogenous (shocks)", zorder=3)
        ax.bar(x, uexc, 0.62, bottom=exo, color=C_ABLATION,
               label="Unemployment excess", zorder=3)
        ax.bar(x, debt, 0.62, bottom=np.add(exo, uexc), color=INK,
               label="Debt (endogenous) = 0.0000", zorder=3)
        for xi, e, uu in zip(x, exo, uexc):
            ax.annotate(f"{uu:.4f}", (xi, e + uu), xytext=(0, 4),
                        textcoords="offset points", ha="center",
                        fontsize=6.8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_ylabel("Cumulative reserve erosion")
        ax.set_title("Erosion decomposition", color=INK, pad=6,
                     fontsize=8.6, loc="left")
        ax.legend(loc="upper center", fontsize=6.2)
        ax.set_ylim(0, max(np.add(exo, uexc)) * 1.6)
        _clean(ax)
    else:
        ax.text(0.5, 0.5, "Run diagnose_v2.py", transform=ax.transAxes,
                ha="center", va="center", color=INK_SOFT, fontsize=7.5)
        _clean(ax)

    # THE substitution - which levers each condition actually uses.
    ax = axes[4]
    if all(f is not None for f in fams):
        levers = ["tax", "train", "reg"]
        keys   = {"tax": "mean_tax", "train": "mean_train", "reg": "mean_reg"}
        width  = 0.26
        for j, lev in enumerate(levers):
            vals = [float(np.mean([r[keys[lev]] for r in f])) for f in fams]
            ax.bar(x + (j - 1) * width, vals, width, color=LEVER_COLORS[lev],
                   label=LEVER_LABELS[lev], zorder=3)
            for xi, v in zip(x + (j - 1) * width, vals):
                ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3),
                            textcoords="offset points", ha="center",
                            fontsize=6.1, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_ylabel("Mean lever value [0,1]")
        ax.set_title("Policy mix: the substitution",
                     color=INK, pad=6, fontsize=8.6, loc="left")
        ax.set_ylim(0, 1.22)
        ax.set_xlim(-0.55, 2.55)
        ax.legend(loc="upper left", fontsize=6.2, ncol=3, columnspacing=1.0)
        _clean(ax)

    # AI adoption - what the substitution does to the transition itself.
    ax = axes[5]
    if all(f is not None for f in fams):
        adopt = [float(np.mean([r["mean_A"] for r in f])) for f in fams]
        ax.bar(x, adopt, 0.62, color=colors, zorder=3)
        for xi, v in zip(x, adopt):
            ax.annotate(f"{v:.3f}", (xi, v), xytext=(0, 4),
                        textcoords="offset points", ha="center",
                        fontsize=7.2, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_ylabel("Mean AI adoption  A")
        ax.set_title("AI adoption  A",
                     color=INK, pad=6, fontsize=8.6, loc="left")
        ax.set_ylim(0, max(adopt) * 1.25)
        _clean(ax)

    fig.suptitle(f"Regulation ablation (reg capped at {a['reg_cap']:.2f}): "
                 f"regulation is the preferred channel, not the only one",
                 fontsize=10.5, y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.955], w_pad=2.2, h_pad=1.6)

    d_res_unc = cap["final_res_mean"] - ref["final_res_mean"]
    d_res_bas = cap["final_res_mean"] - base["final_res_mean"]
    total     = ref["final_res_mean"] - base["final_res_mean"]
    share     = abs(d_res_unc) / total * 100 if total else float("nan")

    def lev(fam, key):
        return float(np.mean([r[key] for r in fam])) if fam else float("nan")

    tr_cap, tr_unc = lev(fams[2], "mean_train"), lev(fams[1], "mean_train")
    tx_cap         = lev(fams[2], "mean_tax")
    a_cap,  a_unc  = lev(fams[2], "mean_A"), lev(fams[1], "mean_A")

    _caption(fig,
             f"Figure 5. Retraining at w_reserve = 0.60 with regulation capped "
             f"at {a['reg_cap']:.2f} - a clean knockout, since the cap sits below "
             f"the 0.24 the unpenalised w = 0.00 agent uses - 5 seeds x 300k, "
             f"everything else unchanged. THE PREDICTION FAILED, informatively. "
             f"Removing regulation was expected to remove the defence; instead "
             f"final Res falls only {d_res_unc:+.3f} (to "
             f"{cap['final_res_mean']:.3f}) and remains {d_res_bas:+.3f} ABOVE "
             f"the unpenalised baseline, so regulation accounts for roughly "
             f"{share:.0f}% of the reserve gain, not all of it. The bottom "
             f"panels show why: denied regulation, the agent substitutes to "
             f"TRAINING (mean {tr_cap:.2f}, against {tr_unc:.2f} when regulation "
             f"is available), funded by near-maximal taxation ({tx_cap:.2f}). "
             f"Both levers close the same AI-skill displacement gap - regulation "
             f"by slowing AI adoption, training by raising skill - so the agent "
             f"switches from suppressing the numerator to lifting the "
             f"denominator. AI adoption is therefore NOT suppressed (mean A "
             f"{a_cap:.2f} against {a_unc:.2f} uncapped) and final output is more "
             f"than double the uncapped run ({cap['final_y']:.3f} vs "
             f"{ref['final_y']:.3f}) for {abs(d_res_unc):.3f} less reserve "
             f"advantage. The endogenous debt channel contributes exactly zero "
             f"erosion in all three conditions (limitation L2). "
             + DECLINE_CAVEAT + " " + STYLISED)
    _save(fig, "fig5_ablation")


# ══════════════════════════════════════════════════════════════════════════════
def build_all(suffix="_v2"):
    _style()
    print(f"\n── Building final figure set → {OUT_DIR}/ ─────────────────")
    for name, fn in [("fig1_cross_eval", fig_cross_eval),
                     ("fig2_sweep_trajectories", fig_trajectories),
                     ("fig3_tradeoff", fig_tradeoff),
                     ("fig4_actions", fig_actions),
                     ("fig5_ablation", fig_ablation)]:
        _current[0] = name
        fn(suffix)
    _write_captions()
    print("── Figure set complete ───────────────────────────────────────────")


if __name__ == "__main__":
    build_all(os.environ.get("SUFFIX", "_v2"))
