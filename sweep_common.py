"""
sweep_common.py
--------------------------------------------------------------------
Shared evaluation machinery for the w_reserve sweep (train_sweep.py) and the
regulation ablation (train_ablation_reg.py).

Why this module exists
----------------------
The ablation needs *exactly* the same rollout accounting as the sweep, or the
capped and uncapped rows are not comparable. WORK_LOG §5.2 records what happens
when a block of logic is copy-pasted between experiment scripts: the original
moves and the copy does not. So the rollout lives here once, and both scripts
import it. This module holds NO calibration constants - weights come from
gym_env.DEFAULT_REWARD_WEIGHTS and θ from ai_transition_env.Params().

Growth accounting (added Step 6)
--------------------------------
rollout() now also returns mean_g (mean quarterly output growth), final_y and
mean_y. Under Calibration B the reserve defence is bought with regulation, and
regulation's price is paid in growth (g_next = productivity − 0.03·tax −
0.02·reg − 0.06·shock, plus the indirect route reg → A ↓ → productivity ↓).
Without these columns the sweep table shows only the benefit side of the
trade-off. See WORK_LOG §6.
"""

import numpy as np

from ai_transition_env import Params
from gym_env import DEFAULT_REWARD_WEIGHTS, GovernmentGymEnv

HORIZON = 80
# Taken from the live Params so it can never drift out of sync with the
# environment it is being compared against.
THETA = Params().theta


def make_weights(w_reserve):
    """Reward weights for a given w_reserve.

    Derived from gym_env.DEFAULT_REWARD_WEIGHTS rather than restated literally.
    An earlier version hardcoded the full dict including w_policy_cost=0.3 - a
    Calibration-A value - which would have run the whole sweep on the old
    calibration. Sourcing the dict from gym_env means no calibration constant
    is duplicated here.
    """
    return dict(DEFAULT_REWARD_WEIGHTS, w_reserve=float(w_reserve))


def policy_fn_from_model(model):
    def fn(obs):
        action, _ = model.predict(obs, deterministic=True)
        return action
    return fn


def rollout(policy_fn, scenario, seed, n_episodes, weights,
            record_traj=False, record_actions=False, env_factory=None):
    """
    Roll out policy for n_episodes.

    env_factory(scenario, horizon, seed, weights) -> gym env. Defaults to the
    plain GovernmentGymEnv; the ablation passes a factory that builds the
    regulation-capped variant, so the capped policy is *evaluated* under the
    same cap it was trained under.

    Returns dict with per-episode arrays:
      rewards          episode reward (training weights, including pen_res)
      rewards_ex_res   reward with pen_res subtracted out (Pareto comparison)
      final_res        Res at the last recorded step
      mean_u           mean unemployment over episode
      final_d          d/GDP at the last recorded step
      mean_spend       mean (train+transfer) over episode
      mean_g           mean quarterly output growth over episode
      final_y          output index at the last recorded step
      mean_y           mean output index over episode
      tip_quarter      first quarter Res < THETA (nan if never)
      traj             trajectory dict for episode-0 (if record_traj)
      actions          action dict for episode-0 (if record_actions)
    """
    if env_factory is None:
        def env_factory(scenario, horizon, seed, weights):
            return GovernmentGymEnv(scenario=scenario, horizon=horizon,
                                    seed=seed, reward_weights=weights)

    env   = env_factory(scenario, HORIZON, seed, weights)
    w_res = float(weights.get("w_reserve", 0.0))

    rewards, rewards_ex, final_res_l, mean_u_l = [], [], [], []
    final_d_l, mean_spend_l, tip_l = [], [], []
    mean_g_l, final_y_l, mean_y_l = [], [], []
    traj_ep0 = None
    acts_ep0 = None

    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_r = 0.0
        ep_res_pen = 0.0

        u_ep, res_ep, d_ep, spend_ep = [], [], [], []
        g_ep, r_ep, y_ep = [], [], []
        tax_ep, train_ep, transfer_ep, reg_ep = [], [], [], []

        while True:
            s = env.core.s

            # Record pre-step state (consistent with Steps 1-2B trajectory convention)
            u_ep.append(s.u)
            res_ep.append(s.Res)
            d_ep.append(s.d)
            g_ep.append(s.g)
            y_ep.append(s.y)
            ep_res_pen += w_res * (1.0 - s.Res)

            if ep == 0:
                r_ep.append(s.r)

            action = policy_fn(obs)
            train_v    = float(action[1])
            transfer_v = float(action[2])
            spend_ep.append(train_v + transfer_v)

            if ep == 0 and record_actions:
                tax_ep.append(float(action[0]))
                train_ep.append(train_v)
                transfer_ep.append(transfer_v)
                reg_ep.append(float(action[3]))

            obs, r, terminated, truncated, _ = env.step(action)
            ep_r += r

            if terminated or truncated:
                break

        rewards.append(ep_r)
        rewards_ex.append(ep_r + ep_res_pen)   # remove the Res penalty contribution
        final_res_l.append(res_ep[-1])
        mean_u_l.append(float(np.mean(u_ep)))
        final_d_l.append(d_ep[-1])
        mean_spend_l.append(float(np.mean(spend_ep)))
        mean_g_l.append(float(np.mean(g_ep)))
        final_y_l.append(y_ep[-1])
        mean_y_l.append(float(np.mean(y_ep)))

        tip = next((q for q, rv in enumerate(res_ep) if rv < THETA), None)
        tip_l.append(float(tip) if tip is not None else np.nan)

        if ep == 0:
            if record_traj:
                traj_ep0 = {"u": u_ep, "Res": res_ep, "d": d_ep,
                            "g": g_ep, "r": r_ep, "y": y_ep}
            if record_actions:
                acts_ep0 = {"tax": tax_ep, "train": train_ep,
                            "transfer": transfer_ep, "reg": reg_ep}

    return {
        "rewards":        np.array(rewards),
        "rewards_ex_res": np.array(rewards_ex),
        "final_res":      np.array(final_res_l),
        "mean_u":         np.array(mean_u_l),
        "final_d":        np.array(final_d_l),
        "mean_spend":     np.array(mean_spend_l),
        "mean_g":         np.array(mean_g_l),
        "final_y":        np.array(final_y_l),
        "mean_y":         np.array(mean_y_l),
        "tip_quarter":    np.array(tip_l),
        "traj":           traj_ep0,
        "actions":        acts_ep0,
    }


def agg_seeds(per_seed_list):
    """(mean, std) of a list of per-seed scalar means."""
    arr = np.array(per_seed_list)
    return float(arr.mean()), float(arr.std())


def tip_str(tip_arr):
    """Human-readable tipping quarter from array of per-seed nanmean values."""
    finite = [v for v in tip_arr if not np.isnan(v)]
    if not finite:
        return "Never"
    return f"Q{int(round(float(np.mean(finite))))}"


# ── Reward-hacking detector (recalibrated for w_policy_cost = 0.02) ────────────
# The Calibration-A detector flagged `mean spend < 0.10` and `mean train < 0.05`.
# Both fired on all four sweep weights under Calibration B, and all four were
# false positives (WORK_LOG §5.6 item 7):
#
#   * `spend < 0.10` assumed a world where any spending was suspicious. Under
#     Calibration B transfers are structurally dominated by the ENVIRONMENT's
#     participation mechanism (L1: part = clip(0.7 − 0.5·transfer, 0, 1)), so
#     mean spend is bounded above by `train` alone and a low value carries no
#     information about the reward.
#   * `train < 0.05` was calibrated at w_policy_cost = 0.30, where training was
#     a strictly dominated corner solution. At 0.02 the reward-optimal CONSTANT
#     policy trains at ≈0.2, so a low learned value is a substantive finding
#     about state-dependent training - not a degenerate policy. It is now
#     reported as a statistic, not raised as a flag.
#
# What replaces them are three patterns that would genuinely indicate the agent
# scoring well for the wrong reason at this calibration.
TAX_EXTRACTION_THRESHOLD = 0.90   # tax → debt ↓ → r ↓ → pen_r ↓ is a real hack route
NONRESPONSIVE_STD        = 0.02   # per-lever within-episode std below this = open-loop
BOUND_SATURATION         = 0.95   # descriptive only, NOT a warning


def hacking_report(acts, ref=None, outcome=None):
    """Detector for degenerate/reward-hacking policies, calibrated for
    w_policy_cost = 0.02.

    acts     : dict of per-quarter action lists (tax, train, transfer, reg)
    ref      : dict with 'reward_ex_res', 'mean_u', 'final_res' for the
               unpenalised w=0.00 reference row (None to skip flag 3)
    outcome  : same keys, for the row being tested

    Returns (flags, notes, stats). `flags` are warnings; `notes` are neutral
    descriptive statements that must NOT be rendered as warnings.
    """
    stats = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
             for k, v in acts.items()}
    flags, notes = [], []

    # 1. Tax extraction - maximal taxation to suppress debt and borrowing cost.
    if stats["tax"]["mean"] > TAX_EXTRACTION_THRESHOLD:
        flags.append(f"TAX EXTRACTION: mean tax={stats['tax']['mean']:.3f}")

    # 2. Non-responsive (open-loop) policy - ignores the state entirely.
    if all(stats[k]["std"] < NONRESPONSIVE_STD for k in acts):
        flags.append(
            "NON-RESPONSIVE: all levers std < "
            f"{NONRESPONSIVE_STD} (open-loop policy, no state feedback)")

    # 3. Objective divergence - scores better on the non-Res reward while BOTH
    #    real outcomes get worse. This is what reward hacking would look like
    #    here, and it is the check the old thresholds were a poor proxy for.
    if ref is not None and outcome is not None:
        if (outcome["reward_ex_res"] > ref["reward_ex_res"]
                and outcome["mean_u"] > ref["mean_u"]
                and outcome["final_res"] < ref["final_res"]):
            flags.append(
                "OBJECTIVE DIVERGENCE: reward-ex-Res improves vs w=0.00 while "
                "both mean u and final Res worsen")

    # Descriptive notes (never warnings).
    for k, v in stats.items():
        if v["mean"] > BOUND_SATURATION:
            notes.append(f"{k} at upper bound (mean {v['mean']:.3f})")
    notes.append(f"mean train={stats['train']['mean']:.3f}, "
                 f"transfer={stats['transfer']['mean']:.3f} "
                 f"(transfer≈0 is the dominated-instrument mechanism, L1)")

    return flags, notes, stats
