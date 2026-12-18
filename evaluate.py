"""Evaluate policies on the Stalker vs Zealot env: win rate over N fights, with a record.

Each run writes:
  results/runs/<date>_<policy>/episodes.csv   one row per fight
  results/runs/<date>_<policy>/summary.json   the aggregated numbers
  results/runs/<date>_<policy>/episodes.png   outcome counts, returns, HP left
and appends one line per policy to the permanent record:
  results/evaluations.csv                     every evaluation ever run (keep it in git)
  results/comparison.png                      latest win rate and return of each policy

Run from the project root:
  python evaluate.py --policy attack kite random       # baselines, 100 fights each
  python evaluate.py --model models/ppo_xxx.zip        # a trained MaskablePPO model
  python evaluate.py --plot-only                       # redraw comparison.png from the record
"""

import argparse
import csv
import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger

from baselines.attack_move import attack_move_policy
from baselines.random_policy import random_policy
from baselines.scripted_kite import kite_policy
from envs.sc2_env import SC2Env
from envs.stalker_vs_zealot import ATTACK, make_env
from utils.log_setup import new_log_path, setup_logging

Policy = Callable[[np.ndarray, np.ndarray], int]

BASELINES: dict[str, Policy] = {
    "attack": attack_move_policy,
    "random": random_policy,
    "kite": kite_policy,
}

RESULTS_DIR = Path(__file__).parent / "results"
RECORD_PATH = RESULTS_DIR / "evaluations.csv"

# Observation indices (see get_observation in envs/stalker_vs_zealot.py)
OBS_STALKER_HP, OBS_STALKER_SHIELD, OBS_ZEALOT_HP, OBS_ZEALOT_SHIELD, OBS_WEAPON_COOLDOWN = 0, 1, 2, 3, 4


# ---- Running fights --------------------------------------------------------------------


@dataclass
class EpisodeResult:
    episode: int
    outcome: str  # "win" | "loss" | "timeout"
    length: int  # decisions
    episode_return: float
    stalker_hp_left: float  # HP + shields left at the end, fraction of max (0 = dead)
    zealot_hp_left: float


def run_episodes(env: SC2Env, policy: Policy, n_episodes: int) -> tuple[list[EpisodeResult], dict]:
    """Play n_episodes fights. Returns one result per fight, plus env health diagnostics."""
    episodes: list[EpisodeResult] = []
    diagnostics = {"frame_deltas": {}, "masked_played": 0, "empty_masks": 0, "attacks": 0, "attacks_still_ready": 0}
    steps = 0
    start = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        obs, info = env.reset()
        episode_return, length = 0.0, 0
        while True:
            mask = env.action_masks()
            if not mask.any():
                diagnostics["empty_masks"] += 1  # MaskablePPO would crash: must stay 0
            action = policy(obs, mask)
            if not mask[action]:
                diagnostics["masked_played"] += 1  # must stay 0

            last_loop = info["game_loop"]
            obs, reward, terminated, truncated, info = env.step(action)
            delta = info["game_loop"] - last_loop
            diagnostics["frame_deltas"][delta] = diagnostics["frame_deltas"].get(delta, 0) + 1
            if action == ATTACK and not terminated:
                # Shot-cancel check: a fired shot puts the weapon on cooldown.
                diagnostics["attacks"] += 1
                diagnostics["attacks_still_ready"] += int(obs[OBS_WEAPON_COOLDOWN] == 0)

            episode_return += reward
            length += 1
            steps += 1
            if terminated or truncated:
                break

        # Terminal observation: a dead unit's features are 0.
        stalker_hp_left = (obs[OBS_STALKER_HP] + obs[OBS_STALKER_SHIELD]) / 2  # 80 HP + 80 shields
        zealot_hp_left = (obs[OBS_ZEALOT_HP] * 100 + obs[OBS_ZEALOT_SHIELD] * 50) / 150
        if truncated:
            outcome = "timeout"
        elif stalker_hp_left > 0:
            outcome = "win"
        else:
            outcome = "loss"
        result = EpisodeResult(episode, outcome, length, float(episode_return), float(stalker_hp_left), float(zealot_hp_left))
        episodes.append(result)
        logger.info(
            f"Fight {episode}/{n_episodes}: {outcome}, {length} steps, return {episode_return:+.2f}, "
            f"Stalker HP left {stalker_hp_left:.0%}"
        )

    diagnostics["steps_per_s"] = steps / (time.perf_counter() - start)
    return episodes, diagnostics


# ---- Statistics ------------------------------------------------------------------------


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a win rate. Better than +-1.96*sqrt(p(1-p)/n) near 0% or 100%,
    which is exactly where baselines like attack-move (0%) and kite (~100%) sit."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def summarize(name: str, episodes: list[EpisodeResult], diagnostics: dict, model_path: str) -> dict:
    n = len(episodes)
    outcomes = [e.outcome for e in episodes]
    wins = outcomes.count("win")
    ci_low, ci_high = wilson_interval(wins, n)
    returns = np.array([e.episode_return for e in episodes])
    win_hp = [e.stalker_hp_left for e in episodes if e.outcome == "win"]
    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "policy": name,
        "model": model_path,
        "git_commit": _git_commit(),
        "episodes": n,
        "wins": wins,
        "losses": outcomes.count("loss"),
        "timeouts": outcomes.count("timeout"),
        "win_rate": round(wins / n, 4),
        "win_rate_ci_low": round(ci_low, 4),
        "win_rate_ci_high": round(ci_high, 4),
        "mean_return": round(float(returns.mean()), 4),
        "std_return": round(float(returns.std()), 4),
        "mean_length": round(float(np.mean([e.length for e in episodes])), 1),
        # How clean the wins are: a perfect kite wins with ~100% HP left.
        "mean_hp_left_on_win": round(float(np.mean(win_hp)), 4) if win_hp else None,
        "steps_per_s": round(diagnostics["steps_per_s"], 1),
        "masked_played": diagnostics["masked_played"],
        "empty_masks": diagnostics["empty_masks"],
        "attacks_still_ready": f"{diagnostics['attacks_still_ready']}/{diagnostics['attacks']}",
        "frame_deltas": json.dumps({str(k): v for k, v in sorted(diagnostics["frame_deltas"].items())}),
    }


def _git_commit() -> str:
    """The code version that produced a result, so old records stay interpretable."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        return commit.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---- Saving ----------------------------------------------------------------------------


def save_run(summary: dict, episodes: list[EpisodeResult]) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe_name = summary["policy"].replace(":", "_").replace("/", "_")
    run_dir = RESULTS_DIR / "runs" / f"{stamp}_{safe_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(episodes[0])))
        writer.writeheader()
        writer.writerows(asdict(e) for e in episodes)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_run(summary, episodes, run_dir / "episodes.png")

    # Append to the permanent record (header written on first use).
    summary = {**summary, "run_dir": str(run_dir.relative_to(RESULTS_DIR.parent))}
    new_file = not RECORD_PATH.exists()
    with open(RECORD_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        if new_file:
            writer.writeheader()
        writer.writerow(summary)
    return run_dir


def load_record() -> list[dict]:
    if not RECORD_PATH.exists():
        return []
    with open(RECORD_PATH, newline="") as f:
        return list(csv.DictReader(f))


# ---- Charts (static PNG) ---------------------------------------------------------------
# One hue throughout (identity comes from the axis labels, not from color), recessive grid,
# values in text color, one y-scale per panel.

SERIES = "#257de0"  # blue, categorical slot 1
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def _style_axes(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def plot_run(summary: dict, episodes: list[EpisodeResult], path: Path) -> None:
    """Three panels for one evaluation: outcomes, return distribution, Stalker HP left."""
    import matplotlib

    matplotlib.use("Agg")  # no window: works in WSL without a display
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fig.patch.set_facecolor("white")
    ci = f"[{summary['win_rate_ci_low']:.0%}, {summary['win_rate_ci_high']:.0%}]"
    fig.suptitle(
        f"{summary['policy']}: {summary['win_rate']:.0%} wins over {summary['episodes']} fights (95% CI {ci})",
        color=TEXT,
        fontsize=12,
        x=0.01,
        ha="left",
    )

    ax = axes[0]
    labels = ["win", "loss", "timeout"]
    counts = [summary["wins"], summary["losses"], summary["timeouts"]]
    bars = ax.bar(labels, counts, color=SERIES, width=0.5)
    ax.bar_label(bars, color=TEXT, fontsize=9, padding=2)
    ax.set_title("Outcomes", fontsize=10, loc="left")
    ax.set_ylabel("fights")
    ax.set_ylim(0, max(counts) * 1.15 + 1)

    ax = axes[1]
    ax.hist([e.episode_return for e in episodes], bins=20, color=SERIES, edgecolor="white", linewidth=1)
    ax.axvline(summary["mean_return"], color=TEXT, linewidth=1, linestyle="--")
    ax.text(summary["mean_return"], ax.get_ylim()[1] * 0.95, f" mean {summary['mean_return']:+.2f}", color=TEXT, fontsize=9, va="top")
    ax.set_title("Episode return", fontsize=10, loc="left")
    ax.set_xlabel("return")
    ax.set_ylabel("fights")

    ax = axes[2]
    ax.hist([e.stalker_hp_left * 100 for e in episodes], bins=np.linspace(0, 100, 21), color=SERIES, edgecolor="white", linewidth=1)
    ax.set_title("Stalker HP + shields left at the end", fontsize=10, loc="left")
    ax.set_xlabel("% of max (0 = Stalker died)")
    ax.set_ylabel("fights")

    from matplotlib.ticker import MaxNLocator

    for ax in axes:
        _style_axes(ax)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # fights are whole numbers
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(path: Path = RESULTS_DIR / "comparison.png") -> None:
    """Latest evaluation of each policy: win rate with its 95% CI, and mean return.
    Two separate panels (two different scales), never one chart with two y-axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latest: dict[str, dict] = {}
    for row in load_record():
        latest[row["policy"]] = row  # the record is in time order: last one wins
    if not latest:
        logger.warning("No evaluations recorded yet: nothing to plot")
        return
    rows = sorted(latest.values(), key=lambda r: float(r["win_rate"]))
    names = [f"{r['policy']} (n={r['episodes']})" for r in rows]
    win_rates = np.array([float(r["win_rate"]) for r in rows]) * 100
    lows = np.array([float(r["win_rate_ci_low"]) for r in rows]) * 100
    highs = np.array([float(r["win_rate_ci_high"]) for r in rows]) * 100
    returns = [float(r["mean_return"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * len(rows) + 1.8), sharey=True)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.barh(names, win_rates, color=SERIES, height=0.5)
    ax.errorbar(win_rates, names, xerr=[win_rates - lows, highs - win_rates], fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for y, (rate, high) in enumerate(zip(win_rates, highs)):
        ax.text(high + 1.5, y, f"{rate:.0f}%", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_title("Win rate (bar) and 95% CI (whiskers)", fontsize=10, loc="left")
    ax.set_xlabel("% of fights won")

    ax = axes[1]
    bars = ax.barh(names, returns, color=SERIES, height=0.5)
    ax.bar_label(bars, labels=[f"{r:+.2f}" for r in returns], color=TEXT, fontsize=9, padding=3)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    span = max(abs(min(returns)), abs(max(returns)), 0.1) * 1.3
    ax.set_xlim(-span, span)
    ax.set_title("Mean episode return", fontsize=10, loc="left")
    ax.set_xlabel("return")

    for ax in axes:
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.suptitle("Stalker vs Zealot: latest evaluation of each policy", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info(f"Comparison chart: {path}")


# ---- Entry point -----------------------------------------------------------------------


def load_model_policy(model_path: str) -> Policy:
    """Wrap a trained MaskablePPO model as a policy(obs, mask) -> action."""
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load(model_path, device="cpu")

    def policy(obs: np.ndarray, mask: np.ndarray) -> int:
        # deterministic=True: evaluate the policy's best guess, not its exploration noise.
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", nargs="*", default=[], choices=list(BASELINES), help="baselines to evaluate")
    parser.add_argument("--model", nargs="*", default=[], help="MaskablePPO .zip files to evaluate")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--plot-only", action="store_true", help="only redraw results/comparison.png")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    if args.plot_only:
        plot_comparison()
        return
    if not args.policy and not args.model:
        parser.error("give at least one --policy or --model")

    to_evaluate: list[tuple[str, Policy, str]] = [(name, BASELINES[name], "") for name in args.policy]
    to_evaluate += [(f"ppo:{Path(m).stem}", load_model_policy(m), m) for m in args.model]

    log_path = new_log_path("evaluate")
    setup_logging(log_path)
    env = make_env(log_path)  # one SC2 game for all the policies
    try:
        for name, policy, model_path in to_evaluate:
            logger.info(f"===== Evaluating {name} over {args.episodes} fights =====")
            episodes, diagnostics = run_episodes(env, policy, args.episodes)
            summary = summarize(name, episodes, diagnostics, model_path)
            run_dir = save_run(summary, episodes)
            logger.info(
                f"{name}: {summary['win_rate']:.0%} wins "
                f"(95% CI {summary['win_rate_ci_low']:.0%}-{summary['win_rate_ci_high']:.0%}), "
                f"mean return {summary['mean_return']:+.2f}, saved to {run_dir}"
            )
            if summary["masked_played"] or summary["empty_masks"]:
                logger.warning(f"{name}: masked actions played or empty masks: check the mask")
    finally:
        env.close()
    plot_comparison()


if __name__ == "__main__":
    main()
