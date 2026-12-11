"""Thesis chapter 3, the Atari figure (figures/atari_ppo_sac_long.png): the learning curves of the runs of
scripts/replication/atari.sh, finished or still running.

One row per algorithm and one column per game; the rows of a game share their score axis. In each panel the pure-RL
runs and the reward-learning (RLHF) runs of that case, one thin line per seed and their mean thick. The score is
rollout/ep_info_true_rew_mean, the true game score of the training games (the other reward columns count clipped
rewards per life). A tick across the RLHF mean line marks each round of the reward model (new queries, then training
on all pairs so far; from rm_train.csv: the same steps for every seed). Every seed's last score and how far it has got
are printed, with the published score it can be compared with. A restarted run appends to its csv files: only the rows
of its last start are drawn.
Run from the repo root: python3 scripts/replication/plot_atari.py
  A test group beside a panel's runs, in its own colour and with its own legend name:
  python3 scripts/replication/plot_atari.py --extra PPO:Breakout:my_test:"test: 25-step clips" --out atari_test.png
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Random-policy scores as listed in Christodoulou (2019), Table 3
GAMES = {"Pong": -20.4, "MsPacman": 235.2, "Breakout": 0.9}
# Published scores without sticky actions: PPO after 10 million steps (40M frames) in Schulman et al. (2017), Table 6;
# SAC after 5 million steps in CleanRL's benchmark of sac_atari.py (it has no MsPacman run)
PUBLISHED = {
    "PPO": ("PPO paper, 10M steps,\nno sticky actions", {"Pong": 20.7, "MsPacman": 2096.5, "Breakout": 274.8}),
    "SAC": ("CleanRL, 5M steps,\nno sticky actions", {"Pong": 19.24, "Breakout": 343.66}),
}
# The groups of the thesis runs, as in scripts/replication/atari.sh: pure RL per algorithm, and reward learning per
# case (thesis_case there)
PURE_GROUPS = {"PPO": "AtariPureRL_long_orth", "SAC": "AtariPureRL_long"}
RLHF_GROUPS = {("PPO", "Pong"): "AtariRLHF_long_v2",
               ("PPO", "MsPacman"): "AtariRLHF_long_v2_reg",
               ("PPO", "Breakout"): "AtariRLHF_long_v2_norm3_coef05_cap8000",
               ("SAC", "Pong"): "AtariRLHF_long_v2",
               ("SAC", "MsPacman"): "AtariRLHF_long_v2_cap8000",
               ("SAC", "Breakout"): "AtariRLHF_long_v2_cap8000"}
SURFACE, TEXT, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
PURE_RL, RLHF = "#2a78d6", "#eb6834"
EXTRA = ["#008300", "#1baf7a", "#4a3aa7", "#eda100", "#e87ba4"]  # one per --extra group


def last_attempt(path):
    # A restarted run appends to its csv: keep the rows of the last start
    rows = pd.read_csv(path)
    steps = rows["time/total_timesteps"].values
    starts = [i for i in range(len(steps)) if i == 0 or steps[i] <= steps[i - 1]]
    return rows.iloc[starts[-1]:]


def reward_model_rounds(run_dir):
    """The steps (millions) at which a run's reward model was trained: one per round of the synthetic teacher. None for
    a run without a reward model."""
    path = f"{run_dir}/rm_train.csv"
    if not os.path.exists(path):
        return None
    steps = pd.read_csv(path, usecols=["time/total_timesteps"])["time/total_timesteps"].values
    if len(steps) == 0:
        return None
    steps = steps[np.r_[True, steps[1:] != steps[:-1]]]  # (a row per epoch: one step per round)
    restarts = np.flatnonzero(steps[1:] < steps[:-1])  # as `last_attempt`
    return steps[restarts[-1] + 1 if len(restarts) else 0:] / 1e6


def draw_runs(ax, run_dir, seeds, color, game, millions, prefix="", started_only=False, smoothing=1):
    """One thin line per seed of the runs in run_dir and their mean thick, with a tick across the mean at each round
    of the reward model (the rounds are at the same steps for every seed). Returns each seed's status line (with started_only, not those of the seeds without a
    run) and the last scores of the finished seeds."""
    curves, status, finals, all_rounds = [], [], [], []
    for seed in seeds:
        path = f"{run_dir}/{seed}/rollout.csv"
        if not os.path.exists(path):
            if not started_only:
                status.append(f"{prefix}seed {seed}: not started")
            continue
        rows = last_attempt(path)
        rows = rows[rows["rollout/ep_info_len_mean"] > 0]  # (from the first finished game on)
        if len(rows) == 0:
            status.append(f"{prefix}seed {seed}: no finished game yet")
            continue
        steps = rows["time/total_timesteps"].values / 1e6
        raw = rows["rollout/ep_info_true_rew_mean"]
        # A centred moving average over `smoothing` rollouts, as in plot_reward.py (the status keeps the logged score)
        score = raw.rolling(smoothing, min_periods=1, center=True).mean().values if smoothing > 1 else raw.values
        raw = raw.values
        ax.plot(steps, score, color=color, linewidth=1.6, alpha=0.4)
        rounds = reward_model_rounds(f"{run_dir}/{seed}")
        if rounds is not None:
            all_rounds.append(rounds)
        curves.append(pd.Series(score, index=steps))
        finished = steps[-1] >= millions
        if finished:
            finals.append(raw[-1])
        last = f"{raw[-1]:.0f}" if game == "MsPacman" else f"{raw[-1]:.1f}"
        reached = f"at {steps[-1]:.2f}M" + ("" if started_only else " steps")  # (short, after a group's name)
        status.append(f"{prefix}seed {seed}: {last} " + ("(finished)" if finished else reached))
    if not curves:
        return status, finals
    mean = curves[0]  # (a single seed is its own mean)
    if len(curves) > 1:
        # The mean over the steps that every started seed has reached
        mean = pd.concat(curves, axis=1).sort_index().interpolate(limit_area="inside")
        mean = mean.mean(axis=1, skipna=False).dropna()
    ax.plot(mean.index, mean.values, color=color, linewidth=3)
    if all_rounds:
        # The rounds of the seed that is furthest, as far as the mean goes (above the lines; a round before the
        # first finished game stands at the line's start)
        rounds = max(all_rounds, key=len)
        rounds = rounds[rounds <= mean.index[-1]]
        ax.plot(rounds, np.interp(rounds, mean.index, mean.values), linestyle="none", marker="|", markersize=16,
                markeredgewidth=2.4, color=color, zorder=4)
    return status, finals


# The moving-average window of each game's curves, in rollouts (of 1,024 steps), as in plot_reward.py
SMOOTHING_WINDOW = {"Pong": 50, "MsPacman": 100, "Breakout": 100}
# The lowest score of a game where it is not 0, the start of its score axis: the lowest of the 43,940 MsPacman games
# of the pure-RL runs (one game; she eats dots as soon as she moves). Pong's is -21 and Breakout's 0 (5% of its games).
LOWEST_SCORE = {"MsPacman": 70}
TEXT_SIZE, TICK_SIZE = 18, 14  # points: every text of the figure, and the numbers on the axes


def plot(base_path, algos, seeds, total_steps, out, smoothing=None, extras=()):
    plt.rcParams.update({"font.size": TEXT_SIZE, "axes.labelsize": TEXT_SIZE, "xtick.labelsize": TICK_SIZE,
                         "ytick.labelsize": TICK_SIZE, "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
                         "text.color": TEXT,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(len(algos), len(GAMES), figsize=(16, 3.9 * len(algos) + 1.0), facecolor=SURFACE,
                             sharey="col", squeeze=False)
    millions = total_steps / 1e6
    rlhf_drawn = False
    extra_colours = {extra: EXTRA[i % len(EXTRA)] for i, extra in enumerate(extras)}
    for row, algo in zip(axes, algos):
        source, published = PUBLISHED[algo]
        for ax, (game, random_score) in zip(row, GAMES.items()):
            window = smoothing or SMOOTHING_WINDOW[game]
            game_dir = f"{base_path}/ALE-{game}-v5/{algo}/NoModel"
            pure_group = PURE_GROUPS[algo]
            status, finals = draw_runs(ax, f"{game_dir}/{pure_group}", seeds, PURE_RL, game, millions,
                                       smoothing=window)
            if finals:
                print(f"{algo} {game}, {pure_group}: final score {np.mean(finals):.1f} +- {np.std(finals):.1f} "
                      f"({len(finals)} finished seeds; random {random_score})")
            # The case's reward-learning runs, then the test groups asked for in this panel
            groups = [(RLHF_GROUPS[(algo, game)], RLHF)]
            groups += [(extra[2], extra_colours[extra]) for extra in extras if extra[:2] == (algo, game)]
            rlhf_status = []
            for rlhf_group, color in groups:
                if not os.path.isdir(f"{game_dir}/{rlhf_group}"):
                    continue  # (a panel without a reward-learning run yet shows its pure-RL runs)
                rlhf_drawn = True
                group_status, finals = draw_runs(ax, f"{game_dir}/{rlhf_group}", seeds, color, game, millions,
                                                 prefix=f"{rlhf_group}, ", started_only=True, smoothing=window)
                rlhf_status += group_status
                if finals:
                    print(f"{algo} {game}, {rlhf_group}: final score {np.mean(finals):.1f} +- {np.std(finals):.1f} "
                          f"({len(finals)} finished seeds)")
            print("\n".join(f"  {algo} {game}, {line}" for line in rlhf_status + status))
            ax.axhline(random_score, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)))
            ax.annotate("random play", (millions, random_score), xytext=(0, 5), textcoords="offset points",
                        ha="right", fontsize=TEXT_SIZE, color=MUTED)
            ax.set_facecolor(SURFACE)
            if game in published:
                print(f"  {algo} {game}, published ({source.replace(chr(10), ' ')}): {published[game]:.1f}")
            # The game above its column, the algorithm to the right of its row
            if ax in axes[0]:
                ax.set_title(game, fontsize=TEXT_SIZE, fontweight="bold", color=TEXT, pad=8)
            if ax is row[-1]:
                ax.annotate(algo, (1.03, 0.5), xycoords="axes fraction", rotation=270, ha="left", va="center",
                            fontsize=TEXT_SIZE, fontweight="bold", color=TEXT)
            ax.set_xlim(0, millions * 1.01)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set_color(TEXT)
                ax.spines[side].set_linewidth(1.2)
            ax.tick_params(length=4, width=1.2, color=TEXT, labelleft=True)
            if game == "Pong":
                # The whole range of the game's score: the best is +21
                ax.set_ylim(-22, 22)
                ax.set_yticks([-21, -10, 0, 10, 21])
    xlabel = fig.supxlabel("Training steps (millions)", fontsize=TEXT_SIZE, color=MUTED)  # one for all columns
    for ax, game in zip(axes[-1], GAMES):
        if game == "Pong":
            continue
        # The score axis from the game's lowest score to above the highest line of either row (set once every row
        # is drawn: the rows of a game share their axis, and a limit set earlier would freeze its top at one row's)
        low = LOWEST_SCORE.get(game, 0)
        top = max(line.get_ydata().max() for axis in axes[:, list(GAMES).index(game)] for line in axis.get_lines()
                  if len(line.get_ydata()) and line.get_linestyle() == "-")
        ax.set_ylim(low, top + 0.05 * (top - low))
        if game in LOWEST_SCORE:
            # (the lowest score in place of the ticks at and next to it)
            low, top = ax.get_ylim()
            ticks = [tick for tick in ax.get_yticks() if low + 0.06 * (top - low) < tick <= top]
            ax.set_yticks([low] + ticks)
            ax.set_ylim(low, top)
    fig.supylabel("Game score (mean of recent games)", fontsize=TEXT_SIZE, color=MUTED)  # one for all rows
    if rlhf_drawn:
        # The kinds of run, under the panels
        entries = [("Pure RL", PURE_RL), ("RLHF (synthetic teacher)", RLHF)]
        entries += [(extra[3], extra_colours[extra]) for extra in extras]
        handles = [Line2D([], [], color=color, linewidth=3) for _, color in entries]
        labels = [label for label, _ in entries]
        handles.append(Line2D([], [], linestyle="none", marker="|", markersize=16, markeredgewidth=2.4, color=MUTED))
        labels.append("Reward model update round")
        fig.legend(handles=handles, labels=labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   ncol=len(labels) if len(labels) < 5 else 3, frameon=False, fontsize=TEXT_SIZE, labelcolor=TEXT,
                   handlelength=1.6, columnspacing=2.4 if len(labels) < 4 else 1.4, borderpad=0.2)
        legend_rows = 1 if len(labels) < 5 else (len(labels) + 2) // 3
    else:
        legend_rows = 0
    # (no title: one thin line per seed, their mean thick; 0.5 inches per legend row)
    legend_height = 0.5 * legend_rows / fig.get_figheight()
    fig.tight_layout(rect=(0, legend_height, 1, 1), h_pad=1.2, w_pad=1.5)
    xlabel.set_y(legend_height + 0.01)  # (above the legend: the layout leaves its room there)
    # The same white space between all columns: the layout gives every column the room of the widest tick numbers.
    # Panels of one width, each to the right of its own tick numbers, the smallest gap of the layout between them.
    fig.canvas.draw()
    renderer, width = fig.canvas.get_renderer(), fig.get_figwidth() * fig.dpi
    boxes = [[ax.get_position() for ax in row] for row in axes]
    ticks = [max(box.x0 - ax.get_tightbbox(renderer).x0 / width for ax, box in zip(column, column_boxes))
             for column, column_boxes in zip(axes.T, zip(*boxes))]  # per column, the room left of its panels
    gap = min(boxes[0][c].x0 - ticks[c] - boxes[0][c - 1].x1 for c in range(1, len(ticks))) if len(ticks) > 1 else 0
    start, end = boxes[0][0].x0 - ticks[0], boxes[0][-1].x1
    panel = (end - start - sum(ticks) - gap * (len(ticks) - 1)) / len(ticks)
    for row, row_boxes in zip(axes, boxes):
        left = start
        for ax, box, tick in zip(row, row_boxes, ticks):
            ax.set_position([left + tick, box.y0, panel, box.height])
            left += tick + panel + gap
    os.makedirs("figures", exist_ok=True)
    fig.savefig(os.path.join("figures", out), dpi=160, facecolor=SURFACE)
    print(f"saved figures/{out}")




def parse_extra(text):
    parts = text.split(":", 3)
    if len(parts) < 3 or parts[0] not in PUBLISHED or parts[1] not in GAMES:
        raise argparse.ArgumentTypeError(f"'{text}' is not ALGO:GAME:GROUP[:LABEL] (e.g. PPO:Breakout:my_test)")
    return parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else f"test: {parts[2]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the game scores of the thesis's Atari runs "
                                                 "(logs/ALE-<game>-v5/<algo>/NoModel/<group>/<seed>)")
    parser.add_argument("--base_path", default="logs")
    parser.add_argument("--algos", nargs="+", default=["PPO", "SAC"], choices=list(PUBLISHED), help="One row each")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--total_steps", type=int, default=5_000_000, help="TOTAL_STEPS of the runs (the x axis)")
    parser.add_argument("--smoothing", type=int, default=None,
                        help="Moving-average window of the curves, in rollouts (default: the game's, "
                             "SMOOTHING_WINDOW; 1: none)")
    parser.add_argument("--extra", nargs="+", type=parse_extra, default=[], metavar="ALGO:GAME:GROUP[:LABEL]",
                        help="Another reward-learning group to draw in one panel, e.g. the GROUP_NAME of a test "
                             "(with --out, so that the thesis figure stays as it is)")
    parser.add_argument("--out", default="atari_ppo_sac_long.png", help="Figure file name (saved in figures/)")
    args = parser.parse_args()
    plot(args.base_path, args.algos, args.seeds, args.total_steps, args.out, args.smoothing, tuple(args.extra))
