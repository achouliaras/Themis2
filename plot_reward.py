import math
import os
from typing import List, Dict, Optional, Tuple
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

LABELS = {"NoModel": "PPO",
          "AEGIS_A_group": "RM A",
          "AEGIS_B_group": "RM B",
          "AEGIS_C_group": "RM Control",
          "AEGIS_C_group_own_mem": "RM own memories (old)",
          "AEGIS_C_group_policy_kl": "RM policy init + KL (old)",
          "AEGIS_Pure_RL": "RL Oracle",
          "AEGIS_Pure_RL_single_run": "RL Oracle (single run)",
          "AEGIS_Int_only": "Intrinsic only",
          "AEGIS_C_rm_control": "RM Control",
          "AEGIS_C_rm_own_mem": "RM own memories",
          "AEGIS_C_rm_policy": "RM policy init",
          "AEGIS_C_rm_policy_kl": "RM policy init + KL",
          "AEGIS_C_rm_policy_kl2": "RM policy init + KL×2",
          "AEGIS_test": "RM_0.01",
          "AEGIS_Ext_Int_decay": "Ext-Int_decay",
          "AEGIS_Ext_only": "Ext-Only",
          }

MODES = {
         "test": "Test",
         "XAI_EVAL": "XAI Eval",
         }

# Custom colors and markers for each algo
COLORS = {"NoModel": "black",
          "AEGIS_Pure_RL": "black",
          "AEGIS_A_group": "red",
          "AEGIS_B_group": "green",
          "AEGIS_C_group": "blue",
          "AEGIS_C_group_own_mem": "purple",
          "AEGIS_C_group_policy_kl": "orange",
          "AEGIS_Pure_RL_single_run": "gray",
          "AEGIS_Int_only": "green",
          "AEGIS_C_rm_control": "blue",
          "AEGIS_C_rm_own_mem": "purple",
          "AEGIS_C_rm_policy": "brown",
          "AEGIS_C_rm_policy_kl": "orange",
          "AEGIS_C_rm_policy_kl2": "red",
          "AEGIS_Ext_Int_decay": "red",
          "AEGIS_test": "blue",
          "AEGIS_Ext_only": "green",
          }

MARKERS = {"NoModel": "o",
           "AEGIS_Pure_RL": "o",
           "AEGIS_A_group": "s",
           "AEGIS_B_group": "^",
           "AEGIS_C_group": "X",
           "AEGIS_C_group_own_mem": "P",
           "AEGIS_C_group_policy_kl": "v",
           "AEGIS_Pure_RL_single_run": "o",
           "AEGIS_Int_only": "D",
           "AEGIS_C_rm_control": "X",
           "AEGIS_C_rm_own_mem": "P",
           "AEGIS_C_rm_policy": "s",
           "AEGIS_C_rm_policy_kl": "v",
           "AEGIS_C_rm_policy_kl2": "^",
           "AEGIS_Ext_Int_decay": "o",
           "AEGIS_test": "s",
           "AEGIS_Ext_only": "D",
           }

# Dict for nicer env titles
ENV_TITLES = {
    "MiniGrid-BlockedUnlockPickup-v0": "BlockedUnlockPickup",
    "MiniGrid-RedBlueDoors-8x8-v0": "RedBlueDoors",
    "MiniGrid-LavaGapS7-v0": "LavaGapS7",
    "MiniGrid-DoorKey-16x16-v0": "DoorKey-16x16",
    "MiniGrid-DoorKey-8x8-v0": "DoorKey-8x8",
    "MiniGrid-MultiRoom-N4-S5-v0": "MultiRoom-N4-S5",
    "MiniGrid-MultiRoom-N6-v0": "MultiRoom-N6",
    "MiniGrid-FourRooms-v0": "FourRooms",
    "MiniGrid-KeyCorridorS4R3-v0": "KeyCorridor-S4R3",
    "MiniGrid-KeyCorridorS6R3-v0": "KeyCorridor-S6R3",
    "MiniGrid-ObstructedMaze-Full-V3-v0": "ObstructedMazeFull",
}

SMOOTHING_WINDOW = {
    "MiniGrid-BlockedUnlockPickup-v0": 10,
    "MiniGrid-RedBlueDoors-8x8-v0": 25,
    "MiniGrid-LavaGapS7-v0": 25,
    "MiniGrid-DoorKey-8x8-v0": 25,
    "MiniGrid-DoorKey-16x16-v0": 25,
    "MiniGrid-FourRooms-v0": 25,
    "MiniGrid-MultiRoom-N4-S5-v0": 25,
    "MiniGrid-MultiRoom-N6-v0": 25,
    "MiniGrid-KeyCorridorS4R3-v0": 50,
    "MiniGrid-KeyCorridorS6R3-v0": 100,
    "MiniGrid-ObstructedMaze-Full-V3-v0": 100,
    "ninja": 100,
    "climber": 200,
    "jumper": 200,
}

def plot_all_envs_modes(
    envs: List[str],
    modes: List[str],
    algos: List[str],
    data_to_plot: str = "rollout/ep_rew_mean",
    base_path: str = "logs",
    rl_algo: str = "PPO",
    out_file_name: str = "all_envs_modes.png",
    n_seeds: int = 10,
    seeds: Optional[List[int]] = None,
    partial: bool = False,
    legend_ncol: int = 2,
    figsize: Tuple[int, int] = (15, 10),
    save_kwargs: Optional[dict] = None,
):
    """
    Create a subplot grid with rows=modes and cols=envs.
    Each subplot shows algo comparison for (env, mode).
    With `partial`, runs still in progress are shown as far as they got: each step is aggregated over the seeds that
    reached it (otherwise all seeds of a group are cut to the shortest one).
    """
    if save_kwargs is None:
        save_kwargs = {}

    n_rows = len(modes)
    n_cols = len(envs)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=False, sharey=False)
    if n_rows == 1:  # keep axes iterable
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]

    for i, mode in enumerate(modes):
        if n_rows == 4:
            y_pos = 1 - 0.125 - 0.925*i / n_rows  # row center in figure coords
        else:
            y_pos = 1 - 0.235 - 0.925*i / n_rows  # row center in figure coords
        # fig.text(0.01, y_pos, MODES[mode], va="center", ha="center",
        #      rotation=90, fontsize=16, fontweight="bold")
        for j, env in enumerate(envs):
            ax = axes[i][j]

            # ---- copy your existing data loading/averaging logic ----
            averaged: Dict[str, pd.DataFrame] = {}
            required_cols = {"time/total_timesteps", data_to_plot}

            pretrain_end_steps = set()
            rm_update_steps = set()
            
            for algo in algos:
                seed_dfs = []
                seed_progress = []
                for seed in (seeds if seeds is not None else range(n_seeds)):
                    csv_path = os.path.join(base_path, env, rl_algo, algo, mode, str(seed), "rollout.csv")
                    if not os.path.exists(csv_path):
                        print(f"Warning: Missing rollout.csv for {env}-{mode}-{algo}-seed{seed} at {csv_path}")
                        continue
                    try:
                        df = pd.read_csv(csv_path)
                    except Exception:
                        print(f"Warning: Failed to read rollout data from {csv_path} for {env}-{mode}-{algo}-seed{seed}")
                        continue
                        
                    if not required_cols.issubset(df.columns):
                        print(f"Warning: Missing required columns in {csv_path} for {env}-{mode}-{algo}-seed{seed}. Required: {required_cols}, Found: {set(df.columns)}")
                        continue
                    if "rollout/ext_rew_coef" in df.columns:
                        mask = df["rollout/ext_rew_coef"] == 0
                        # In progress plots, a run still pretraining does not show where pretraining ends
                        if mask.any() and not (partial and mask.all()):
                            # Grab the first timestep where the mask is True
                            pretrain_end_steps.add(df.loc[mask, "time/total_timesteps"].iloc[-1])

                    rm_csv_path = os.path.join(base_path, env, rl_algo, algo, mode, str(seed), "rm_train.csv")
                    if os.path.exists(rm_csv_path):
                        try:
                            rm_df = pd.read_csv(rm_csv_path)
                            if "time/total_timesteps" in rm_df.columns:
                                rm_update_steps.update(rm_df["time/total_timesteps"].unique())
                        except Exception:
                            print(f"Warning: Failed to read RM updates from {rm_csv_path} for {env}-{mode}-{algo}-seed{seed}")
                            pass

                    df = df[["time/total_timesteps", data_to_plot]]
                    seed_dfs.append(df)
                    seed_progress.append(f"{seed}: {int(df['time/total_timesteps'].max()):_}")

                if not seed_dfs:
                    continue
                if partial:
                    print(f"{env}-{mode}-{algo}: {len(seed_dfs)} seeds, last step per seed {{{', '.join(seed_progress)}}}")

                merged = seed_dfs[0].rename(columns={data_to_plot: f"seed0"})
                for k, df in enumerate(seed_dfs[1:], start=1):
                    merged = pd.merge(
                        merged,
                        df.rename(columns={data_to_plot: f"seed{k}"}),
                        on="time/total_timesteps",
                        how="outer" if partial else "inner"
                    )
                merged = merged.sort_values("time/total_timesteps").reset_index(drop=True)

                rewards = merged.drop(columns=["time/total_timesteps"])
                merged["mean"] = rewards.mean(axis=1)
                merged["std"] = rewards.std(axis=1)
                merged["median"] = rewards.median(axis=1)
                merged["p25"] = rewards.quantile(0.25, axis=1)
                merged["p75"] = rewards.quantile(0.75, axis=1)

                # --- smoothing (moving average) ---
                window = SMOOTHING_WINDOW[env]  # adjust size as needed
                merged["mean"] = merged["mean"].rolling(window, min_periods=1, center=True).mean()
                merged["std"] = merged["std"].rolling(window, min_periods=1, center=True).mean()
                merged["median"] = merged["median"].rolling(window, min_periods=1, center=True).mean()
                merged["p25"] = merged["p25"].rolling(window, min_periods=1, center=True).mean()
                merged["p75"] = merged["p75"].rolling(window, min_periods=1, center=True).mean()

                averaged[algo] = merged[["time/total_timesteps", "mean", "std", "median", "p25", "p75"]]

                # --- plotting ---
                ax.plot(
                    merged["time/total_timesteps"], 
                    merged["median"],
                    label=LABELS[algo],
                    color=COLORS[algo],
                    marker=MARKERS[algo],
                    markevery=max(len(merged)//10, 1)  # sample markers
                )
                ax.fill_between(
                    merged["time/total_timesteps"],
                    merged["p25"],
                    merged["p75"],
                    color=COLORS[algo],
                    alpha=0.2
                )

                # --- AUC printout ---
                if algo in ["DEIR", "AEGIS"]:
                    print(f"Reward AUC in {env}-{mode}-{algo}: {merged['mean'].sum():.2f}")

            # --- formatting ---
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylim(0, 1.05)
            # if j == 1:
            #     ax.set_xlim(0, 2e8)
            ax.ticklabel_format(style="sci", axis="x", scilimits=(0,0))
            ax.tick_params(axis="both", which="major", labelsize=14)
            ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.7)
            if i == n_rows - 1:
                ax.set_xlabel("Steps", fontsize=16)
            if j == 0:
                ax.set_ylabel("Mean Episode Reward", fontsize=16)

            if i == 0:
                ax.set_title(ENV_TITLES.get(env, env), fontsize=18, pad=15)

            if averaged:
                # 1. Pretraining end (Solid Black)
                for pt_step in pretrain_end_steps:
                    ax.axvline(pt_step, color="black", linestyle="-.", linewidth=1.5, zorder=2)
                
                # 2. RM Updates (Dotted Gray)
                for rm_step in rm_update_steps:
                    if rm_step == pt_step:
                        continue  # avoid overplotting if they coincide
                    ax.axvline(rm_step, color="gray", linestyle="--", linewidth=1.5, zorder=2)

    # one legend for whole fig, in `legend_ncol` columns below the plots
    handles, labels = axes[0][-1].get_legend_handles_labels()
    ncol = max(1, min(legend_ncol, len(labels)))
    legend_rows = max(1, math.ceil(len(labels) / ncol))
    # The figure grows by the legend's height, so that the plots keep their size
    width, height = fig.get_size_inches()
    legend_height = 0.2 + 0.4 * legend_rows  # inches
    fig.set_size_inches(width, height - 0.08 * height + legend_height)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=16, frameon=True)

    plt.tight_layout(rect=[0.02, legend_height / fig.get_size_inches()[1], 1, 1])

    os.makedirs("figures", exist_ok=True)
    out_file = f"figures/{out_file_name}"
    plt.savefig(out_file, **save_kwargs)
    plt.close(fig)
    print(f"✅ Saved figure to {out_file}")
    return  # No return of data here, as multiple subplots

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Plot the episode rewards of experimental groups (logs/<env>/<rl_algo>/<group>/<mode>/<seed>)")
    parser.add_argument("--envs", nargs="+", default=["MiniGrid-BlockedUnlockPickup-v0"])
    parser.add_argument("--modes", nargs="+", default=['XAI_EVAL']) # "NoPreTrain", "QuarterPreTrain", "HalfPreTrain", "ThreeQuarterPreTrain"
    parser.add_argument("--groups", nargs="+", default=["AEGIS_Ext_Int_decay", "AEGIS_Ext_only",  "AEGIS_test", "AEGIS_Pure_RL"]) # "AEGIS_C_group", "AEGIS_B_group", "AEGIS_A_group"
    parser.add_argument("--base_path", default="logs")
    parser.add_argument("--rl_algo", default="PPO")
    parser.add_argument("--out", default="reward_test.png", help="Figure file name (saved in figures/)")
    parser.add_argument("--n_seeds", type=int, default=10, help="Plots seeds 0..n_seeds-1, unless --seeds is given")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--legend_ncol", type=int, default=2, help="Columns of the legend")
    parser.add_argument("--partial", action="store_true",
                        help="Progress plot: include runs in progress, aggregating each step over the seeds that reached it")
    args = parser.parse_args()
    plot_all_envs_modes(args.envs, args.modes, args.groups, data_to_plot="rollout/ep_info_true_rew_mean", base_path=args.base_path,
                        rl_algo=args.rl_algo, out_file_name=args.out, n_seeds=args.n_seeds, seeds=args.seeds, partial=args.partial,
                        legend_ncol=args.legend_ncol,
                        figsize=(9, 5), save_kwargs={"dpi": 400})

    # plot_all_envs_modes(envs, modes, algos_to_compare, data_to_plot="rollout/ep_info_rew_mean", base_path="logs", out_file_name="reward_all_envs_modes.png", n_seeds=10,
    #                     figsize=(16, 7), save_kwargs={"dpi": 400})
