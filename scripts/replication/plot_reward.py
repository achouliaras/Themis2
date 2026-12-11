import glob
import re
import os
from collections import Counter
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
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
          "AEGIS_C_rm_policy_akl": "RM policy init + adaptive KL",
          "AEGIS_C_rm_policy_kl_lin": "RM policy init + linear KL",
          "AEGIS_C_rm_policy_kl_exp": "RM policy init + exponential KL",
          "AEGIS_C_rm_control_x5": "RM Control, RM coef ×5",
          "AEGIS_C_rm_control_ext": "Extrinsic + intrinsic + RM",
          "AEGIS_C_ext_rm_control": "Extrinsic + RM",
          "AEGIS_C_rm_only_pretrain": "RM pretrain clips",
          "AEGIS_C_rm_only_pretrain_policy_kl": "RM pretrain clips, policy init + KL",
          "AEGIS_C_rm_only_real_policy_kl": "RM pretrain + demo clips, policy init + KL",
          "AEGIS_C_rmt_only_pretrain_policy_kl": "RMt pretrain clips, policy init + KL",
          # (with group C's unlabelled pairs, scorer-labelled)
          "AEGIS_C_rmt_only_pretrain_all_policy_kl": "RMt pretrain all clips, policy init + KL",
          "AEGIS_C_rmt_only_real_all_policy_kl": "RMt pretrain + demo all clips, policy init + KL",
          "AEGIS_C_rmt_only_real_policy_kl_calib": "RMt pretrain + demo clips, policy init + KL, critic calibration",
          "AEGIS_C_rmt_only_real_all_policy_kl_calib": "RMt pretrain + demo all clips, policy init + KL, critic calibration",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl": "RMt pretrain + demo all clips (scored pairs mirrored), policy init + KL",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib":
              "RMt default: all clips mirrored, policy init + KL, calibration",
          # (the sweep around it, the candidate default: one change each)
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl005": "RMt default, kl_coef 0.05",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl02": "RMt default, kl_coef 0.2",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef0005": "RMt default, rm_rew_coef 0.005",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002": "RMt default, rm_rew_coef 0.02",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_ens5": "RMt default, RM ensemble of 5",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005": "RMt default, rm_rew_coef 0.05",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01": "RM (all pretrain+demo clips)",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef02": "RMt default, rm_rew_coef 0.2",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef05": "RMt default, rm_rew_coef 0.5",
          # (the final data-source lines, at the locked configuration)
          "AEGIS_C_rmt_final_pretrain": "RM (pretrain clips)",
          "AEGIS_C_rmt_final_pretrain_all": "RM (all pretrain clips)",
          "AEGIS_C_rmt_final_real": "RM (pretrain+demo clips)",
          # (the drift-prevention ablation around the locked configuration)
          "AEGIS_C_rmt_abl_random_init": "RM, random RM init",
          "AEGIS_C_rmt_abl_no_kl": "RM, no KL",
          "AEGIS_C_rmt_abl_fixed_kl": "RM, fixed KL",
          "AEGIS_C_rmt_abl_no_calib": "RM, no critic calibration",
          "AEGIS_C_rmt_abl_random_init_no_kl": "RM, random RM init, no KL",
          "AEGIS_C_rmt_abl_none": "RM, no measures (random init, no KL, no calibration)",
          # (the locked configuration with a scheduled disturbance of the reward, to make it drift)
          "AEGIS_C_rmt_dist_off": "RM, reward off",
          "AEGIS_C_rmt_dist_constant": "RM, constant reward",
          "AEGIS_C_rmt_dist_spin": "RM, spinning rewarded",
          "AEGIS_C_rmt_dist_ball": "RM, carrying the ball rewarded",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002_kl005": "RMt default, rm_rew_coef 0.02 + kl_coef 0.05",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005_kl005": "RMt default, rm_rew_coef 0.05 + kl_coef 0.05",
          "AEGIS_C_rmt_only_real_policy_kl": "RMt pretrain + demo clips, policy init + KL",
          "AEGIS_C_ext_rm_policy": "Extrinsic + RM, policy init",
          "AEGIS_C_rm_only_control": "RM only, all real clips",
          "AEGIS_C_rm_only_policy": "RM only, policy init",
          "AEGIS_test": "RM_0.01",
          "AEGIS_Ext_Int_decay": "Extrinsic + decaying intrinsic",
          "AEGIS_Ext_only": "Pure RL (w/o $r^{\\mathrm{int}}$)",
          "AEGIS_Ext_only_kl": "Pure RL (Extrinsic only) + KL to the pretrained policy",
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
          # Validated categorical palette, in fixed slot order (blue, orange, aqua, yellow, magenta, green)
          "AEGIS_Int_only": "#2a78d6",
          "AEGIS_C_rm_control": "#eb6834",
          "AEGIS_C_rm_own_mem": "#1baf7a",
          "AEGIS_C_rm_policy": "#eda100",
          "AEGIS_C_rm_policy_kl": "#e87ba4",
          "AEGIS_C_rm_policy_kl2": "#8a8a85",  # dropped from the figures; slot 6 went to RM only, policy init
          # Variants of a line share its hue and differ by line style (LINESTYLES) and marker
          "AEGIS_C_rm_policy_akl": "#e87ba4",
          "AEGIS_C_rm_policy_kl_lin": "#e87ba4",
          "AEGIS_C_rm_policy_kl_exp": "#e87ba4",
          "AEGIS_C_rm_control_x5": "#eb6834",
          "AEGIS_C_rm_only_pretrain": "#1baf7a",
          # (the random-init line's hue: the same data)
          "AEGIS_C_rm_only_pretrain_policy_kl": "#1baf7a",
          "AEGIS_C_rm_only_real_policy_kl": "#4a3aa7",
          # (the plain lines' hue: the same data)
          "AEGIS_C_rmt_only_pretrain_policy_kl": "#1baf7a",
          # (the data source's hue; with the unlabelled pairs added dashed, and with the critic calibration dash-dotted:
          # see LINESTYLES)
          "AEGIS_C_rmt_only_pretrain_all_policy_kl": "#1baf7a",
          "AEGIS_C_rmt_only_real_all_policy_kl": "#4a3aa7",
          "AEGIS_C_rmt_only_real_policy_kl_calib": "#4a3aa7",
          "AEGIS_C_rmt_only_real_all_policy_kl_calib": "#4a3aa7",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl": "#4a3aa7",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib": "#4a3aa7",
          # (its sweep: the lower value blue, the higher orange, the ensemble green; solid, one hue each per figure)
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl005": "#2a78d6",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl02": "#eb6834",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef0005": "#2a78d6",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002": "#eb6834",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_ens5": "#1baf7a",
          # (second round: further rm_rew_coef values magenta / gold, with kl_coef 0.05 blue / green)
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005": "#e87ba4",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01": "#b88000",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef02": "#2a78d6",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef05": "#1baf7a",
          "AEGIS_C_rmt_final_pretrain": "#1baf7a",
          "AEGIS_C_rmt_final_pretrain_all": "#1baf7a",
          "AEGIS_C_rmt_final_real": "#b88000",
          # (the drift-prevention ablation; the locked line keeps its gold, #b88000 in every figure)
          "AEGIS_C_rmt_abl_random_init": "#2a78d6",
          "AEGIS_C_rmt_abl_no_kl": "#eb6834",
          "AEGIS_C_rmt_abl_fixed_kl": "#e87ba4",
          "AEGIS_C_rmt_abl_no_calib": "#1baf7a",
          "AEGIS_C_rmt_abl_random_init_no_kl": "#4a3aa7",
          "AEGIS_C_rmt_abl_none": "#555555",
          # (the disturbances: blue, green, purple and sienna, away from the red window)
          "AEGIS_C_rmt_dist_off": "#1f6fd1",
          "AEGIS_C_rmt_dist_constant": "#2b9a3e",
          "AEGIS_C_rmt_dist_spin": "#7b3fc4",
          "AEGIS_C_rmt_dist_ball": "#9c5a1a",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002_kl005": "#2a78d6",
          "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005_kl005": "#1baf7a",
          "AEGIS_C_rmt_only_real_policy_kl": "#4a3aa7",
          "AEGIS_C_ext_rm_control": "#4a3aa7",  # (RM only's hue: the same reward models)
          "AEGIS_C_ext_rm_policy": "#008300",  # (RM only, policy init's hue)
          "AEGIS_C_rm_control_ext": "#eda100",  # (RM policy init's hue, never in the same figure; orange is too close to red)
          "AEGIS_C_rm_only_control": "#4a3aa7",
          "AEGIS_C_rm_only_policy": "#008300",
          "AEGIS_Ext_Int_decay": "black",
          "AEGIS_test": "blue",
          "AEGIS_Ext_only_kl": "#a01c4c",  # (Pure RL's hue, dashed)
          "AEGIS_Ext_only": "#a01c4c",  # deep crimson: apart from the orange and, for colour-blind readers, the greens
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
           "AEGIS_C_rm_policy_akl": "<",
           "AEGIS_C_rm_policy_kl_lin": "d",
           "AEGIS_C_rm_policy_kl_exp": "h",
           "AEGIS_C_rm_control_x5": "x",
           "AEGIS_C_rm_control_ext": "H",
           "AEGIS_C_ext_rm_control": "8",
           "AEGIS_C_rm_only_pretrain": "v",
           "AEGIS_C_rm_only_pretrain_policy_kl": "^",
           "AEGIS_C_rm_only_real_policy_kl": "h",
           "AEGIS_C_rmt_only_pretrain_policy_kl": "<",
           "AEGIS_C_rmt_only_pretrain_all_policy_kl": ">",
           "AEGIS_C_rmt_only_real_all_policy_kl": ">",
           "AEGIS_C_rmt_only_real_policy_kl_calib": "^",
           "AEGIS_C_rmt_only_real_all_policy_kl_calib": "d",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl": "P",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib": "s",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl005": "v",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_kl02": "^",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef0005": "v",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002": "^",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_ens5": "D",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005": "h",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01": "*",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef02": "<",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef05": ">",
           "AEGIS_C_rmt_final_pretrain": "<",
           "AEGIS_C_rmt_final_pretrain_all": ">",
           "AEGIS_C_rmt_final_real": "P",
           # (the drift-prevention ablation)
           "AEGIS_C_rmt_abl_random_init": "v",
           "AEGIS_C_rmt_abl_no_kl": "^",
           "AEGIS_C_rmt_abl_fixed_kl": "D",
           "AEGIS_C_rmt_abl_no_calib": "h",
           "AEGIS_C_rmt_abl_random_init_no_kl": "P",
           "AEGIS_C_rmt_abl_none": "X",
           "AEGIS_C_rmt_dist_off": "v",
           "AEGIS_C_rmt_dist_constant": "D",
           "AEGIS_C_rmt_dist_spin": "h",
           "AEGIS_C_rmt_dist_ball": "o",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef002_kl005": "<",
           "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef005_kl005": ">",
           "AEGIS_C_rmt_only_real_policy_kl": "P",
           "AEGIS_C_ext_rm_policy": "P",
           "AEGIS_C_rm_only_control": "*",
           "AEGIS_C_rm_only_policy": ">",
           "AEGIS_Ext_Int_decay": "^",
           "AEGIS_test": "s",
           "AEGIS_Ext_only_kl": "v",
           "AEGIS_Ext_only": "p",
           }

# Line styles of the variants that share a line's hue (default: solid). Only used when another line of the same hue, or
# the line it is a variant of (VARIANT_OF), is in the figure; a variant shown alone is drawn solid.
LINESTYLES = {"AEGIS_C_rm_policy_akl": "-.",
              "AEGIS_C_rm_policy_kl_lin": "--",
              "AEGIS_C_rm_policy_kl_exp": ":",
              "AEGIS_C_rm_control_x5": "--",
              "AEGIS_C_rm_control_ext": "-.",
              "AEGIS_C_ext_rm_control": "--",
              "AEGIS_C_ext_rm_policy": "--",
              "AEGIS_C_rm_only_pretrain_policy_kl": "--",
              "AEGIS_C_rm_only_real_policy_kl": "--",
              # (next to the same data source's RMt line without the unlabelled pairs, solid: with them dashed; the
              # critic calibration dash-dotted)
              "AEGIS_C_rmt_only_pretrain_all_policy_kl": "--",
              "AEGIS_C_rmt_only_real_all_policy_kl": "--",
              "AEGIS_C_rmt_only_real_policy_kl_calib": "-.",
              "AEGIS_C_rmt_only_real_all_policy_kl_calib": "-.",
              "AEGIS_C_rmt_only_real_all_mirror_policy_kl": ":",
              # (solid: the candidate default among the real_all figure's dashed / dash-dotted / dotted variants)
              "AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib": "-",
              "AEGIS_Ext_only_kl": "--",
              "AEGIS_Ext_Int_decay": "-.",
              }

# Variants drawn in another hue than the line they extend (they get their line style next to it)
VARIANT_OF = {"AEGIS_C_rm_control_ext": "AEGIS_C_rm_control"}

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

# Training-phase points left out after a restart from the pretraining checkpoint (see plot_all_envs_modes)
RESTART_SKIP = 2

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

def split_group(entry: str, mode: str) -> Tuple[str, str]:
    """A --groups entry: GROUP (runs in the plotted mode's folders), or GROUP@MODE (that group's runs in MODE's folders,
    e.g. AEGIS_Ext_Int_decay@XAI_EVAL)."""
    group, _, run_mode = entry.partition("@")
    return group, run_mode or mode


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
    legend_loc: Optional[str] = None,
    legend_right: Optional[float] = None,
    inset: Optional[Tuple[float, float, float, float]] = None,
    shade: Optional[Tuple[float, float]] = None,
    smoothing: Optional[int] = None,
    shared_pretrain: bool = False,
    linestyles_override: Optional[Dict[str, str]] = None,
    colors_override: Optional[Dict[str, str]] = None,
    labels_override: Optional[Dict[str, str]] = None,
    figsize: Tuple[int, int] = (15, 10),
    save_kwargs: Optional[dict] = None,
):
    """
    Create a subplot grid with rows=modes and cols=envs.
    Each subplot shows algo comparison for (env, mode).
    With `partial`, runs still in progress are shown as far as they got: each step is aggregated over the seeds that
    reached it (otherwise all seeds of a group are cut to the shortest one).
    `smoothing` overrides the env's moving-average window (SMOOTHING_WINDOW), in rollouts.
    `shared_pretrain`: the lines share their pretraining (the same runs until the switch), so its band is drawn once, in
    grey, rather than in every line's hue.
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

    groups = [split_group(entry, "")[0] for entry in algos]
    # Per-figure colour overrides (e.g. a line in the hue of its data source in one figure)
    colors = {**COLORS, **(colors_override or {})}
    labels = {**LABELS, **(labels_override or {})}
    hue_counts = Counter(colors[algo] for algo in groups)
    linestyles = {algo: LINESTYLES.get(algo, "-") if hue_counts[colors[algo]] > 1 or VARIANT_OF.get(algo) in groups
                  else "-" for algo in groups}
    # Per-figure overrides (e.g. to keep a line's style the same as in another figure)
    linestyles.update({algo: style for algo, style in (linestyles_override or {}).items() if algo in linestyles})

    for i, mode in enumerate(modes):
        for j, env in enumerate(envs):
            ax = axes[i][j]

            # ---- copy your existing data loading/averaging logic ----
            averaged: Dict[str, pd.DataFrame] = {}
            required_cols = {"time/total_timesteps", data_to_plot}

            pretrain_end_steps = set()
            rm_update_steps = set()
            restart_steps = set()
            
            for line_index, entry in enumerate(algos):
                algo, run_mode = split_group(entry, mode)
                seed_dfs = []
                seed_progress = []
                for seed in (seeds if seeds is not None else range(n_seeds)):
                    csv_path = os.path.join(base_path, env, rl_algo, algo, run_mode, str(seed), "rollout.csv")
                    if not os.path.exists(csv_path):
                        print(f"Warning: Missing rollout.csv for {env}-{run_mode}-{algo}-seed{seed} at {csv_path}")
                        continue
                    try:
                        df = pd.read_csv(csv_path)
                    except Exception:
                        print(f"Warning: Failed to read rollout data from {csv_path} for {env}-{run_mode}-{algo}-seed{seed}")
                        continue
                        
                    if not required_cols.issubset(df.columns):
                        print(f"Warning: Missing required columns in {csv_path} for {env}-{run_mode}-{algo}-seed{seed}. Required: {required_cols}, Found: {set(df.columns)}")
                        continue
                    if "rollout/ext_rew_coef" in df.columns:
                        # Pretraining ends where the extrinsic reward coefficient switches from 0 to non-zero (a run
                        # still pretraining, or one trained without the extrinsic reward, shows no switch)
                        coef = df["rollout/ext_rew_coef"].to_numpy()
                        switch = np.flatnonzero((coef[:-1] == 0) & (coef[1:] != 0))
                        if len(switch):
                            pretrain_end_steps.add(df["time/total_timesteps"].iloc[switch[0]])

                    rm_csv_path = os.path.join(base_path, env, rl_algo, algo, run_mode, str(seed), "rm_train.csv")
                    if os.path.exists(rm_csv_path):
                        try:
                            rm_df = pd.read_csv(rm_csv_path)
                            if "time/total_timesteps" in rm_df.columns:
                                rm_update_steps.update(rm_df["time/total_timesteps"].unique())
                        except Exception:
                            print(f"Warning: Failed to read RM updates from {rm_csv_path} for {env}-{run_mode}-{algo}-seed{seed}")
                            pass

                    # A run restarted from its pretraining checkpoint starts the training phase with an empty
                    # 100-episode buffer and a first rollout shorter than the time limit, so its first points average
                    # only quick successes: they are left out (RESTART_SKIP), and the phases are smoothed separately
                    ckpts = glob.glob(os.path.join(os.path.dirname(csv_path), "pretrain_model_*.zip"))
                    restart = max(int(re.findall(r"(\d+)", os.path.basename(c))[-1]) for c in ckpts) if ckpts else None
                    if restart is not None and (df["time/total_timesteps"] > restart).any():
                        restart_steps.add(restart)
                        after = df.index[df["time/total_timesteps"] > restart][:RESTART_SKIP]
                        df = df.drop(index=after)
                    df = df[["time/total_timesteps", data_to_plot]]
                    seed_dfs.append(df)
                    seed_progress.append(f"{seed}: {int(df['time/total_timesteps'].max()):_}")

                if not seed_dfs:
                    continue
                if partial:
                    print(f"{env}-{run_mode}-{algo}: {len(seed_dfs)} seeds, last step per seed {{{', '.join(seed_progress)}}}")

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
                window = smoothing or SMOOTHING_WINDOW[env]
                # (separately before and after a restart, so that the average does not blend the two phases)
                # (one phase when no run was restarted: a scalar would be read as a column name by groupby)
                phase = (merged["time/total_timesteps"] > (min(restart_steps) if restart_steps else np.inf)).astype(int)
                for col in ("mean", "std", "median", "p25", "p75"):
                    merged[col] = merged.groupby(phase)[col].transform(
                        lambda x: x.rolling(window, min_periods=1, center=True).mean())

                averaged[entry] = merged[["time/total_timesteps", "mean", "std", "median", "p25", "p75"]]

                # --- plotting ---
                ax.plot(
                    merged["time/total_timesteps"], 
                    merged["median"],
                    label=labels[algo],
                    color=colors[algo],
                    linestyle=linestyles[algo],
                    marker=MARKERS[algo],
                    # About 10 markers per line, each line's shifted by a fraction of the spacing so that they don't overlap
                    markevery=(line_index * max(len(merged)//10, 1) // len(algos), max(len(merged)//10, 1))
                )
                steps = merged["time/total_timesteps"]
                if shared_pretrain and pretrain_end_steps:
                    switch = min(pretrain_end_steps)
                    pre, post = steps <= switch, steps >= switch
                    if line_index == 0:
                        ax.fill_between(steps[pre], merged["p25"][pre], merged["p75"][pre], color="#888888", alpha=0.2)
                    ax.fill_between(steps[post], merged["p25"][post], merged["p75"][post], color=colors[algo], alpha=0.12)
                else:
                    ax.fill_between(steps, merged["p25"], merged["p75"], color=colors[algo], alpha=0.12)

            # --- formatting ---
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylim(0, 1.05)
            # margins of 1% of the steps shown before the first step and past the last
            margin = 0.01 * (ax.dataLim.x1 - ax.dataLim.x0)
            ax.set_xlim(ax.dataLim.x0 - margin, ax.dataLim.x1 + margin)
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
                    if rm_step in pretrain_end_steps:
                        continue  # avoid overplotting if they coincide
                    ax.axvline(rm_step, color="gray", linestyle="--", linewidth=1.5, zorder=2)

                # 3. A window of steps behind the lines (`shade`), e.g. that of a scheduled disturbance
                if shade:
                    ax.axvspan(*shade, color="#e03131", alpha=0.18, linewidth=0, zorder=0, label="disturbance window")

            # A zoomed copy of the lines over steps x0..x1 and rewards y0..y1 (`inset`), in a box at the top left of the
            # plot (over the start of pretraining) with the shape of the region, which is outlined in the plot
            if inset and averaged:
                x0, x1, y0, y1 = inset
                (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
                height = 0.62
                width = height * ((x1 - x0) / (right - left)) / ((y1 - y0) / (top - bottom))
                axins = ax.inset_axes([0.052, 0.96 - height, width, height])
                for entry, merged in averaged.items():
                    algo = split_group(entry, "")[0]
                    shown = merged[(merged["time/total_timesteps"] >= x0) & (merged["time/total_timesteps"] <= x1)]
                    axins.plot(shown["time/total_timesteps"], shown["median"], color=colors[algo],
                               linestyle=linestyles[algo], marker=MARKERS[algo], markersize=4,
                               markevery=max(len(shown) // 5, 1))
                    axins.fill_between(shown["time/total_timesteps"], shown["p25"], shown["p75"], color=colors[algo],
                                       alpha=0.12)
                for pt_step in pretrain_end_steps:
                    axins.axvline(pt_step, color="black", linestyle="-.", linewidth=1.2, zorder=2)
                axins.set_xlim(x0, x1)
                axins.set_ylim(y0, y1)
                # Ticks in the main axis's 1e6 units, without an offset text of their own
                axins.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e6:.2f}"))
                axins.xaxis.set_major_locator(plt.MultipleLocator(40000))
                axins.tick_params(axis="both", which="major", labelsize=11)
                axins.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
                # The zoomed region, its left corners joined to the inset's right ones
                ax.indicate_inset([x0, y0, x1 - x0, y1 - y0], edgecolor="gray", alpha=0.8)
                for y in (y1, y0):
                    fig.add_artist(ConnectionPatch(xyA=(x0, y), coordsA=ax.transData, xyB=(x1, y),
                                                   coordsB=axins.transData, color="gray", alpha=0.8, linewidth=1))

    # one legend for whole fig, in `legend_ncol` columns below the plots (or, with `legend_loc`, inside the single
    # plot at that matplotlib location, e.g. "upper left")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    ncol = max(1, min(legend_ncol, len(labels)))
    if legend_loc:
        # a legend on the right ends at step `legend_right` (default: the last plotted step) rather than at the
        # axis' right margin
        ax = axes[0][-1]
        right_step = ax.dataLim.x1 if legend_right is None else legend_right
        right = ax.transAxes.inverted().transform(ax.transData.transform((right_step, 0)))[0]
        ax.legend(handles, labels, loc=legend_loc, bbox_to_anchor=(0, 0, right if "right" in legend_loc else 1, 1),
                  ncol=ncol, fontsize=11, frameon=True, framealpha=0.9)
        plt.tight_layout()
        os.makedirs("figures", exist_ok=True)
        out_file = f"figures/{out_file_name}"
        plt.savefig(out_file, **save_kwargs)
        plt.close(fig)
        print(f"✅ Saved figure to {out_file}")
        return
    # The figure grows by the legend's measured height (plus a small gap), so that the plots keep their size and the
    # legend sits right under them
    width, height = fig.get_size_inches()
    legend = fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=16, frameon=True)
    fig.canvas.draw()
    legend_height = legend.get_window_extent().height / fig.dpi + 0.15  # inches
    fig.set_size_inches(width, height - 0.08 * height + legend_height)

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
    parser.add_argument("--groups", nargs="+", default=["AEGIS_Ext_Int_decay", "AEGIS_Ext_only",  "AEGIS_test", "AEGIS_Pure_RL"],
                        help="Groups to plot; GROUP@MODE takes a group's runs from another mode's folders") # "AEGIS_C_group", "AEGIS_B_group", "AEGIS_A_group"
    parser.add_argument("--base_path", default="logs")
    parser.add_argument("--rl_algo", default="PPO")
    parser.add_argument("--out", default="reward_test.png", help="Figure file name (saved in figures/)")
    parser.add_argument("--n_seeds", type=int, default=10, help="Plots seeds 0..n_seeds-1, unless --seeds is given")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--legend_ncol", type=int, default=2, help="Columns of the legend")
    parser.add_argument("--inset", nargs=4, type=float, default=None, metavar=("X0", "X1", "Y0", "Y1"),
                        help="A zoomed inset of steps X0..X1 and rewards Y0..Y1 at the bottom middle to right")
    parser.add_argument("--shade", nargs=2, type=float, default=None, metavar=("X0", "X1"),
                        help="A shaded window of steps X0..X1 behind the lines (in the legend as the disturbance window)")
    parser.add_argument("--legend_right", type=float, default=None,
                        help="With a --legend_loc on the right: the step where the legend ends (default: the last step)")
    parser.add_argument("--legend_loc", default=None,
                        help='Legend inside the plot at this matplotlib location (e.g. "upper left"); default: below')
    parser.add_argument("--column", default="rollout/ep_info_true_rew_mean",
                        help="The rollout.csv column plotted: by default SB3's mean over the last 100 episodes (it lags "
                             "when episodes get long); rollout/ep_true_rew_mean is the mean of the episodes that ended in "
                             "each rollout")
    parser.add_argument("--shared_pretrain", action="store_true",
                        help="The lines share their pretraining: its band is drawn once, in grey")
    parser.add_argument("--smoothing", type=int, default=None,
                        help="Moving-average window in rollouts (default: the env's, SMOOTHING_WINDOW)")
    parser.add_argument("--partial", action="store_true",
                        help="Progress plot: include runs in progress, aggregating each step over the seeds that reached it")
    parser.add_argument("--colors", nargs="+", default=[], metavar="GROUP=COLOR",
                        help="Colour overrides for this figure, e.g. AEGIS_C_rm_only_control=#4a3aa7")
    parser.add_argument("--labels", nargs="+", default=[], metavar="GROUP=LABEL",
                        help="Line name overrides for this figure, e.g. AEGIS_C_rmt_only_real_all_mirror_policy_kl_calib_rmcoef01='Locked RM config'")
    parser.add_argument("--linestyles", nargs="+", default=[], metavar="GROUP=STYLE",
                        help="Line style overrides for this figure, e.g. AEGIS_C_rm_only_control=--")
    args = parser.parse_args()
    plot_all_envs_modes(args.envs, args.modes, args.groups, data_to_plot=args.column, base_path=args.base_path,
                        rl_algo=args.rl_algo, out_file_name=args.out, n_seeds=args.n_seeds, seeds=args.seeds, partial=args.partial,
                        legend_ncol=args.legend_ncol, legend_loc=args.legend_loc, legend_right=args.legend_right,
                        inset=tuple(args.inset) if args.inset else None,
                        shade=tuple(args.shade) if args.shade else None, smoothing=args.smoothing,
                        shared_pretrain=args.shared_pretrain,
                        linestyles_override=dict(entry.split("=", 1) for entry in args.linestyles),
                        colors_override=dict(entry.split("=", 1) for entry in args.colors),
                        labels_override=dict(entry.split("=", 1) for entry in args.labels),
                        figsize=(9, 5), save_kwargs={"dpi": 400})
