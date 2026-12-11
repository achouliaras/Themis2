"""Semantic-ablation study of the reward models of seeds 0..num_seeds-1 of one experiment group.

Three stages (all by default):
  run        one study evaluating every RM on the same anchors (rolled out by one anchor policy); result rows
             are streamed to disk per RM seed, and completed scenarios are skipped when rerun (resume).
  analyze    per RM seed: figure data, figures and a summary table (per-seed figures only go to files).
  aggregate  across the RM seeds: figures (seed-then-anchor bootstrap) and summary table.

Examples (from the repo root):
  python tools/xplain_rm/run_semantic_ablation.py --preset quick --num_seeds 2          # smoke test, minutes
  python tools/xplain_rm/run_semantic_ablation.py --preset full --num_seeds 10          # the full study
  python tools/xplain_rm/run_semantic_ablation.py --preset full --num_seeds 10 --stages analyze aggregate

Outputs under <output_dir>/<group>/<preset>/ (default logs/semantic_ablation/AEGIS_C_group/<preset>/):
  results/, d1/, anchors.parquet, skips.parquet, report.json   the study (see semantic_ablation/study.py)
  figures/rm<s>/*.png, figures/aggregate/*.png                   per-seed and aggregate figures
  summary/rm<s>.csv, summary/aggregate.csv                       summary tables
  plot_data/rm<s>/*.parquet                                      anchor-level figure data (the notebook reads these)
  run.log
Presets are described in semantic_ablation/config.py (PRESETS) and printed by --list_presets.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.xplain_rm.semantic_ablation.config import PRESETS, SCENARIOS, AblationConfig, PolicySpec, RMSpec  # noqa: E402

log = logging.getLogger("tools.xplain_rm.semantic_ablation")
STAGES = ("run", "analyze", "aggregate")


def rm_label(seed):
    return f"rm{seed}"


def experiment_dir(args):
    return os.path.join(args.log_root, args.env, args.algo, args.group, args.exp_name)


def run_dir(args):
    return os.path.join(args.output_dir, args.group, args.preset)


def build_config(args):
    """The study config: every seed's RM, one anchor policy, every seed's traj_data/ for the RM-training split."""
    exp = experiment_dir(args)
    rms = [RMSpec(rm_label(s), os.path.join(exp, str(s), "reward_models", f"reward_model_step_{args.rm_step}.zip"))
           for s in range(args.num_seeds)]
    policy = PolicySpec(f"pretrain{args.anchor_seed}",
                        os.path.join(exp, str(args.anchor_seed), f"pretrain_model_{args.policy_step}.zip"))
    missing = [p for p in [r.rm_checkpoint for r in rms] + [policy.policy_checkpoint] if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("missing checkpoints:\n  " + "\n  ".join(missing))
    traj_dirs = tuple(d for d in sorted(Path(exp).glob("*/traj_data"), key=lambda p: int(p.parent.name)
                                        if p.parent.name.isdigit() else -1) if d.is_dir())
    overrides = {"output_dir": args.output_dir, "run_name": os.path.join(args.group, args.preset),
                 "rm_train_traj_dirs": tuple(str(d) for d in traj_dirs), "env_name": args.env}
    if args.scenarios:
        overrides["scenarios"] = tuple(args.scenarios)
    overrides["memory_provider"] = args.memory_provider
    return AblationConfig.preset(args.preset, rms, [policy], **overrides)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_seeds", type=int, default=10, help="RMs of seeds 0..num_seeds-1 (1-10)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="quick", help="study size (see --list_presets)")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--group", default="AEGIS_C_group", help="experiment group (int_rew_source) of the RMs")
    p.add_argument("--exp_name", default="XAI_EVAL", help="group_name of the runs")
    p.add_argument("--env", default="MiniGrid-BlockedUnlockPickup-v0")
    p.add_argument("--algo", default="PPO")
    p.add_argument("--log_root", default="logs")
    p.add_argument("--rm_step", default="462848", help="reward_models/reward_model_step_<rm_step>.zip")
    p.add_argument("--policy_step", default="462848", help="anchor policy checkpoint pretrain_model_<policy_step>.zip")
    p.add_argument("--anchor_seed", type=int, default=0,
                   help="seed whose policy rolls out the anchors and computes the memories fed to every RM")
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=None, help="default: all")
    p.add_argument("--output_dir", default="logs/semantic_ablation")
    p.add_argument("--no_resume", action="store_true", help="recompute scenarios already completed")
    p.add_argument("--memory_provider", choices=["policy", "rm"], default="policy",
                   help="memories fed to the RMs: the anchor policy's (RMs reading the agent's memories) or the RMs' "
                        "own (RMs trained with --rm_own_memories=1)")
    p.add_argument("--no_seed_figures", action="store_true", help="analyze: write per-seed figure data, no PNGs")
    p.add_argument("--n_boot", type=int, default=None, help="bootstrap samples for figures (default: the preset's)")
    p.add_argument("--list_presets", action="store_true", help="print the presets and exit")
    args = p.parse_args(argv)
    if not 1 <= args.num_seeds <= 10:
        p.error("--num_seeds must be between 1 and 10")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.list_presets:
        for name, preset in PRESETS.items():
            print(f"{name}: {preset['description']}\n    overrides: {preset['params'] or 'none (the defaults)'}")
        return
    os.chdir(REPO)
    out = run_dir(args)
    os.makedirs(out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(out, "run.log"))])
    cfg = build_config(args)
    seeds = [r.rm_seed for r in cfg.rms]
    n_boot = args.n_boot or cfg.n_boot
    log.info("preset %s (%s); RMs %s; anchor policy %s; output %s", args.preset, PRESETS[args.preset]["description"],
             seeds, cfg.anchor_policies[0].policy_checkpoint, out)

    if "run" in args.stages:
        from tools.xplain_rm.semantic_ablation.study import run_study
        start = time.perf_counter()
        run_study(cfg, save=True, keep_results=False, resume=not args.no_resume)
        log.info("run: %.1f min", (time.perf_counter() - start) / 60)

    if "analyze" in args.stages:
        from tools.xplain_rm.semantic_ablation.reporting import analyze_seed
        from tools.xplain_rm.semantic_ablation.study import rm_seeds_of
        available = rm_seeds_of(out)
        for seed in seeds:
            if seed not in available:
                raise ValueError(f"{seed} is not in the study at {out} (it has {available}); rerun the run stage")
            start = time.perf_counter()
            analyze_seed(out, seed, draw=not args.no_seed_figures, n_boot=n_boot)
            log.info("analyze %s: %.1f min", seed, (time.perf_counter() - start) / 60)

    if "aggregate" in args.stages:
        from tools.xplain_rm.semantic_ablation.reporting import aggregate
        start = time.perf_counter()
        aggregate(out, seeds, n_boot=n_boot)
        log.info("aggregate over %d seeds: %.1f min", len(seeds), (time.perf_counter() - start) / 60)
    log.info("done: %s", os.path.abspath(out))


if __name__ == "__main__":
    main()
