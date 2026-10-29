#!/bin/bash
# The current RM_TEST experiments, in separate terminals (run_RM_test.sh lines; finished seeds are skipped):
#   LINES_COPY=1 bash run_rmt_test.sh   the RMt (policy init + KL) with group C's unlabelled pairs added,
#                                       scorer-labelled: on the pretrain clips (AEGIS_C_rmt_only_pretrain_all_policy_kl)
#                                       and on all real clips (AEGIS_C_rmt_only_real_all_policy_kl); draws the data
#                                       figure
#   LINES_COPY=2 bash run_rmt_test.sh   the RMt pretrain + demo clips line with the critic calibration, on that line's
#                                       reward models (RL only, AEGIS_C_rmt_only_real_policy_kl_calib), and Pure RL
#                                       (Extrinsic only) with the RM lines' KL penalty (AEGIS_Ext_only_kl); draws the
#                                       calib figure
# Prepare the data first (copy 1; copy 2 needs no new data):
#   PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs --exclude_tries 3
#   PYTHONPATH=./ python3 -m semantic_prefs.compose all_pairs
#   LINES_COPY=3 bash run_rmt_test.sh   RMt pretrain + demo all clips with the critic calibration (its reward models)
#   LINES_COPY=4 bash run_rmt_test.sh   RMt pretrain + demo all clips, scored pairs in both orders (compose all_pairs
#                                       --mirror --name real_all_mirror first); both draw the real_all figure
#   LINES_COPY=5 bash run_rmt_test.sh   the candidate default: RMt pretrain + demo all clips, scored pairs in both
#                                       orders, with the critic calibration (reward models of its own, trained after the
#                                       validation-loss fix; data of copy 4); draws the real_all figure
# The one-at-a-time sweep around the candidate default (each line its default with one change, reward models of its
# own; data of copy 4):
#   LINES_COPY=6 bash run_rmt_test.sh   rm_rew_coef 0.005 and 0.02 (default 0.01) and an RM ensemble of 5 (default 3);
#                                       draws the sweep_rm figure
#   LINES_COPY=7 bash run_rmt_test.sh   kl_coef 0.05 and 0.2 (default 0.1); draws the sweep_kl figure
# e.g. terminal 1: copy 5, then copy 7; terminal 2: copy 6.
#   LINES_COPY=8 / 9 bash run_rmt_test.sh   the sweep's second round, one copy per terminal: rm_rew_coef 0.02 + kl_coef 0.05
#                                       and rm_rew_coef 0.1 / rm_rew_coef 0.05 and 0.05 + kl_coef 0.05; both draw sweep_rmcoef
#                                       and sweep_combo
#   LINES_COPY=10 / 11 bash run_rmt_test.sh   rm_rew_coef 0.2 / 0.5, one per terminal; both draw sweep_rmcoef
#   LINES_COPY=12 bash run_rmt_test.sh   the RL Oracle's seed 7 with a redrawn pretraining (REDRAW_SEEDS=7); run it first
#   LINES_COPY=13 / 14 bash run_rmt_test.sh   the final data figure's lines at the locked configuration, one copy per
#                                       terminal (with the seed-7 runs of Pure RL and of pretrain + demo all clips)
#   LINES_COPY=15 / 16 bash run_rmt_test.sh   the drift-prevention ablation around the locked configuration, one copy
#                                       per terminal: 15 = random RM init, with and without KL, and with no measures
#                                       (reward models of its own, shared by the three); 16 = no KL, fixed KL and no
#                                       critic calibration (on the locked line's reward models); both draw ablation
set -e
case "${LINES_COPY:-}" in
  1) RUN_LINES="rmt_only_pretrain_all_policy_kl rmt_only_real_all_policy_kl" FIGURES="data" bash run_RM_test.sh ;;
  2) REDRAW_SEEDS=7 RUN_LINES="rmt_only_real_calib_policy_kl ext_only_kl" FIGURES="calib" bash run_RM_test.sh ;;
  3) RUN_LINES="rmt_only_real_all_calib_policy_kl" FIGURES="real_all" bash run_RM_test.sh ;;
  4) RUN_LINES="rmt_only_real_all_mirror_policy_kl" FIGURES="real_all" bash run_RM_test.sh ;;
  5) RUN_LINES="rmt_only_real_all_mirror_calib_policy_kl" FIGURES="real_all" bash run_RM_test.sh ;;
  6) RUN_LINES="rmt_sweep_rmcoef0005 rmt_sweep_rmcoef002 rmt_sweep_ens5" FIGURES="sweep_rm" bash run_RM_test.sh ;;
  7) RUN_LINES="rmt_sweep_kl005 rmt_sweep_kl02" FIGURES="sweep_kl" bash run_RM_test.sh ;;
  8) RUN_LINES="rmt_sweep_rmcoef002_kl005 rmt_sweep_rmcoef01" FIGURES="sweep_rmcoef sweep_combo" bash run_RM_test.sh ;;
  9) RUN_LINES="rmt_sweep_rmcoef005 rmt_sweep_rmcoef005_kl005" FIGURES="sweep_rmcoef sweep_combo" bash run_RM_test.sh ;;
  10) RUN_LINES="rmt_sweep_rmcoef02" FIGURES="sweep_rmcoef" bash run_RM_test.sh ;;
  11) RUN_LINES="rmt_sweep_rmcoef05" FIGURES="sweep_rmcoef" bash run_RM_test.sh ;;
  # The final data figure (seed 7 redrawn): 12 = the RL Oracle's seed 7 first (pretraining + training), then 13 and 14
  # in two terminals (each line's seed 7 starts from the redrawn checkpoint; finished seeds are skipped)
  12) REDRAW_SEEDS=7 SEEDS=7 RUN_LINES="oracle" FIGURES="data" bash run_RM_test.sh ;;
  13) REDRAW_SEEDS=7 RUN_LINES="rmt_final_pretrain rmt_final_pretrain_all ext_only" FIGURES="data" bash run_RM_test.sh ;;
  14) REDRAW_SEEDS=7 RUN_LINES="rmt_final_real rmt_sweep_rmcoef01" FIGURES="data" bash run_RM_test.sh ;;
  # The drift-prevention ablation (seed 7 redrawn, as the locked line it is compared with)
  15) REDRAW_SEEDS=7 RUN_LINES="rmt_abl_random_init rmt_abl_random_init_no_kl rmt_abl_none" FIGURES="ablation" \
      bash run_RM_test.sh ;;
  16) REDRAW_SEEDS=7 RUN_LINES="rmt_abl_no_kl rmt_abl_fixed_kl rmt_abl_no_calib" FIGURES="ablation" \
      bash run_RM_test.sh ;;
  *) echo "Set LINES_COPY=1 (pretrain all clips and pretrain + demo all clips) or 2 (the critic calibration and Pure \
RL + KL), 3 (pretrain + demo all clips with the critic calibration), 4 (with the scored pairs mirrored), 5 (with both: \
the candidate default), 6 (its sweep: rm_rew_coef and the RM ensemble) or 7 (its sweep: kl_coef), 8 or 9 (its second round, one per terminal), 10 or 11 (rm_rew_coef 0.2 / 0.5), 12 (the RL Oracle's seed 7, redrawn), then 13 and 14 (the final data figure), 15 and 16 (the drift-prevention ablation); e.g. terminal 1: 5 \
then 7, terminal 2: 6"; \
exit 1 ;;
esac
