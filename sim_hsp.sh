#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:?Set NUPLAN_DATA_ROOT to the nuPlan data directory}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:?Set NUPLAN_MAPS_ROOT to the nuPlan maps directory}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:?Set NUPLAN_EXP_ROOT to the experiment output directory}"
export WS="${WS:?Set WS to the nuPlan workspace root containing exp}"
export HYDRA_FULL_ERROR=1

export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3,4,5,6,7}"

PLANNER=hsp_planner
CKPT_ROOT="${CKPT_ROOT:?Set CKPT_ROOT to the checkpoint directory}"
CKPT_N="${CKPT_N:-last}"
BUILDER="${BUILDER:-nuplan_challenge}"
FILTER="${FILTER:-test14-hard}"
CHALLENGE="${CHALLENGE:-closed_loop_reactive_agents}"

python run_simulation.py \
  +simulation="$CHALLENGE" \
  planner="$PLANNER" \
  scenario_builder="$BUILDER" \
  scenario_filter="$FILTER" \
  verbose=true \
  distributed_mode=LOG_FILE_BASED \
  experiment_uid="$PLANNER/$FILTER" \
  worker=ray_distributed \
  worker.use_distributed=true \
  number_of_gpus_allocated_per_simulation="${GPU_FRACTION:-0.25}" \
  planner.$PLANNER.planner_ckpt="$CKPT_ROOT/$CKPT_N.ckpt" \
  planner.$PLANNER.rule_based_evaluator=true \
  planner.$PLANNER.planner.cat_x=true \
  planner.$PLANNER.planner.ref_free_traj=true \
  planner.$PLANNER.planner.use_hidden_proj=true \
  planner.$PLANNER.planner.num_modes=12 \
  planner.$PLANNER.planner.future_steps=80 \
  planner.$PLANNER.planner.recursive_decoder=false \
  +planner.$PLANNER.planner.multihead_decoder=false \
  +planner.$PLANNER.planner.wtd_with_history=false \
  +planner.$PLANNER.planner.independent_detokenizer=false
