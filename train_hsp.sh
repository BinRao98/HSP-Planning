#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:?Set NUPLAN_DATA_ROOT to the nuPlan data directory}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:?Set NUPLAN_MAPS_ROOT to the nuPlan maps directory}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:?Set NUPLAN_EXP_ROOT to the experiment output directory}"
export WS="${WS:?Set WS to the nuPlan workspace root containing exp}"
export HYDRA_FULL_ERROR=1

GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

python run_training.py \
  py_func=train +training=train_hsp \
  lightning.trainer.params.strategy=ddp_find_unused_parameters_true \
  worker=single_machine_thread_pool \
  worker.max_workers="${WORKERS:-128}" \
  scenario_builder=nuplan \
  cache.use_cache_without_dataset=true \
  cache.cache_path="${CACHE_PATH:-$WS/exp/cache_hsp}" \
  data_loader.params.batch_size="${BATCH_SIZE:-32}" \
  data_loader.params.num_workers="${NUM_WORKERS:-8}" \
  lightning.trainer.params.val_check_interval=0.5 \
  lightning.trainer.params.precision=32 \
  lightning.trainer.checkpoint.save_top_k=-1 \
  lr="${LR:-1e-3}" \
  epochs="${EPOCHS:-25}" \
  warmup_epochs="${WARMUP_EPOCHS:-3}" \
  weight_decay="${WEIGHT_DECAY:-0.0001}" \
  data_loader.datamodule.train_fraction=1.0 \
  data_loader.datamodule.val_fraction=1.0 \
  data_loader.datamodule.test_fraction=1.0 \
  +custom_trainer.mul_ade_loss=[] \
  +custom_trainer.max_horizon=10 \
  +custom_trainer.dynamic_weight=false \
  +custom_trainer.init_weights=[1.0,1.0,1.0,1.0,1.0,1.0] \
  +custom_trainer.wavelet=['cgau1','constant','haar','constant'] \
  +model.wtd_with_history=false \
  +custom_trainer.wtd_with_history=false \
  model.cat_x=true \
  model.ref_free_traj=true \
  model.future_steps=80 \
  model.num_modes=12 \
  +custom_trainer.use_contrast_loss=true \
  model.use_hidden_proj=true \
  +custom_trainer.learning_output='position' \
  +custom_trainer.time_decay=false \
  +custom_trainer.time_norm=true \
  +custom_trainer.use_dwt=false \
  +custom_trainer.approximation_norm=false \
  +model.multihead_decoder=false \
  model.recursive_decoder=false \
  +model.residual_decoder=false \
  +model.independent_detokenizer=false
