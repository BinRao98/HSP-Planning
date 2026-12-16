# HSP Planning

This repository contains the released HSP planning model for nuPlan. The implementation includes the HSP model, trainer, planner, preference feature extractor, and hierarchical planning decoder.

This release covers the nuPlan planning pipeline. Dataset-specific preprocessing
and evaluation code for the trajectory-prediction benchmarks is not included.

## Project layout

- `src/models/hsp/hsp_model.py` contains the planning model.
- `src/models/hsp/hsp_trainer.py` contains training losses and metrics.
- `src/models/hsp/modules/agent_predictor.py` predicts surrounding-agent trajectories and extracts preference features.
- `src/models/hsp/modules/hspp.py` scores candidate ego trajectories with the HSP utility model.
- `src/planners/hsp_planner.py` runs closed-loop nuPlan planning.
- `config/` contains the training and simulation configurations.
- `train_hsp.sh` launches training.
- `sim_hsp.sh` launches simulation.

## Environment and data

The nuPlan dataset is distributed by the nuScenes team under its own terms. It is not included in this repository and must be downloaded from the [official nuPlan download page](https://www.nuscenes.org/nuplan#download). The maps and database files must be obtained separately and stored according to the nuPlan devkit layout.

Create the environment and install the tested nuPlan devkit revision with

```bash
conda env create -f environment.yml
conda activate hsp
git clone https://github.com/motional/nuplan-devkit.git
git -C nuplan-devkit checkout e9241677997dd86bfc0bcd44817ab04fe631405b
pip install -e ./nuplan-devkit
```

The devkit is an external dependency and is excluded from this repository. The
commit above is the revision used for the release.

Set the paths before running any command. `NUPLAN_DATA_ROOT` should contain the `nuplan-v1.1` directory, `NUPLAN_MAPS_ROOT` should contain the map files, and `NUPLAN_EXP_ROOT` is a writable directory for logs, checkpoints, and generated cache files.

```bash
export NUPLAN_DATA_ROOT=/path/to/nuplan/dataset
export NUPLAN_MAPS_ROOT=/path/to/nuplan/dataset/maps
export NUPLAN_EXP_ROOT=/path/to/nuplan/experiments
export WS="$NUPLAN_EXP_ROOT"
export PYTHONPATH="$PYTHONPATH:$(pwd)"
```

The expected dataset directories are `NUPLAN_DATA_ROOT/nuplan-v1.1/splits/trainval` for training and `NUPLAN_DATA_ROOT/nuplan-v1.1/splits/test` for challenge evaluation. Refer to `nuplan-devkit/docs/dataset_setup.md` for the complete directory layout and the dataset license terms.

The shell scripts default to eight GPUs. Set `GPU_IDS` to a smaller list when running on a different machine.

The released code was checked on Ubuntu 20.04 under WSL2 with Python 3.9.21,
PyTorch 1.12.1+cu116, PyTorch Lightning 2.0.1, and the nuPlan devkit commit
listed above.

## Demo

Download the official nuPlan [mini split](https://www.nuscenes.org/nuplan#download)
and follow the dataset license terms. The dataset is not redistributed in this
repository.

After installing the environment and setting the dataset paths, download the
checkpoint and run the one-scenario demo.

```bash
mkdir -p checkpoints
wget -O checkpoints/hsp_inference.ckpt \
  https://huggingface.co/datasets/abin1234/HSP/resolve/main/hsp_inference.ckpt
CKPT_ROOT="$PWD/checkpoints" CKPT_N=hsp_inference \
  BUILDER=nuplan_challenge FILTER=mini_demo_scenario bash sim_hsp.sh
```

A successful run writes simulation logs and aggregated metric files below
`NUPLAN_EXP_ROOT`. The repository also includes a qualitative planning rollout
video.

<video controls width="640">
  <source src="https://raw.githubusercontent.com/BinRao98/HSP-Planning/master/assets/hsp_planning_example.mp4" type="video/mp4">
</video>

On a desktop with an NVIDIA GPU, environment installation typically takes
30–60 minutes, excluding dataset downloads and feature-cache generation. The
one-scenario demo typically takes 5–10 minutes after the environment and data
are ready. Actual times depend on the network connection and hardware.

## Feature cache

The feature cache is derived from the downloaded nuPlan database and map files. It is intentionally excluded from the repository because it can be very large. Generate it once before training.

```bash
python run_training.py py_func=cache +training=train_hsp \
  scenario_builder=nuplan \
  cache.cache_path=/path/to/feature_cache \
  cache.cleanup_cache=true
```

The same cache can be reused by setting `CACHE_PATH` in `train_hsp.sh`. Cache generation uses the feature builder configuration shipped in this repository, so it should be regenerated when that configuration changes.

## Training

Set the dataset paths in the shell environment and generate the cache before running

```bash
bash train_hsp.sh
```

The surrounding-agent predictor uses a single trajectory mode in the nuPlan planning pipeline. The planning decoder still produces multiple ego candidate trajectories.

## Simulation

Place a trained checkpoint in a directory outside the repository. Set `CKPT_ROOT`, `CKPT_N`, `BUILDER`, and `FILTER` in `sim_hsp.sh`, then run

```bash
CKPT_ROOT=/path/to/checkpoints CKPT_N=last \
  BUILDER=nuplan_challenge FILTER=mini_demo_scenario bash sim_hsp.sh
```

The simulation planner can combine the learned candidate score with the nuPlan rule-based trajectory evaluator and emergency-braking safety check when those options are enabled in the configuration.

For a small smoke test, use the official mini split with `FILTER=mini_demo_scenario`. For benchmark evaluation, use the split and scenario filter required by the experiment. Simulation logs and aggregated metrics are written below `NUPLAN_EXP_ROOT`.

## Checkpoint

Download: [hsp_inference.ckpt](https://huggingface.co/datasets/abin1234/HSP/resolve/main/hsp_inference.ckpt)

## License and citation

This project is released under the Apache License 2.0. The nuPlan devkit and
other dependencies retain their own licenses. Cite the accompanying HSP paper
when using this code.
