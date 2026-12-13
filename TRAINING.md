# Training HandLoop

Run the commands below from the repository root in a Linux CUDA environment. The reference training environment used PyTorch 2.10.0, CUDA 13.0, Mamba 2.3.2.post1 and causal-conv1d 1.7.0. Install CUDA-compatible builds of PyTorch, Mamba and causal-conv1d, then install NumPy, SciPy, SMPL-X and the Python dependencies of the HaWoR frontend. Both trainers use `torchrun`. W&B tracking is disabled by default.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/train_probabilistic_twm.py --help
python scripts/train_visual_joint.py --help
```

## Inputs

- **Motion.** Supply a train/validation manifest in `inputs/motion.json` pointing to prepared single-hand sequences. Each state contains wrist position in metres, the root rotation and 15 local finger rotations. Each rotation stores the first two matrix columns, for 99 values in total. Sequences also supply timestamps, availability of labels, handedness and MANO shape. The [trajectory reader](src/handloop/data/trajectory.py) defines the file layout. The reference configuration lists the expected training sources.
- **MANO.** Place compatible SMPL-X-readable `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` in `assets/mano/`. The shape check below verifies that each motion source used the same assets and records its left-hand shape convention. Obtain the files from [MANO](https://mano.is.tue.mpg.de/).
- **RGB.** Joint training reads `inputs/rgb.json`, a prepared recording-level manifest with train/validation splits, image paths and per-frame reference files. Each reference specifies crop boxes, timestamps, camera calibration, hand state, 3D landmarks and validity masks. See the [RGB reader](src/handloop/data/visual_rgb.py) for keys, shapes, units and landmark order.
- **HaWoR.** Place the official checkout in `assets/HaWoR/` and its released checkpoint and config in `assets/hawor/` as `hawor.ckpt` and `model_config.yaml`. Keep the official mean parameters inside the checkout. The bridge expects [HaWoR revision 66c7d41](https://github.com/ThunderVVV/HaWoR/tree/66c7d4108d58a716deccd192cb7645170cdc7bd7).

## 1. Pretrain the trajectory world model

This stage takes numerical trajectories, constructs corrupted observations, and learns current-state restoration and a mixture distribution over 60 future steps. The supplied configuration uses one GPU and gradient accumulation. Run the shape check on your prepared inputs before launching the trainer.

```sh
python scripts/audits/audit_twm_shape_contract.py \
  --manifest inputs/motion.json --mano-models assets/mano \
  --output inputs/shape_contract.json

torchrun --standalone --nproc-per-node=1 scripts/train_probabilistic_twm.py \
  --manifest inputs/motion.json --config config/motion.json \
  --output runs/motion --code-version "$(git rev-parse HEAD)"
```

## 2. Train with visual feedback

The joint stage initializes from the motion checkpoint, applies two rounds of state-guided visual refinement, and interleaves RGB batches with motion replay. The supplied configuration uses two GPUs. Use the same motion manifest and MANO assets as in stage 1.

```sh
torchrun --standalone --nproc-per-node=2 scripts/train_visual_joint.py \
  --config config/joint.json --output runs/joint \
  --source-manifest inputs/rgb.json --motion-manifest inputs/motion.json \
  --twm-checkpoint runs/motion/latest.pt --mano-models assets/mano \
  --hawor-root assets/HaWoR --hawor-checkpoint assets/hawor/hawor.ckpt \
  --hawor-config assets/hawor/model_config.yaml --code-version "$(git rev-parse HEAD)"
```

The trainers write `latest.pt` and validation-selected `best.pt` in the corresponding output directory. To continue a run, repeat its launch command with `--resume runs/motion/latest.pt` or `--resume runs/joint/latest.pt` as appropriate.
