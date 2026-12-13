<h1 align="center">HandLoop</h1>
<p align="center"><strong>Refining 3D Hand Motion with a Trajectory World Model</strong></p>
<p align="center">
  <a href="https://junzhouchen.com/HandLoop/">Project page</a> ·
  <a href="TRAINING.md">Training guide</a> ·
  <a href="https://github.com/Junzhou-Chen/HandLoop/releases">Model weights (coming soon)</a>
</p>

[![A hand reaches beneath a tray. The upper panel shows the ambiguity in a single image. The lower panel shows how HandLoop revisits the image using motion history.](docs/assets/tray-refinement.webp)](docs/assets/tray-refinement.webp)

When a tray hides the fingertips, several 3D poses can fit the same image. HandLoop uses the preceding motion to refine the current pose, then projects the updated joints back into the image to gather fresh visual evidence. At inference, it needs only RGB video.

## Method

[![The two stages of HandLoop, trajectory-only pretraining and joint adaptation with visual feedback.](docs/assets/handloop-method.webp)](docs/assets/handloop-method.webp)

1. **Learn from hand motion.** A trajectory world model learns to restore a corrupted current state from motion history and to predict a distribution over future trajectories.
2. **Refine a visual estimate.** Starting from HaWoR’s estimate, HandLoop samples image features around the projected joints and restores the resulting candidate. After two rounds, the refined state becomes part of the next frame’s motion history.

## Training

The [training guide](TRAINING.md) covers environment setup, input formats, external assets, and launch commands for both stages.

| Stage | Trainer | Configuration |
| --- | --- | --- |
| Trajectory pretraining | [train_probabilistic_twm.py](scripts/train_probabilistic_twm.py) | [motion.json](config/motion.json) |
| Joint visual training | [train_visual_joint.py](scripts/train_visual_joint.py) | [joint.json](config/joint.json) |

HandLoop code is released under the [MIT License](LICENSE). The visual frontend and hand model are available separately from [HaWoR](https://github.com/ThunderVVV/HaWoR) and [MANO](https://mano.is.tue.mpg.de/).

## Qualitative results

[![Three hand–object interactions with columns for RGB, ground truth, HaWoR, HaMeR, WiLoR, HandFlow and HandLoop.](docs/assets/reconstruction-comparison.webp)](docs/assets/reconstruction-comparison.webp)

Each row shows the same interaction across methods. Blue meshes show predictions, green meshes show ground truth, and orange contours mark its projection. HandLoop appears in the rightmost column.

<details>
<summary>Wrist and index-fingertip trajectories on HOT3D</summary>

[![Reconstructed wrist and index-fingertip paths compared with ground truth in 3D.](docs/assets/hot3d-trajectories.webp)](docs/assets/hot3d-trajectories.webp)

The red HandLoop trajectory follows the dashed black reference through changes of direction.

</details>
