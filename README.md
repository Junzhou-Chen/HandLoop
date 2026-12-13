# HandLoop
**Refining 3D Hand Motion with a Trajectory World Model**

[Project page](https://junzhouchen.com/HandLoop/) · [Training guide](TRAINING.md) · [Model weights (coming soon)](https://github.com/Junzhou-Chen/HandLoop/releases)

HandLoop uses motion history and image evidence to refine 3D hand pose from egocentric video. A trajectory world model learns to restore noisy hand states and predict possible future motions. At each frame, the current pose guides a new query of HaWoR image features. Two rounds of refinement produce the hand state carried into the next frame.

[![RGB, ground truth and five reconstructions of three hand–object interactions. HandLoop is in the rightmost column.](docs/assets/reconstruction-comparison.webp)](docs/assets/reconstruction-comparison.webp)

Blue meshes show predictions. Orange outlines mark the projected ground truth. The [project page](https://junzhouchen.com/HandLoop/) also shows the tray occlusion example, the refinement loop, and the reconstructed wrist and fingertip trajectories.

This initial release includes the trajectory model, the HaWoR integration, and both training stages. The training guide describes the inputs and external assets for each stage.

The HandLoop source code is available under the [MIT License](LICENSE). HaWoR and MANO are obtained separately under their respective terms.
