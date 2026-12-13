# HandLoop
**Refining 3D Hand Motion with a Trajectory World Model**

[Project page](https://junzhou-chen.github.io/HandLoop/) · [Training guide](TRAINING.md) · [Model weights (coming soon)](https://github.com/Junzhou-Chen/HandLoop/releases)

HandLoop uses motion history and image evidence to refine 3D hand pose from egocentric video. A trajectory world model learns to restore noisy hand states and predict possible future motions. At each frame, the current pose guides a new query of HaWoR image features. Two rounds of refinement produce the hand state carried into the next frame.

[![HandLoop framework showing trajectory pretraining, state-guided image queries and the feedback loop across frames.](docs/assets/handloop-framework.png)](docs/assets/handloop-framework.png)

This initial release includes the trajectory model, the HaWoR integration, and both training stages. The training guide describes the inputs and external assets for each stage.

The HandLoop source code is available under the [MIT License](LICENSE). HaWoR and MANO are obtained separately under their respective terms.
