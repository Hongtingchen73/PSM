# Interface guide

## Python classifier

Import the classifier with `from PSM import PSM`. It accepts a matrix of extracted features with one row per sample and an integer label for each training row.

| Operation | How to use it |
| --- | --- |
| Set up | Create `PSM(input_dim, config, devices)`, then call `bind_data(data)`. Set `input_dim` to the feature width and supply the ordered class names in `data.class_ids`. |
| Learn a stage | Call `fit(x, y, stage, boundaries)` with features and labels for the new classes. Start at stage 0 and keep the same class boundaries across stages. |
| Calibrate and predict | Call `calibrate_initial(x_val, y_val)` once after stage 0 and before fitting the next stage. Use `scores(x)` to get one score per seen class and `column_labels()` to map score columns to labels. |
| Save and restore | Export a fitted classifier with `state_dict()`. Restore it with `load_state_dict(state)` on a classifier with the same feature width. |

## Experiment runner

From the parent directory of `PSM`, use the commands below to view the options for fitting all four stages or evaluating a saved stage.

```sh
python -m PSM.run train --help
python -m PSM.run test --help
```

Training writes stage checkpoints and metrics to a new `--output-dir`. For evaluation, pass a stage checkpoint with `--model` and choose a new output directory.

The full experiment requires the SAR-VSA images, the matching encoder weights, and the original manifests at `protocol/class_order.json`, `protocol/image_hashes.json`, and `vendor/source.json` with its listed files. These paths are relative to the repository root. The images, weights, and three manifests are external to this release.
