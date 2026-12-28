Hosted FaceCheck uses the compact inference runtime with requirements.txt. For local image and video support install requirements-local.txt. For FaceCheck training use facecheck/requirements-training.txt.

# Deepfake detection

Facial deepfake screening for images and videos. The active detector is the original baseline CNN in `model/deepfake_model.keras`. Newer architectures can be trained later. They are not the deployed model.

This repository does not claim a detection rate. A sigmoid output is a model score until `calibrate.py` fits a calibrator on a real validation split.

## Status

| Item | State |
| --- | --- |
| Repository audit and baseline weight check | COMPLETED |
| Double-normalization fix for the saved CNN | COMPLETED and TESTED |
| Shared preprocessing, class mapping, decision schema | COMPLETED and TESTED |
| YuNet face gate, alignment, quality checks | COMPLETED and TESTED |
| Dataset manifest, identity split, video-frame expansion | COMPLETED and TESTED. No dataset is in the repo. |
| Transfer-learning builders | IMPLEMENTED BUT NOT TRAINED |
| Two-stage trainer, augmentation, evaluation, calibration code | IMPLEMENTED. Not run on labels. |
| Video sampling and aggregation | COMPLETED and TESTED on synthetic clips |
| Probability calibration | IMPLEMENTED. Not fitted. |
| Ensemble and temporal sequence model | Not deployed. No labeled gain to justify them. |
| Flask upload UI | COMPLETED |
| Original baseline weights | TRAINED by the upstream project. Sample count and epoch count were not saved. |
| Labeled accuracy, ROC-AUC, calibration error | BLOCKED. No labeled data in this workspace. |

Pytest on this machine: 45 passed (`python -m pytest`). That run does not measure detection accuracy.

## What the active model is

- File: `model/deepfake_model.keras` (Keras 3 zip, not a Git LFS pointer)
- Saved: 2026-12-06 with Keras 3.15.1
- Loaded here with TensorFlow 2.22.1 and Keras 3.16.0
- Input: `(None, 224, 224, 3)` float32 RGB, pixels about 0–255
- Graph: `Rescaling(1/255)` → Conv 32 → pool → Conv 64 → pool → Conv 128 → pool → Flatten → Dense 128 → Dropout 0.5 → Dense 1 sigmoid
- Parameters: 11,169,089
- Class mapping used at inference: REAL = 0, FAKE = 1
- Input mode: `full_image`. Face detection does not crop the tensor this model scores.

The class mapping comes from the original training script (`class_names = ["REAL", "FAKE"]`, `label_mode = "binary"`). The weight file does not store class names. It was not re-checked on the original labels, because that dataset is not here. Predictions were not reversed.

Adam optimizer slots are present, so `fit` was called. The archive does not record how many samples or epochs that run used. Those numbers are unknown.

## Root cause of the old inference bug

`train_model.py` fed 0–255 images into a model that already contains `Rescaling(1/255)`. `detect.py` divided by 255 again. Textured input must be RGB float32 in the 0–255 range. See `reports/root_cause.md` and `reports/baseline_probe.json`.

Constant images (black, white, gray, red) score 0.43138062953948975 either way. That does not mean the bug is harmless. Seeded noise scores 0.0006212779553607106 with the corrected input and 0.43138062953948975 after the extra division. Absolute difference: 0.43075935158412904. These are synthetic sigmoid outputs, not accuracy.

## Decisions

| Result | Meaning |
| --- | --- |
| REAL | Score is on the real side of the current threshold |
| DEEPFAKE | Score is on the manipulated side of the current threshold |
| INCONCLUSIVE | A face was found but the evidence is not usable, or the score sits between unequal thresholds |
| NO_FACE | No usable face. The image is not labeled REAL |
| INVALID_MEDIA | The file could not be read |

Shipped thresholds are 0.5 and 0.5 because training used balanced binary cross-entropy. `model/thresholds.json` is marked uncalibrated. The UI calls the number an uncalibrated model score.

Ordinary edits and beauty filters are not treated as deepfakes. Full-image synthetic sets such as GenImage and CIFAKE stay out of the face task unless you pass `--include-synthetic`.

## Run the application (PowerShell)

```powershell
cd C:\Users\Jeffy\Projects\DeepFake-Detection-Using-Vision-AI
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
$env:FLASK_DEBUG = "0"
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000/`. `GET /health` reports whether the weight file is present. It does not load the network.

Useful environment variables: `PORT`, `DEEPFAKE_MODEL`, `MAX_VIDEO_SECONDS` (default 180), `VIDEO_SAMPLE_FPS` (default 2), `MAX_SAMPLED_FRAMES` (default 32).

Uploads are stored under a random name and deleted after the request. The limit is 100 MB. Accepted types: jpg, jpeg, png, mp4, avi, mov.

## Dataset

Nothing here downloads FaceForensics++, Celeb-DF v2, DFDC, DeeperForensics-1.0, WildDeepfake, GenImage, or CIFAKE. Those collections are request- or license-gated. Confirm the publisher terms before you copy them locally.

```powershell
.\.venv\Scripts\python.exe prepare_dataset.py --show-access
.\.venv\Scripts\python.exe prepare_dataset.py --input dataset\raw --output dataset\manifest.csv --report reports\dataset_quality.json
```

Generic layout:

```text
dataset/raw/<dataset-name>/REAL/
dataset/raw/<dataset-name>/FAKE/
```

FaceForensics++ style trees:

```powershell
.\.venv\Scripts\python.exe prepare_dataset.py --layout ff++ --input D:\datasets\FaceForensics++ --output dataset\manifest.csv --report reports\dataset_quality.json
```

The split is about 70% train, 15% validation, 15% test, grouped by dataset and source video or identity. Frames from one video stay in one split. Exact and near-duplicate images are removed. Videos are expanded to frames under `dataset/frames/` before the split, and those frames keep one `source_video_id`.

Optional metadata CSV columns: `filepath`, `identity_id`, `source_video_id`, `dataset_name`, `manipulation_type`, `label`.

Reserve a dataset with `--external-dataset name`. That name is held out of train and validation.

## Train

Do not run this until a real manifest exists. The trainer writes no file when training or validation has zero loadable images. It does not replace `model/deepfake_model.keras` unless you pass `--replace-active`, which first copies the current file to `model/rollback/`.

```powershell
.\.venv\Scripts\python.exe train_model.py --manifest dataset\manifest.csv --architecture efficientnetv2b0 --weights imagenet --batch-size 8 --output model\checkpoints\efficientnetv2b0.keras
```

`--weights none` builds an untrained network. Do not deploy it.

Stage 1 freezes the backbone (default 8 epochs, learning rate 0.001). Stage 2 unfreezes the last 30 layers, keeps BatchNorm frozen, and continues at learning rate 1e-5 for up to 40 epochs. Early stopping restores the best weights. History goes to `reports/training_history.csv`. TensorBoard is used only when the `tensorboard` package imports. It is not installed in the tested environment, so that callback is skipped.

CPU is the path on this Windows machine. TensorFlow 2.22 reports no GPU here. Native Windows TensorFlow builds do not use the GPU. Use the Colab notebook for a GPU, or WSL2.

```powershell
.\.venv\Scripts\python.exe train_model.py --help
```

Other architectures: `baseline`, `xception`, `convnext_tiny`, `mobilenetv3`.

Preprocessing follows the graph:

- Baseline, EfficientNetV2-B0, MobileNetV3, ConvNeXt-Tiny: RGB float32, about 0–255. The network normalizes internally. ConvNeXt `preprocess_input` in Keras 3.16 does nothing, so it is not applied.
- Xception: `(pixel / 127.5) - 1`.

Transfer training defaults to aligned faces. The saved baseline stays full-frame. Do not score aligned crops with the baseline and treat that as an improvement. That domain shift is not measured.

## Evaluate and calibrate

```powershell
.\.venv\Scripts\python.exe evaluate.py --probe
.\.venv\Scripts\python.exe evaluate.py --manifest dataset\manifest.csv --split test
.\.venv\Scripts\python.exe calibrate.py --manifest dataset\manifest.csv --method temperature
```

`evaluate.py` refuses train and validation unless you pass `--allow-nontest`. That flag is not a held-out result. With no manifest, the command writes `reports/evaluation_metrics.json` with status `blocked` and does not invent metrics.

`calibrate.py` fits nothing unless the validation split has at least 30 scored samples of each class. Temperature scaling, Platt scaling, and isotonic regression are implemented. Isotonic regression needs at least 50 samples.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe test.py
```

`test.py` prints the TensorFlow and OpenCV versions, then runs pytest. PyTorch is not required.

## Google Colab

`notebooks/train_colab.ipynb` installs dependencies, prepares a local folder, trains EfficientNetV2-B0 into `/content/model/candidates/`, then calibrates and evaluates. It does not download a gated dataset and it does not pass `--replace-active`.

## Layout

```text
app.py  config.py  detect.py  train_model.py  evaluate.py
prepare_dataset.py  calibrate.py  test.py  requirements.txt
src/          preprocessing, faces, dataset, models, image and video decisions
model/        deepfake_model.keras, metadata, thresholds, YuNet ONNX
tests/        preprocessing, labels, image, video, calibration, API, dataset
reports/      probe, comparison, blocked evaluation
templates/    static/    notebooks/train_colab.ipynb
```

`dataset/`, virtualenvs, uploads, and `model/checkpoints`, `model/candidates`, and `model/rollback` are gitignored. The `.keras` weight stays on Git LFS.

## Limitations

- No labeled photographs or videos were available, so false-positive rate, false-negative rate, ROC-AUC, and calibration error are not measured.
- The 0.5 threshold and the video segment rule (mean at least 0.65 across 3 frames) are engineering defaults. `policy_validated` is false.
- Forensic FFT features and model ensembles are not on the decision path.
- Grad-CAM is optional and shows attention. It does not prove manipulation. It was not exercised on a real face in this workspace.
- This is a facial-manipulation screen. It is not a general AI-image detector.
- Beauty filters, blur, lighting, missing metadata, and compression are not treated as proof of a deepfake.
