# VIPER Crack Detection Module

AI module of **VIPER** (Visual and Infrared Pipeline Evaluation Rover), a college engineering project.
It classifies a single image as **CRACK** or **NO_CRACK**.

> **Status: working prototype trained on generic concrete-crack images (SDNET2018). Not validated for real-world pipe inspection.**
> Do not use this model to make decisions about real pipes. See "Limitations" below.

## What it does

- Trains a MobileNetV3-Small (pretrained on ImageNet, transfer learning) as a binary crack classifier.
- Evaluates it on a held-out test set and saves metrics and plots.
- Predicts on one image from the command line or from a Streamlit dashboard.
- Runs locally on a normal Windows laptop (CPU is enough). No paid or cloud services.

This README contains no result numbers on purpose. All numbers come from files written by the scripts
(`outputs/metrics.json` and the plots), so they always match the model you actually trained.

## Project structure

```
app/streamlit_app.py     Streamlit dashboard (UI only)
src/config.py            All settings in one place
src/prepare_dataset.py   SDNET2018 -> train/val/test split with leakage checks
src/dataset.py           Dataset, augmentation, DataLoaders
src/preprocessing.py     Image loading and the shared resize/normalise step
src/model.py             MobileNetV3-Small, checkpoint save/load
src/train.py             Two-phase transfer-learning training
src/evaluate.py          Threshold tuning, test metrics, plots
src/predict.py           Predictor class and command-line prediction
src/utils.py             Seeding, device selection, small helpers
tests/                   pytest tests (synthetic data only)
models/best_model.pt     Saved best model (created by training)
outputs/                 history.json, threshold.json, metrics.json, plots
```

## Installation (Windows PowerShell)

Run these from the project folder. Python 3.10 or newer is recommended.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

If PowerShell blocks activation, run this first (it only affects the current window):

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

For an NVIDIA GPU, use the install selector at https://pytorch.org instead of the CPU line above.
The first time the model is built, PyTorch downloads the ImageNet pretrained weights (free, then cached).

## Dataset: SDNET2018

1. Download SDNET2018 from Utah State University: https://digitalcommons.usu.edu/all_datasets/48 (DOI 10.15142/T3TD19).
2. Unzip it (the download contains a zip inside a zip). You need a folder containing `D`, `P` and `W`.
   Each holds a cracked folder (`CD`, `CP`, `CW`) and an uncracked folder (`UD`, `UP`, `UW`).
   Keep it outside OneDrive.
3. Create the train/validation/test split:

```
python -m src.prepare_dataset --source "C:/datasets/SDNET2018/data" --output C:/datasets/viper_split
```

Use `--help` to see all options. Make sure `DATA_DIR` in `src/config.py` points to the output folder.

The prepared folder has this layout (any other dataset with the same layout also works):

```
train/crack  train/no_crack
val/crack    val/no_crack
test/crack   test/no_crack
split_manifest.csv
```

### How data leakage is prevented

SDNET2018 is made of small 256x256 patches cut from a limited number of larger photos. Patches from one photo look
very similar, so a random split would put near-copies in both training and test and inflate the scores.
The split is therefore made **by source photo** (group id = surface letter + photo number, for example `D/7001`),
so every photo lands in exactly one split. The script also checks for exact duplicate files and runs a leakage check
at the end (it must print PASS). The group rule depends on the SDNET2018 file naming, so a different dataset needs its
own grouping rule.

## Run the pipeline

```
python -m src.train --max-per-class 500     # optional quick trial first
python -m src.train                          # full training (can take hours on a CPU)
python -m src.evaluate --tune-threshold      # run once; uses the test set
python -m src.predict --image "path/to/image.jpg"
streamlit run app/streamlit_app.py           # opens http://localhost:8501
python -m pytest -q                          # run all tests
```

Notes:
- Training uses the training split only. The best model is chosen by validation crack F2 (a score that favours recall).
- `evaluate --tune-threshold` picks the decision threshold on the **validation** set, then evaluates the **test** set once.
  Do not re-run it repeatedly to improve the numbers, and never tune the threshold on the test set.
- Training and evaluation overwrite `models/best_model.pt` and the files in `outputs/`. Copy them first if you want to keep an older run.

## Reading the results

Crack is the positive class.

- **Recall (crack):** of the real cracks, how many were found. This is prioritised, because a missed crack is the worst error.
- **Precision (crack):** of the images flagged as cracks, how many really were. Low precision means many false alarms.
- **F1:** a single balance of precision and recall. **F2** weights recall more heavily and is used to select the best model.
- **Confusion matrix:** counts of true cracks found, cracks missed, false alarms and correct rejections.
- **ROC-AUC / PR-AUC:** how well the scores rank cracks above non-cracks, independent of the threshold.
- **Accuracy alone is misleading.** Most images contain no crack, so accuracy can look fine while cracks are missed, or look poor when the threshold is set low to catch more cracks.

### The threshold is a trade-off

A lower threshold finds more cracks but raises more false alarms; a higher one does the opposite. The saved threshold is
chosen to reach the recall target in `src/config.py` (`TARGET_VAL_RECALL`) on validation data. You can change it in the
dashboard slider, with `--threshold` on the command line, or in `config.py`. The metrics in the dashboard are computed at the
saved threshold only.

### About "confidence"

The confidence shown is the model's softmax score for the predicted class. It is an **uncalibrated model score, not a
verified probability** of a crack. Calibration has not been implemented or evaluated.

## Assumptions

- SDNET2018 patches are grouped by the number before the first dash in the file name (confirmed for this download).
- One image gets one label, even if the image is large and the crack is small.
- The decision is binary only. The model does not locate or measure cracks.
- Images are resized to 224x224 and normalised with ImageNet statistics, identically in training and inference.

## Limitations and risks

- **Domain shift (biggest risk).** SDNET2018 shows concrete bridge decks, walls and pavements photographed outdoors.
  Pipes differ: curved surfaces, wide-angle lenses, rover lighting, wet or dirty surfaces, joints and seams, other materials.
  Good scores on SDNET2018 do not imply good performance on pipes.
- **Class imbalance.** Cracked images are a small share of the dataset. Class weights are used in training.
- **Limited source photos.** The dataset comes from only a few hundred original photos, so the validation and test sets
  contain few photos each. Results are real but noisy and have no error bars.
- **False alarms.** Joints, shadows, stains, debris and surface damage can look like cracks. Expect false positives.
- **Large frames.** A whole rover frame shrunk to 224x224 can hide thin cracks. Tiling is not implemented.
- **Uncalibrated confidence** (see above).
- **No pipe validation.** A pipe-specific performance claim is not allowed until a separate, group-split, pipe-specific test is run.

## Adding pipe images later

1. Put them in the same `train/val/test` layout with `crack` and `no_crack` folders.
2. Keep all frames from one inspection run or pipe segment in the same split. Consecutive video frames are near-duplicates,
   so splitting video frames randomly would leak data.
3. Point `DATA_DIR` in `src/config.py` to the new folder, set a suitable dataset name, then re-run training and evaluation.

## Troubleshooting

- **"running scripts is disabled"** when activating the environment: run the `Set-ExecutionPolicy ... -Scope Process` line above.
- **`No module named 'torch'`**: the environment is not active (no `(.venv)` in the prompt) or the packages were not installed.
- **No trained model in the dashboard**: run `python -m src.train` first.
- **"Not evaluated yet"** in the Evaluation tab: run `python -m src.evaluate --tune-threshold`.
- **"Metrics are stale"**: the metrics belong to a different model run; re-run the evaluation.
- **Training is slow**: use `--max-per-class 500` for a quick test, or fewer epochs with `--epochs-head` and `--epochs-finetune`.
  Keep the laptop plugged in and prevent sleep during long runs.
- **Windows multiprocessing errors**: keep `NUM_WORKERS = 0` in `src/config.py`.
- **`streamlit` not found**: activate the environment, or run `python -m streamlit run app/streamlit_app.py`.

## Future work

Live camera input through `Predictor.predict_array` (convert BGR to RGB first); real pipe data with group-aware splits;
tiling for large frames; probability calibration with a reliability diagram; error analysis per surface and lighting condition;
visual explanations (Grad-CAM); infrared channel; ONNX export for on-rover inference; crack segmentation and measurement.

## Data credit

SDNET2018: Maguire, M., Dorafshan, S., and Thomas, R. J. (2018). *SDNET2018: A concrete crack image dataset for machine
learning applications.* Utah State University. https://doi.org/10.15142/T3TD19
