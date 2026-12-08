# VIPER Crack Detection Module: Product Requirements Document

Version 1.0 | Audience: Google Antigravity (AI coding agent) and the project owner (a beginner) | Project: VIPER (Visual and Infrared Pipeline Evaluation Rover)

## 0. Instructions to the coding agent

- Build in the phase order of Section 12. At the end of each phase, run the stated verification and report the real output. Do not move on if a gate fails.
- Never invent metrics, logs, file contents or results. If a command was not actually run, say so. The README must contain no numerical results; results exist only in files produced by the scripts (outputs/).
- Write simple, readable code. Use functions before classes. Add docstrings and short comments that explain why, not only what. The owner is a beginner and must be able to maintain it.
- Use only the dependencies in Section 9. No paid APIs, no cloud AI services. The only network access allowed at runtime is the one-time free download of the ImageNet pretrained weights, which PyTorch caches; after that the system runs offline.
- Target: a normal Windows 10/11 laptop (CPU only is acceptable; use a GPU automatically if one is available).
- If something in this PRD is ambiguous, state your assumption in the README under 'Assumptions' and proceed. Do not stop to ask unless a Phase gate in Section 12 says to.
- Do not write anything that claims the model is validated for real pipe inspection. See Section 1.

## 1. Objective, scope and status

**Objective.** Classify a single image from a camera mounted on a pipe-inspection robot as CRACK (a visible crack is present) or NO_CRACK. Input is an uploaded image now; live camera frames later.

**In scope:** dataset preparation with leakage control, transfer-learning training, held-out evaluation, threshold configuration, single-image inference, Streamlit dashboard, tests, README.

**Out of scope (do not build):** crack localisation or segmentation, crack width or length measurement, infrared or thermal fusion, rover control or ROS integration, embedded deployment, probability calibration, user accounts, databases, Docker, cloud hosting. A live-camera adapter is not built now, but the inference API must make it easy to add (Section 7.7).

**Status wording (mandatory).** This deliverable is a **working prototype trained on generic concrete-crack images (SDNET2018)**. It is **not validated for real-world pipe inspection**. This sentence must appear in the README and in a visible banner in the Streamlit app. It may only be removed after testing on real, pipe-specific, held-out data against agreed acceptance criteria.

## 2. Assumptions (explicit)

- A1. SDNET2018 is available locally (about 56,000 images of 256x256 pixels: bridge decks, walls and pavements, in cracked and uncracked folders). The owner downloads it manually; the software must not download it.
- A2. SDNET2018 folders are organised as surface type (D, P, W) with cracked folders (CD, CP, CW) and uncracked folders (UD, UP, UW). The agent must verify this by listing the real folder on disk in Phase 1 before writing the preparation script.
- A3. SDNET2018 image file names carry a source-photo identifier (for example a number prefix followed by a patch index). Patches cut from the same photo are highly similar, so this identifier is used as the grouping key to prevent leakage. The agent must print 20 sample file names in Phase 1 and confirm the parsing rule with the owner before relying on it.
- A4. The owner will later supply pipe-specific images. The data loader must accept any folder with the same two-class layout.
- A5. Positive class = crack. All precision, recall and F1 figures refer to the crack class unless stated.
- A6. Binary decision only; one image gets one label, even if the image is large and the crack is small.
- A7. Python 3.10 to 3.12 on Windows, run from PowerShell.

## 3. Technical risks (must be documented in the README)

- R1. **Domain shift (highest risk).** SDNET2018 is concrete bridges, walls and pavements photographed in daylight. Pipes differ: curved surfaces, wide-angle or fisheye distortion, rover LED lighting, wet or dirty surfaces, joints, seams, pipe materials (concrete, clay, PVC, metal). High SDNET2018 scores do not imply pipe performance.
- R2. **Class imbalance.** Roughly 15% of SDNET2018 images are cracked. Accuracy alone is misleading; a model that always says NO_CRACK scores about 85% accuracy. Use class weights and report recall, precision and F1 for crack.
- R3. **Data leakage.** Random splitting of patches from the same photo inflates test scores. Mitigated by group-aware splitting, duplicate-hash checks and an automated leakage test.
- R4. **Hard negatives and label noise.** Joints, shadows, stains, scaling and debris resemble cracks. Some labels may be imperfect. Expect false positives.
- R5. **Image size mismatch.** SDNET2018 patches are 256x256. Rover frames may be far larger; shrinking a full frame to 224x224 can erase thin cracks. Tiling is out of scope but must be listed as future work.
- R6. **Uncalibrated confidence.** The softmax score is a model score, not a calibrated probability. The UI and docs must say so.
- R7. **Class-order bug.** Alphabetical class ordering puts crack before no_crack. Class names and their index mapping must be stored in the checkpoint and read back, never hard-coded in inference code.
- R8. **Train/inference mismatch.** Different resizing or colour order (OpenCV loads BGR) between training and inference silently degrades results. One shared preprocessing function must be used.
- R9. **CPU training time.** Training on the full dataset on a CPU laptop may take tens of minutes per epoch. Provide a subset option and sensible defaults.
- R10. **Windows pitfalls.** DataLoader multiprocessing, OpenCV paths with non-ASCII characters, and Streamlit import paths. Handled in Sections 7 and 8.
- R11. **Single-split uncertainty.** One test split gives one estimate with no error bars. Report test set size and class counts alongside every metric.

## 4. System architecture

Two workflows share one preprocessing module and one model definition.

**Training workflow (offline):**
raw SDNET2018 folder -> prepare_dataset (group-aware split, manifest, leakage check) -> data/train, data/val, data/test -> dataset and dataloaders (augmentation on train only) -> train (two-phase transfer learning, best checkpoint by validation score) -> models/best_model.pt and outputs/history.json -> evaluate (threshold tuned on validation, final metrics on test only) -> outputs/metrics.json, confusion_matrix.png, loss_curves.png, threshold.json.

**Inference workflow (runtime):**
image (upload, file path, or later camera frame) -> decode to RGB array (OpenCV) -> shared preprocessing (resize, normalise) -> MobileNetV3-Small -> softmax -> crack score -> compare with configured threshold -> label, confidence, crack score -> Streamlit or command line.

**Design rules:** modules do one job each; no module imports Streamlit except the app; all tunable values live in src/config.py; the app reads evaluation results from files and never recomputes or fabricates them.

## 5. Project folder structure

```
viper_crack_detection/
  README.md
  requirements.txt
  .gitignore              (ignore data/, models/, outputs/, .venv/)
  app/
    streamlit_app.py      (Streamlit UI only)
  src/
    __init__.py
    config.py             (all settings in one place)
    prepare_dataset.py    (SDNET2018 -> train/val/test + manifest + leakage check)
    dataset.py            (Dataset class, transforms, DataLoaders)
    preprocessing.py      (OpenCV image loading, shared resize/normalise)
    model.py              (build MobileNetV3-Small, save/load checkpoint)
    train.py              (training and validation loop)
    evaluate.py           (metrics, plots, threshold tuning)
    predict.py            (Predictor class and command-line entry point)
    utils.py              (seeding, device selection, small helpers)
  tests/
    test_preprocessing.py
    test_model.py
    test_splits.py
    test_predict.py
    test_metrics.py
    test_train_smoke.py
  data/                   (created by prepare_dataset; git-ignored)
    train/crack/  train/no_crack/
    val/crack/    val/no_crack/
    test/crack/   test/no_crack/
    split_manifest.csv
  models/
    best_model.pt
  outputs/
    history.json  metrics.json  threshold.json
    confusion_matrix.png  loss_curves.png  train_log.txt
```

All scripts run from the project root with `python -m src.<module>`. The Streamlit app must insert the project root into `sys.path` at the top of the file so `from src...` imports work when launched from any folder.

## 6. Dataset requirements and preparation

### 6.1 Required layout

The loader accepts any directory with this structure, so pipe datasets can be added later:

```
data/train/crack, data/train/no_crack
data/val/crack,   data/val/no_crack
data/test/crack,  data/test/no_crack
```

Supported extensions: .jpg, .jpeg, .png, .bmp. Class folder names are exactly `crack` and `no_crack`. Dataset root is a config value (`DATA_DIR`), so a different dataset is used by pointing it at another folder.

### 6.2 SDNET2018 conversion (src/prepare_dataset.py)

Command-line arguments: `--source` (raw dataset folder), `--output` (default `data`), `--seed` (default 42), `--max-per-class` (optional cap for fast experiments; applies to the final per-class count and is recorded in the manifest), `--surfaces` (default all of D P W), `--allow-ungrouped` (off by default).

Required behaviour:

1. Map cracked folders (CD, CP, CW) to `crack` and uncracked folders (UD, UP, UW) to `no_crack`.
2. Derive a **group id** for every image from surface type plus the source-photo identifier parsed from the file name (rule confirmed in Phase 1, assumption A3). The parsing rule is a single documented regex in config.
3. Split **by group**, never by image, into 70% train, 15% validation and 15% test, using scikit-learn group-aware splitting (StratifiedGroupKFold or GroupShuffleSplit). Seeded and reproducible. Print the image counts and crack percentage of each split.
4. Compute a content hash (MD5) of every file and confirm no hash appears in more than one split. Drop or reassign exact duplicates so they stay in one split.
5. If a group id cannot be parsed for any file, stop with a clear error unless `--allow-ungrouped` is passed. When that flag is used, print a loud warning and write the warning into `split_manifest.csv` metadata and the README section for that run, because leakage cannot be excluded.
6. Copy files (not symlinks, because Windows symlinks need admin rights) into the output layout. Prefix copied file names with the surface letter to avoid name collisions.
7. Write `data/split_manifest.csv` with columns: filepath, original_path, label, surface, group_id, md5, split.
8. End by running the leakage check (no group id and no hash in more than one split) and print PASS or FAIL. Exit with a non-zero code on FAIL.

### 6.3 Optional harder experiment

Support `--holdout-surface W` (or D, P) so one whole surface type becomes the test set. Document that this estimates robustness to a different surface and is a better (still imperfect) proxy for domain shift than a random group split. Keep it optional and simple.

### 6.4 Pipe-specific data later

The README must explain how to add pipe images: place them in the same layout, ensure frames from one inspection run or one pipe segment stay in one split (group by run or segment, not by frame), and re-run training and evaluation. Consecutive video frames are near-duplicates, so frame-level random splitting is forbidden for pipe data.

## 7. Functional requirements by module

### 7.1 config.py

A single file of named constants (plain Python, no YAML library). Required settings and defaults:

- DATA_DIR='data', MODEL_PATH='models/best_model.pt', OUTPUT_DIR='outputs'
- CLASS_NAMES=['crack', 'no_crack'] defining indices crack=0, no_crack=1 (matches ImageFolder alphabetical order; stored in the checkpoint, see R7)
- IMAGE_SIZE=224, IMAGENET_MEAN and IMAGENET_STD (standard torchvision values)
- BATCH_SIZE=32, NUM_WORKERS=0 (Windows-safe), SEED=42
- HEAD_EPOCHS=3, FINETUNE_EPOCHS=12, HEAD_LR=1e-3, FINETUNE_LR=1e-4, WEIGHT_DECAY=1e-4, EARLY_STOP_PATIENCE=4
- CRACK_THRESHOLD=0.5, TARGET_VAL_RECALL=0.95
- USE_CLAHE=False (optional contrast enhancement, see 7.2)

### 7.2 preprocessing.py

- `load_image_rgb(path) -> np.ndarray`: read with `cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)` so non-ASCII Windows paths work; convert BGR to RGB; raise a clear error if decoding fails.
- `decode_image_bytes(data: bytes) -> np.ndarray`: same, for Streamlit uploads. Must handle grayscale, RGBA PNG and corrupt files (convert or raise a friendly error).
- `resize_and_normalise(rgb) -> torch.Tensor`: resize to IMAGE_SIZE x IMAGE_SIZE with `cv2.INTER_AREA`, scale to 0..1, normalise with ImageNet mean and standard deviation, return shape (3, 224, 224) float32. This is the **single shared function** used by training (validation, test) and inference.
- Optional CLAHE on the lightness channel, applied only if `USE_CLAHE` is True, and applied identically in training and inference. Default off. The checkpoint records whether it was on.

### 7.3 dataset.py

- A PyTorch Dataset that reads the folder layout, loads images through `load_image_rgb`, and returns (tensor, label). Labels come from the class-name order in config.
- Training transform: augmentation first, then the shared resize and normalise. Augmentations (training split only): horizontal flip, vertical flip, random rotation (up to 30 degrees, plus 90-degree rotations because cracks have no preferred orientation), mild brightness and contrast jitter, occasional slight Gaussian blur. Avoid aggressive random crops that could cut the crack out of the image.
- Validation and test transforms: no augmentation.
- Build DataLoaders with `shuffle=True` for training only. Provide class counts and class weights (inverse frequency, computed from the training split only).
- Gracefully skip and log unreadable files without crashing training; report how many were skipped.

### 7.4 model.py

- Load `torchvision.models.mobilenet_v3_small` with `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (not `pretrained=True`, which is deprecated).
- Replace the final linear layer of the classifier (the 1024-to-1000 layer) with a 1024-to-2 linear layer. Keep the existing dropout.
- `freeze_backbone(model)` and `unfreeze_all(model)` helpers.
- `save_checkpoint(...)` writes one file containing: model state dict, class names and index mapping, image size, mean and std, CLAHE flag, architecture name, training dataset name, seed, run id (timestamp-based unique string), best epoch, and best validation metrics.
- `load_checkpoint(path, device)` rebuilds the model from the checkpoint metadata (without needing to download weights again) and returns model plus metadata. Use `torch.load` with `map_location` so GPU-trained models load on CPU.

### 7.5 train.py

- Two-phase transfer learning. Phase 1: freeze the backbone, train only the new classifier head for HEAD_EPOCHS. Phase 2: unfreeze all layers and fine-tune at the lower learning rate for FINETUNE_EPOCHS.
- Loss: CrossEntropyLoss with the class weights from 7.3 (do not also use a weighted sampler; use one imbalance method only). Optimiser: AdamW. Optional simple scheduler: ReduceLROnPlateau on validation loss.
- Each epoch: compute training loss and accuracy; compute validation loss, accuracy, and crack-class precision, recall, F1 and F2 (F2 weights recall more heavily) at the default threshold.
- **Best-model rule:** save the checkpoint whenever validation **crack F2** improves (ties broken by lower validation loss). Early stopping after EARLY_STOP_PATIENCE epochs without improvement during phase 2.
- Write `outputs/history.json` (per-epoch training loss, validation loss and the metrics above) and a plain-text log. Print progress without extra dependencies (no tqdm).
- Set all random seeds. Auto-select device (CUDA if available, else CPU) and print it. Command-line options: `--epochs-head`, `--epochs-finetune`, `--batch-size`, `--max-per-class` (training subset for quick runs), `--seed`.
- All entry points must be guarded by `if __name__ == '__main__':` (required for Windows).
- The test split must never be touched by training.

### 7.6 evaluate.py

- `--tune-threshold`: on the **validation** set, choose the highest threshold whose crack recall is at least TARGET_VAL_RECALL (this maximises precision under the recall requirement). If unattainable, choose the threshold with maximum recall and print a warning. Save to `outputs/threshold.json` with the value, the validation recall and precision it achieved, and the run id.
- Final evaluation: load the best checkpoint, run the **test** set once, apply the saved threshold (or `--threshold` override, or CRACK_THRESHOLD if no tuning was done), and compute with scikit-learn: accuracy, crack precision, crack recall, crack F1, per-class and macro averages, confusion matrix (rows actual, columns predicted, class order fixed and labelled), and ROC-AUC and PR-AUC as supplementary figures.
- Write `outputs/metrics.json` containing all metrics plus: threshold used, test image count, class counts, dataset name, run id of the evaluated checkpoint, UTC timestamp, and the status sentence from Section 1.
- Save `outputs/confusion_matrix.png` (Matplotlib, annotated counts, labelled axes) and `outputs/loss_curves.png` (training and validation loss versus epoch, best epoch marked) from `history.json`. Use a non-interactive Matplotlib backend so scripts run without a display.
- Threshold must never be tuned on the test set.

### 7.7 predict.py

- `Predictor(checkpoint_path, threshold=None, device=None)`: loads the model once; threshold defaults to `outputs/threshold.json` if it exists and matches the checkpoint run id, otherwise CRACK_THRESHOLD.
- `predict_array(rgb: np.ndarray) -> PredictionResult` is the core method. It takes an RGB array, so a future camera adapter (for example `cv2.VideoCapture` frames converted from BGR) can call it without any file I/O. `predict_path(path)` and `predict_bytes(data)` are thin wrappers.
- `PredictionResult` (a dataclass) contains: label ('CRACK' or 'NO_CRACK'), crack_score (softmax value for crack), confidence (score of the predicted class: crack_score if CRACK, otherwise 1 minus crack_score), threshold, inference_ms.
- Decision rule: CRACK if crack_score >= threshold, else NO_CRACK. Class index mapping comes from checkpoint metadata.
- Use `torch.inference_mode()` and `model.eval()`.
- Raise clear, user-friendly errors for a missing checkpoint or an unreadable image.
- Command-line: `python -m src.predict --image path --threshold 0.4` prints label, crack score and confidence.
- Documentation requirement: every place that shows confidence must describe it as an **uncalibrated model score**. Calibration (for example temperature scaling and a reliability diagram) is listed as future work and is not claimed.

## 8. Streamlit dashboard requirements (app/streamlit_app.py)

UI only; no training or metric computation in this file. Use `@st.cache_resource` to load the Predictor once. Layout: a title, a persistent banner with the status sentence from Section 1, a sidebar, and two tabs.

**Sidebar:** model status and threshold control.

- Model status: if the checkpoint loads, show a green 'Model loaded' message with file name, last-modified date, architecture, class order, training dataset name, best epoch, run id and device. If it does not, show a red 'No trained model found. Run training first' message with the command, and disable prediction.
- Threshold slider (0.05 to 0.95), defaulting to the saved threshold. Caption: 'Lower values catch more cracks but raise false alarms. Metrics in the Evaluation tab were computed at the saved threshold only.'

**Tab 1, Inspect:**

- File uploader (jpg, jpeg, png, bmp). Show the uploaded image.
- A 'Predict' button. Prediction runs only when pressed.
- A large colour-coded result: red 'CRACK' or green 'NO_CRACK'. Show crack score (with a progress bar), predicted-class confidence, threshold used and inference time. Label confidence as 'Model confidence score (uncalibrated)'.
- A 'Clear / upload another image' button that resets the uploader (use a session-state key counter that changes the uploader key).
- Friendly error messages for corrupt or unsupported files; the app must never show a raw stack trace.

**Tab 2, Evaluation:**

- Read `outputs/metrics.json`. Show accuracy, crack precision, crack recall and crack F1 as Streamlit metric tiles, with test image count, class counts, threshold and dataset name.
- Show `confusion_matrix.png` and `loss_curves.png`.
- If the files do not exist, show 'Not evaluated yet. Run: python -m src.evaluate --tune-threshold' and display no numbers.
- If the run id in metrics.json differs from the loaded checkpoint, show a visible 'Metrics are stale (from a different model)' warning.
- A note: 'Evaluated on held-out SDNET2018 concrete images. Not pipe data.'

Style: plain Streamlit components, wide layout, no custom CSS beyond minimal colour for the result box.

## 9. Dependencies

Python packages only (no paid or cloud services): torch, torchvision, opencv-python-headless, numpy, scikit-learn, matplotlib, streamlit, pillow (installed with torchvision), and pytest (development). Do not add pandas-heavy code, tqdm, PyYAML, TensorBoard, Albumentations or any other package. The agent must produce requirements.txt by pinning versions that it actually installed and tested (`pip freeze`-style, for these packages only); it must not guess version numbers.

Install order on Windows: install PyTorch CPU build first (command in Section 14), then `pip install -r requirements.txt`. For NVIDIA GPUs, the README links to the official PyTorch install selector instead of hard-coding a CUDA version.

## 10. Training and inference workflow (what the owner does)

1. Install the environment (Section 14).
2. Download SDNET2018 manually and note the folder path.
3. Run `prepare_dataset` and confirm it prints a leakage check PASS.
4. Run a quick trial with `--max-per-class 500` to confirm everything works and see the speed.
5. Run full training. Watch validation crack recall and F2.
6. Run `evaluate --tune-threshold` once. This produces the threshold, metrics and plots.
7. Launch the Streamlit app and test with images, including a few from outside the dataset.
8. Read the 'Limitations' section of the README before reporting results to the team.

## 11. Testing strategy

Use pytest. Tests must not require the real SDNET2018 dataset; they build small synthetic images and folders in a temporary directory.

**Unit tests:**

- Preprocessing: output shape (3, 224, 224), dtype float32, correct value range after normalisation; grayscale, RGBA and tiny images are handled; corrupt bytes raise the friendly error; BGR-to-RGB conversion is correct (a pure-red test image must have its red channel dominant after loading).
- Model: output shape (1, 2) for a dummy input; final layer has 2 outputs; backbone freezing and unfreezing change `requires_grad` as expected; save then load a checkpoint gives identical outputs and the class mapping is preserved.
- Splits: on a synthetic manifest, no group id and no hash appears in more than one split; split ratios are within tolerance; same seed gives the same split.
- Augmentation: validation and test transforms are deterministic (same input, same output); training transform is applied to training data only.
- Metrics: precision, recall and F1 on a hand-computed example match scikit-learn and the manual values; confusion matrix orientation is correct.
- Predictor: threshold logic at exact boundary values (crack_score equal to threshold gives CRACK); confidence equals score of predicted class; missing checkpoint raises a clear error.

**Smoke test:** generate about 40 synthetic images per class, train for one epoch each phase on CPU, evaluate, and confirm that the checkpoint, history.json, metrics.json and both plots are created. Must finish in a couple of minutes.

**Sanity checks (documented, run by the owner):**

- Overfit check: training on a tiny subset should reach near-100% training accuracy; if not, there is a bug.
- Shuffled-label check (optional): training on randomly shuffled labels should give roughly chance-level test results; anything much higher indicates leakage or a bug.

**Manual UI checklist:** no model present; valid crack image; valid non-crack image; PNG with transparency; grayscale image; very large image; non-image file renamed to .jpg; zero-byte file; upload then clear then upload again; threshold slider changes the label for a borderline image; metrics tab with and without metrics.json.

## 12. Implementation plan (phases and gates)

- **Phase 1: Setup and dataset inspection.** Create the structure, virtual environment, requirements, config. List the real SDNET2018 folders and print sample file names. Gate: owner confirms folder mapping and group-id rule (assumptions A2 and A3).
- **Phase 2: Data pipeline.** prepare_dataset, preprocessing, dataset, splits tests. Gate: leakage check PASS, split statistics printed, preprocessing tests pass.
- **Phase 3: Model.** model.py with checkpoint save and load. Gate: model tests pass; class mapping preserved on reload.
- **Phase 4: Training.** train.py. Gate: smoke test passes; the quick trial (`--max-per-class 500`) runs end to end and writes history.json and a checkpoint.
- **Phase 5: Evaluation.** evaluate.py with threshold tuning and plots. Gate: metrics tests pass; metrics.json and both images are produced from the trial checkpoint (numbers are from the trial and must be labelled as such).
- **Phase 6: Inference.** predict.py with Predictor and command line. Gate: predictor tests pass; command-line prediction works on a real image.
- **Phase 7: Streamlit app.** Gate: manual UI checklist completed and results reported honestly.
- **Phase 8: Documentation.** README, limitations, how to add pipe data. Gate: a fresh-environment run of the README commands works on Windows.

## 13. Acceptance criteria

**Functional (pass or fail):**

- AC1. Following the README on a clean Windows machine gets from nothing to a running dashboard using only the documented commands.
- AC2. prepare_dataset produces the required layout, a complete manifest, and a leakage check PASS. Test images never appear in training or validation.
- AC3. Training uses MobileNetV3-Small with ImageNet weights and a 2-class head; augmentation is applied to training images only; the best checkpoint is chosen by validation crack F2; the test set is untouched until evaluation.
- AC4. The checkpoint stores class mapping and preprocessing settings; inference works on CPU for a checkpoint trained on GPU.
- AC5. Prediction returns label, crack score, confidence and threshold; the threshold is configurable by config, command-line option and the UI slider.
- AC6. The dashboard shows model status, upload and preview, Predict button, result, confidence, clear/upload-another, and an evaluation tab driven only by files from evaluate.py.
- AC7. Evaluation outputs accuracy, crack precision, recall and F1, confusion matrix and loss curves, all computed on the held-out test split. No hard-coded or placeholder metric values exist anywhere in the code, README or UI.
- AC8. All pytest tests pass, including the smoke test.
- AC9. Bad inputs (corrupt file, wrong type, missing model, missing metrics) produce friendly messages, not crashes.
- AC10. The status sentence (prototype, not validated for pipe inspection) appears in the README and the app banner.

**Performance (report, do not fake):**

- P1. Initial project goal: crack recall of at least 0.90 on the held-out SDNET2018 test split at the selected threshold, with precision, F1 and false-alarm counts reported next to it. If the goal is not met, the README states the actual result and the likely reasons. Software acceptance (AC1 to AC10) does not depend on hitting this number, but the numbers shown must always be real.
- P2. A pipe-specific performance claim is **not permitted** until a separate, pipe-specific, group-split held-out test is run and its own acceptance criteria are agreed with the project supervisor.

## 14. Exact commands (Windows PowerShell)

Set up (from the project root):

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (affects only that window).

Prepare data, train, evaluate, predict, test, run the app:

```
python -m src.prepare_dataset --source "D:/datasets/SDNET2018" --output data
python -m src.train --max-per-class 500
python -m src.train
python -m src.evaluate --tune-threshold
python -m src.predict --image "path/to/image.jpg"
pytest -q
streamlit run app/streamlit_app.py
```

The `--max-per-class 500` line is the quick trial; run it first and skip it afterwards. The app opens at http://localhost:8501.

## 15. README requirements

The README must contain: project purpose; the prototype status sentence; folder structure; installation and run commands exactly as in Section 14; dataset download and layout instructions; explanation of leakage prevention; how to read each metric and why recall for crack is prioritised; why accuracy alone is misleading; what the confidence score means and that it is uncalibrated; the Assumptions and Risks from Sections 2 and 3 in plain language; troubleshooting (execution policy, slow CPU training and the subset flag, missing model, Windows DataLoader errors, torch install problems); and how to add pipe-specific data. It must contain no results numbers.

## 16. Future work (not built now)

Live camera adapter calling `Predictor.predict_array`; collecting and labelling real pipe imagery with group-aware splits; tiling large frames; calibration with a reliability diagram; per-surface and per-condition error analysis; Grad-CAM visual explanations; infrared channel; ONNX export for on-rover inference; segmentation and crack measurement.
