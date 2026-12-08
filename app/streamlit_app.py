"""VIPER crack detection dashboard (Streamlit). UI only.

Run from the project root:   streamlit run app/streamlit_app.py

This file does NOT train anything and does NOT calculate evaluation metrics.
The Evaluation tab only displays files written by `python -m src.evaluate`.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

# Make `from src...` work no matter which folder Streamlit is launched from.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.config import METRICS_PATH, MODEL_PATH, OUTPUT_DIR, STATUS_BANNER  # noqa: E402
from src.predict import Predictor, decide  # noqa: E402
from src.preprocessing import decode_image_bytes  # noqa: E402

st.set_page_config(page_title="VIPER Crack Detection", layout="wide")


# ---------------------------------------------------------------- helpers
def abs_path(path) -> Path:
    """Relative paths in config.py are relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def fmt(value) -> str:
    """Format a metric for display; 'n/a' if the value is missing."""
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


@st.cache_resource
def load_predictor(checkpoint: str, modified_time: float) -> Predictor:
    """Load the model once. modified_time is part of the cache key so a
    re-trained model file is picked up automatically."""
    return Predictor(checkpoint)


def get_predictor():
    """Return (predictor, error_message). Exactly one of them is None."""
    checkpoint = abs_path(MODEL_PATH)
    if not checkpoint.is_file():
        return None, "No trained model found. Run training first: python -m src.train"
    try:
        return load_predictor(str(checkpoint), checkpoint.stat().st_mtime), None
    except Exception as exc:  # show a friendly message instead of a stack trace
        return None, f"The model file could not be loaded: {exc}"


def result_box(label: str) -> None:
    """Large colour-coded CRACK / NO_CRACK banner."""
    colour = "#c62828" if label == "CRACK" else "#2e7d32"
    st.markdown(
        f"<div style='background:{colour};color:white;padding:18px;border-radius:8px;"
        f"text-align:center;font-size:2rem;font-weight:700;'>{label}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- page header
st.title("VIPER: Crack Detection Module")
st.warning(STATUS_BANNER)

predictor, model_error = get_predictor()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model status")
    threshold = None
    if predictor is None:
        st.error(model_error)
    else:
        meta = predictor.metadata
        checkpoint = abs_path(MODEL_PATH)
        st.success("Model loaded")
        st.markdown(
            f"- **File:** {checkpoint.name}\n"
            f"- **Last modified:** {datetime.fromtimestamp(checkpoint.stat().st_mtime):%Y-%m-%d %H:%M}\n"
            f"- **Architecture:** {meta.get('architecture', 'n/a')}\n"
            f"- **Class order:** {', '.join(meta.get('class_names', []))}\n"
            f"- **Trained on:** {meta.get('dataset_name', 'n/a')}\n"
            f"- **Best epoch:** {meta.get('best_epoch', 'n/a')}\n"
            f"- **Run ID:** {predictor.run_id}\n"
            f"- **Device:** {predictor.device}"
        )

        st.header("Threshold")
        default_threshold = min(max(float(predictor.threshold), 0.05), 0.95)
        threshold = st.slider(
            "Crack threshold",
            min_value=0.05,
            max_value=0.95,
            value=default_threshold,
            step=0.01,
            key=f"threshold_{predictor.run_id}",  # resets when a new model is trained
        )
        st.caption(f"Default from: {predictor.threshold_source}")
        st.caption(
            "Lower values catch more cracks but raise false alarms. The metrics in the "
            "Evaluation tab were computed at the saved threshold only."
        )

tab_inspect, tab_eval = st.tabs(["Inspect", "Evaluation"])

# ---------------------------------------------------------------- Inspect tab
with tab_inspect:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp"],
        key=f"uploader_{st.session_state['uploader_key']}",
    )

    rgb = None
    file_key = None
    if uploaded is not None:
        file_key = f"{uploaded.name}-{uploaded.size}"
        try:
            rgb = decode_image_bytes(uploaded.getvalue())
        except ValueError as exc:
            st.error(f"This file could not be read as an image. {exc}")

    if rgb is not None:
        left, right = st.columns(2)
        with left:
            st.image(rgb, caption=uploaded.name)
        with right:
            predict_clicked = st.button(
                "Predict", type="primary", disabled=(predictor is None)
            )
            if predictor is None:
                st.info("Prediction is disabled until a trained model is available.")

            if predict_clicked and predictor is not None:
                with st.spinner("Analysing image..."):
                    try:
                        result = predictor.predict_array(rgb, threshold=threshold)
                        st.session_state["last"] = {
                            "key": file_key,
                            "crack_score": result.crack_score,
                            "inference_ms": result.inference_ms,
                        }
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")

            last = st.session_state.get("last")
            if last and last["key"] == file_key and threshold is not None:
                # Re-apply the current threshold so the label always matches the slider.
                label, confidence = decide(last["crack_score"], threshold)
                result_box(label)
                st.progress(min(max(last["crack_score"], 0.0), 1.0), text="Crack score")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Crack score", f"{last['crack_score']:.3f}")
                c2.metric("Confidence", f"{confidence:.3f}")
                c3.metric("Threshold", f"{threshold:.2f}")
                c4.metric("Time", f"{last['inference_ms']:.0f} ms")
                st.caption(
                    "Confidence is the model's score for the predicted class. It is "
                    "NOT a calibrated probability. NO_CRACK does not guarantee that "
                    "no crack is present."
                )

        if st.button("Clear / upload another image"):
            st.session_state["uploader_key"] += 1
            st.session_state.pop("last", None)
            st.rerun()
    elif uploaded is None:
        st.info("Upload a .jpg, .jpeg, .png or .bmp image to begin.")

# ---------------------------------------------------------------- Evaluation tab
with tab_eval:
    metrics_file = abs_path(METRICS_PATH)
    output_dir = abs_path(OUTPUT_DIR)

    if not metrics_file.is_file():
        st.info("Not evaluated yet. Run: python -m src.evaluate --tune-threshold")
    else:
        try:
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.error("outputs/metrics.json could not be read. Re-run the evaluation.")
            m = None

        if m is not None:
            if predictor is not None and m.get("run_id") != predictor.run_id:
                st.warning(
                    "These metrics are stale: they belong to a different model run than "
                    "the one currently loaded. Re-run: python -m src.evaluate --tune-threshold"
                )

            st.subheader("Held-out test results (crack = positive class)")
            a, p, r, f = st.columns(4)
            a.metric("Accuracy", fmt(m.get("accuracy")))
            p.metric("Crack precision", fmt(m.get("crack_precision")))
            r.metric("Crack recall", fmt(m.get("crack_recall")))
            f.metric("Crack F1", fmt(m.get("crack_f1")))

            counts = m.get("class_counts", {})
            st.markdown(
                f"- **Test images:** {m.get('test_count', 'n/a')} "
                f"(crack: {counts.get('crack', 'n/a')}, no_crack: {counts.get('no_crack', 'n/a')})\n"
                f"- **Threshold used:** {m.get('threshold', 'n/a')}\n"
                f"- **Missed cracks (FN):** {m.get('fn', 'n/a')} | "
                f"**False alarms (FP):** {m.get('fp', 'n/a')}\n"
                f"- **Dataset:** {m.get('dataset_name', 'n/a')} | "
                f"**ROC-AUC:** {fmt(m.get('roc_auc'))} | **PR-AUC:** {fmt(m.get('pr_auc'))}\n"
                f"- **Evaluated at (UTC):** {m.get('evaluated_at_utc', 'n/a')}"
            )
            st.caption(
                "Evaluated on held-out SDNET2018 concrete images. Not pipe data. The test "
                "set covers a limited number of source photos, so treat these numbers as "
                "indicative, not exact. Recall is prioritised, so false alarms are expected."
            )

            img_left, img_right = st.columns(2)
            for column, name, title in (
                (img_left, "confusion_matrix.png", "Confusion matrix"),
                (img_right, "loss_curves.png", "Training and validation loss"),
            ):
                with column:
                    st.subheader(title)
                    image_file = output_dir / name
                    if image_file.is_file():
                        st.image(str(image_file))
                    else:
                        st.info(f"{name} not found. Re-run the evaluation.")
