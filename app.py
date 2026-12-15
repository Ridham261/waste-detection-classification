"""Streamlit web app.  Run:  streamlit run app.py"""
import hashlib
import json

import pandas as pd
import streamlit as st

from waste_ai import analytics, config, detect, images, quality, recycling
from waste_ai.predict import Classifier, available_models

st.set_page_config(page_title="Smart Waste Assistant", page_icon="♻️", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_classifier(name: str, modified: float) -> Classifier:
    # "modified" is part of the cache key so a retrained model is reloaded.
    return Classifier(name)


def log_once(key: str, result, model_name: str, source: str):
    """Streamlit reruns the script often; count each image only once per session."""
    seen = st.session_state.setdefault("logged", set())
    if key not in seen:
        analytics.log(result.label, result.confidence, model_name, source)
        seen.add(key)


def show_guidance(rules: dict, category: str, profile: str):
    advice = recycling.advice(rules, category, profile)
    message = {"yes": st.success, "conditional": st.warning, "no": st.error}[advice["recyclable"]]
    message(f"**{advice['status']}**  \nBin: {advice['bin']}")
    st.markdown("**Disposal instructions**")
    st.markdown("\n".join(f"- {step}" for step in advice["steps"]))


def show_result(classifier, rgb, result, rules, profile, explain: bool):
    if result.confidence < config.LOW_CONFIDENCE:
        st.warning(
            f"Not sure. Best guess is **{result.label}** ({result.confidence:.1%}). "
            "Try a closer photo on a plain background, and check the item yourself."
        )
    else:
        st.subheader(f"Prediction: {result.label.title()}")
    st.metric("Model confidence", f"{result.confidence:.1%}")
    show_guidance(rules, result.label, profile)

    with st.expander("All class probabilities"):
        table = pd.DataFrame({"probability": result.probabilities})
        st.bar_chart(table, horizontal=True)

    if explain:
        overlay = classifier.explain(rgb, result.label)
        if overlay is None:
            st.caption("Grad-CAM is available for MobileNetV2 only.")
        else:
            st.markdown("**Why this prediction? (Grad-CAM)**")
            st.image(overlay, width="stretch")
            st.caption("Red and yellow areas raised the score for this class the most.")


def classify_tab(classifier, rules, profile, explain: bool, use_detection: bool):
    source = st.radio("Input", ["Upload a photo", "Use camera"], horizontal=True)
    if source == "Upload a photo":
        upload = st.file_uploader("Waste image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    else:
        upload = st.camera_input("Take a photo")
    if upload is None:
        st.info("Add a photo of one waste item to begin.")
        return

    data = upload.getvalue()
    try:
        rgb = images.decode_upload(data)
    except ValueError as error:
        st.error(str(error))
        return

    for issue in quality.assess(rgb).issues:
        st.warning(issue)

    digest = hashlib.sha256(data).hexdigest()
    origin = "upload" if source == "Upload a photo" else "camera"

    if use_detection:
        with st.spinner("Detecting objects..."):
            found = detect.detect(rgb)
        if found:
            boxes = [item["box"] for item in found]
            crops = [rgb[y1:y2, x1:x2].copy() for x1, y1, x2, y2 in boxes]
            results = [classifier.predict(crop) for crop in crops]
            labels = [f"{i}: {r.label} {r.confidence:.0%}" for i, r in enumerate(results, 1)]
            st.image(detect.annotate(rgb, boxes, labels), width="stretch")
            for i, (item, crop, result) in enumerate(zip(found, crops, results), 1):
                log_once(f"{digest}-{i}", result, classifier.name, origin)
                # A container, not an expander: show_result has its own expander.
                with st.container(border=True):
                    st.markdown(f"### Object {i}: {item['object']} → {result.label}")
                    st.image(crop, width=240)
                    show_result(classifier, crop, result, rules, profile, explain)
            return
        st.info("No known object detected. Classifying the whole image instead.")

    st.image(rgb, caption="Your image", width="stretch")
    result = classifier.predict(rgb)
    log_once(digest, result, classifier.name, origin)  # switching model is not a new item
    show_result(classifier, rgb, result, rules, profile, explain)


def analytics_tab():
    history = analytics.history()
    if history.empty:
        st.info("No classifications yet.")
        return
    first, second = st.columns(2)
    first.metric("Items classified", len(history))
    second.metric("Average confidence", f"{history['confidence'].mean():.1%}")

    counts = history["category"].value_counts().reindex(config.CLASS_NAMES, fill_value=0)
    st.markdown("**Items per category**")
    st.bar_chart(counts)

    st.markdown("**Items per day**")
    days = history["created_at"].str[:10]
    st.bar_chart(pd.crosstab(days, history["category"]))

    with st.expander("History"):
        st.dataframe(history, width="stretch", hide_index=True)
    st.download_button("Download CSV", history.to_csv(index=False), "waste_history.csv", "text/csv")
    if st.checkbox("I want to delete all history") and st.button("Delete history"):
        # Keep the "logged" set, or the photo still on screen is counted again on rerun.
        analytics.clear()
        st.rerun()


def performance_tab():
    comparison = config.REPORTS_DIR / "comparison.csv"
    if not comparison.exists():
        st.info("Run `python -m scripts.evaluate` to see test-set results here.")
        return
    st.markdown("**Results on the held-out test set**")
    st.dataframe(pd.read_csv(comparison), width="stretch", hide_index=True)
    for name, label in config.MODEL_LABELS.items():
        metrics = config.REPORTS_DIR / f"metrics_{name}.json"
        matrix = config.REPORTS_DIR / f"confusion_{name}.png"
        if metrics.exists() and matrix.exists():
            with st.expander(label):
                st.image(str(matrix), width="stretch")
                per_class = json.loads(metrics.read_text(encoding="utf-8"))["per_class"]
                rows = {k: per_class[k] for k in config.CLASS_NAMES}
                st.dataframe(pd.DataFrame(rows).T, width="stretch")


def main():
    st.title("♻️ Smart Waste Assistant")
    st.caption("Identify waste from a photo and find out how to dispose of it.")
    rules = recycling.load_rules()
    models = available_models()

    with st.sidebar:
        st.header("Settings")
        names = recycling.profiles(rules)
        profile = st.selectbox("Local recycling rules", list(names), format_func=names.get)
        model_name, explain, use_detection = None, False, False
        if models:
            model_name = st.selectbox("Model", models, format_func=config.MODEL_LABELS.get)
            explain = st.toggle("Show Grad-CAM explanation", value=True)
            if detect.is_available():
                use_detection = st.toggle("Detect multiple objects (YOLO)", value=False)

    classify, dashboard, performance = st.tabs(["Classify", "Analytics", "Model performance"])
    with classify:
        if model_name is None:
            st.error("No trained model found. See README.md, then run the training scripts.")
        else:
            modified = config.MODEL_FILES[model_name].stat().st_mtime
            classifier = load_classifier(model_name, modified)
            classify_tab(classifier, rules, profile, explain, use_detection)
    with dashboard:
        analytics_tab()
    with performance:
        performance_tab()


main()
