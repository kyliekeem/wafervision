from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.colors import ListedColormap
from features import extract_features


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "wafervision_rf.joblib"
DEMO_PATH = BASE_DIR / "assets" / "wafervision_demo.npz"


st.set_page_config(
    page_title="WaferVision AI",
    page_icon="🔬",
    layout="wide"
)


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Load real wafer examples
@st.cache_data
def load_demo_data():
    with np.load(DEMO_PATH, allow_pickle=False) as data:
        labels = data["labels"].tolist()
        maps = [data[f"map_{i}"].copy()
                for i in range(len(labels))]

    return labels, maps


# Dashboard
st.title("🔬 WaferVision")
st.caption(
    "AI-Powered Semiconductor Wafer Defect Pattern Classification"
)

st.divider()

model = load_model()
labels, maps = load_demo_data()

st.subheader("Select a Wafer Map")

selected_label = st.selectbox(
    "Choose a wafer pattern",
    labels
)

selected_index = labels.index(selected_label)
wafer = maps[selected_index]


# Model inference
features = extract_features(wafer).reshape(1, -1)

prediction = str(model.predict(features)[0])

probabilities = model.predict_proba(features)[0]

probability_df = pd.DataFrame({
    "Pattern": model.classes_,
    "Probability": probabilities
}).sort_values("Probability", ascending=False)

top_probability = float(np.max(probabilities))


# Main layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Wafer Bin Map")

    colors = ListedColormap([
        "#303030",
        "#7BC8A4",
        "#F26B6B"
    ])

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(
        wafer,
        cmap=colors,
        vmin=0,
        vmax=2,
        interpolation="nearest"
    )

    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("AI Classification Results")

    st.metric("Predicted Pattern", prediction)
    st.metric("Actual Label", selected_label)

    st.metric(
        "Top Class Probability",
        f"{top_probability:.1%}"
    )

    if prediction == selected_label:
        st.success("Prediction matches the dataset label.")
    else:
        st.warning("Prediction does not match the dataset label.")

    st.caption(
        "Class probabilities are model estimates, "
        "not calibrated confidence scores."
    )


# Probability chart
st.divider()
st.subheader("Prediction Probabilities")

st.bar_chart(
    probability_df.set_index("Pattern")["Probability"]
)

# Technical details
st.subheader("Model Information")

col1, col2, col3 = st.columns(3)

col1.metric("Model", "Random Forest")
col2.metric("Features", len(features[0]))
col3.metric("Classes", len(model.classes_))

st.info(
    "Educational demonstration using WM-811K wafer maps. "
    "These demo examples come from the model-development "
    "sample and are not an independent test set."
)
