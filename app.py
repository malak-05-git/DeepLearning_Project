import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os
import matplotlib.pyplot as plt
from utils.evaluate_models import evaluate_all_models
from utils.confusion_matrix import get_confusion_matrix
import seaborn as sns

from utils.preprocess import preprocess_image

st.set_page_config(page_title="Deep Learning Project", layout="wide")

# ---------------- SIDEBAR ----------------
st.sidebar.title("🧠 Dashboard")

model_name = st.sidebar.selectbox("Choose Model", ["MLP", "CNN", "RNN"])

page = st.sidebar.radio("Navigation", [
    "🏠 Home",
    "📷 Prediction",
    "📊 About",
    "📄 Comparison",
    "🔷 Confusion Matrix"
])

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model(name):
    path = f"results/models/{name.lower()}.h5"
    if os.path.exists(path):
        return tf.keras.models.load_model(path)
    return None

model = load_model(model_name)

# ================= HOME =================
if page == "🏠 Home":

    st.title("🧠 Deep Learning Multi-Model Project")

    st.markdown("""
    ## 📌 Project Overview
    This project demonstrates a **multi-model deep learning system** for digit recognition using MNIST dataset.

    ### 🚀 Models Used:
    - 🔵 MLP (Multi-Layer Perceptron)
    - 🟢 CNN (Convolutional Neural Network)
    - 🔴 RNN (LSTM-based model)

    ### 🎯 Objectives:
    - Compare multiple AI architectures
    - Evaluate performance (Accuracy & Loss)
    - Visualize predictions and errors
    - Build an interactive Streamlit application

    ### 📊 Dataset:
    - MNIST (0–9 handwritten digits)
    - 28x28 grayscale images

    ### 🧠 Pipeline:
    Data → Preprocessing → Training → Evaluation → Streamlit Deployment
    """)

    st.info("👉 Use the sidebar to explore prediction, comparison, and confusion matrix.")

# ================= PREDICTION =================
elif page == "📷 Prediction":

    st.title(f"{model_name} Prediction")

    if model is None:
        st.error("Model not found. Train first!")
    else:
        uploaded = st.file_uploader("Upload digit image")

        if uploaded:
            image = Image.open(uploaded)
            st.image(image)

            img = preprocess_image(image, model_name)
            if model_name == "MLP":

              st.write("Processed Image")

              st.image(
                img[0],
                width=200
              )
            

            pred = model.predict(img)
            result = np.argmax(pred)

            st.success(f"Prediction: {result}")
            st.bar_chart(pred[0])

# ================= ABOUT =================
elif page == "📊 About":

    st.title("📊 Model Information")

    st.write(f"""
    - Selected Model: **{model_name}**
    - Dataset: MNIST
    - Task: Digit classification (0–9)
    """)

    if model_name == "MLP":
        st.code("Flatten → Dense(128) → Dense(10)")

    elif model_name == "CNN":
        st.code("Conv2D → MaxPooling → Flatten → Dense → Softmax")

    elif model_name == "RNN":
        st.code("LSTM → Dense → Softmax")

# ================= COMPARISON =================
elif page == "📄 Comparison":

    st.title("📊 Model Performance Comparison")

    df = evaluate_all_models()

    st.dataframe(df)

    st.markdown("### 📈 Accuracy Comparison")

    st.bar_chart(df.set_index("Model")["Accuracy"])

    st.markdown("### 📉 Loss Comparison")

    st.bar_chart(df.set_index("Model")["Loss"])

    best = df.loc[df["Accuracy"].idxmax()]

    st.success(f"🏆 Best Model: {best['Model']} → Accuracy: {best['Accuracy']:.2f}")

# ================= CONFUSION MATRIX =================
elif page == "🔷 Confusion Matrix":

    st.title("🔷 Confusion Matrix")

    model_path = f"results/models/{model_name.lower()}.h5"

    if model is None:
        st.error("Model not found. Train first!")
    else:

        cm = get_confusion_matrix(model_path, model_name)

        fig, ax = plt.subplots(figsize=(8,6))

        sns.heatmap(
            cm,
            annot=False,
            cmap="Blues",
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix - {model_name}")

        st.pyplot(fig)