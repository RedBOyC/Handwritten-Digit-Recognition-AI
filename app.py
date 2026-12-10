import streamlit as st
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps


def ReLU(t):
    return np.maximum(0, t)

def ReLU_der(t):
    return np.where(t > 0, 1, 0)  # when entry of t >0, it returns 1, else 0

def softmax(z):
    z_exp=np.exp(z - np.max(z))
    z_exp_sum=np.sum(z_exp)
    z_softmax=z_exp / z_exp_sum
    return z_softmax


def forward(x, W, V, K, b, c, d):
    global z1, h1, z2, h2, z3, y_hat
    z1= (W.T @ x ) + b
    h1= ReLU(z1)

    z2= (V.T @ h1) + c
    h2=ReLU(z2)

    z3=(K.T @ h2) + d
    y_hat=softmax(z3)
    return y_hat

def preprocess(image):
    gray=image.convert("L")
    gray=gray.resize((28, 28), Image.Resampling.LANCZOS)
    array=np.asarray(gray, dtype=np.float64) / 255.0
    return array.reshape(784, 1)

st.title("Zet's Handwritten Recogniztion AI")
st.caption("Undergraduate project")
MODEL_path=Path(__file__).resolve().parent /"models"/"mnsit_parameters_9191.npz"
@st.cache_resource
def load_model(path):
    with np.load(path, allow_pickle= False) as params:
        return tuple(params[name].copy() for name in ("W", "V", "K", "b", "c", "d"))

W, V, K, b, c, d= load_model(str(MODEL_path))

uploaded=st.file_uploader("Upload a white digit on a black canvas", type=["png", "jpg" , "jpeg"])

if uploaded is not None:
    image=Image.open(uploaded)
    st.image(image, caption="Uploaded image", width=180)
    x=preprocess(image)
    probabilities=forward(x, W, V, K, b, c, d)
    prediction=int(np.argmax(probabilities))
    st.write("Predicted digit:", prediction)
    st.write("Model probability:", float(probabilities[prediction, 0]))



 