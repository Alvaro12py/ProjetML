import os
import time
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import librosa
import soundfile as sf

from pathlib import Path
from datetime import datetime
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# ================= CONFIG PAGE =================
st.set_page_config(
    page_title="VoiceEmotion AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= THEME SOMBRE =================
BG = "#0F1220"
CARD = "#1C1F33"
PRIMARY = "#7B6CFF"
ACCENT = "#00E0B8"

st.markdown(f"""
<style>
.stApp {{ background:{BG}; color:#F5F6FA; font-family:Inter,sans-serif; }}
.header {{ background:linear-gradient(135deg,{PRIMARY},{ACCENT});
          padding:30px; border-radius:20px; text-align:center; }}
.card {{ background:{CARD}; padding:20px; border-radius:16px;
        box-shadow:0 12px 30px rgba(0,0,0,.4); margin-top:15px; }}
.progress {{ height:18px; border-radius:9px; }}
.label {{ display:flex; justify-content:space-between; font-weight:600; }}
.stButton>button {{
    background:linear-gradient(135deg,{PRIMARY},{ACCENT});
    color:white; border-radius:14px; font-weight:700; padding:12px 24px;
}}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("""
<div class="header">
<h1>🎙️ VoiceEmotion AI</h1>
<p>Détection intelligente des émotions dans la voix humaine</p>
</div>
""", unsafe_allow_html=True)

# ================= SESSION STATE =================
if "history" not in st.session_state:
    st.session_state.history = []

# ================= CONSTANTES =================
DEFAULT_EMOTION_MAP = {
    0: "Neutre",
    1: "Calme",
    2: "Joie",
    3: "Tristesse",
    4: "Colère",
    5: "Peur",
    6: "Dégoût",
    7: "Surprise"
}

EMOJI_MAP = {
    "Joie": "🎉", "Tristesse": "😭", "Colère": "😡",
    "Peur": "😱", "Neutre": "😐", "Calme": "😌",
    "Dégoût": "🤢", "Surprise": "😮"
}

# ================= LOAD MODEL =================
@st.cache_resource
def load_resources():
    model = load_model("emotion_detection_model.keras")
    le = None
    if Path("classes.npy").exists():
        le = LabelEncoder()
        le.classes_ = np.load("classes.npy", allow_pickle=True)
    return model, le

model, le = load_resources()

# ================= AUDIO FEATURES =================
def extract_features(path, n_mfcc=40):
    y, sr = librosa.load(path, sr=22050)
    y, _ = librosa.effects.trim(y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

# ================= SIDEBAR =================
with st.sidebar:
    st.header("⚙️ Paramètres")
    n_mfcc = st.slider("Nombre de MFCC", 13, 64, 40)

# ================= MAIN UI =================
col1, col2 = st.columns(2)

with col1:
    st.subheader("🎧 Entrée audio")
    uploaded = st.file_uploader("Importer un fichier audio", type=["wav", "mp3", "ogg"])
    run = st.button("🚀 Analyser")

with col2:
    st.subheader("📊 Résultat")

# ================= PREDICTION =================
if run and uploaded:
    with st.spinner("Analyse en cours..."):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.write(uploaded.read())
        tmp.close()

        start = time.time()
        features = extract_features(tmp.name, n_mfcc)
        X = np.expand_dims(features.reshape(1, -1), axis=2)

        preds = model.predict(X)
        duration = time.time() - start

        preds = preds.flatten()
        top_idx = int(np.argmax(preds))
        confidence = float(preds[top_idx])

        # ========= CORRECTION DÉFINITIVE =========
        if le is not None:
            raw_label = le.inverse_transform([top_idx])[0]
            if isinstance(raw_label, (int, np.integer)):
                predicted_label = DEFAULT_EMOTION_MAP.get(int(raw_label), "Inconnu")
            else:
                predicted_label = str(raw_label)

            class_names = []
            for c in le.classes_:
                if isinstance(c, (int, np.integer)):
                    class_names.append(DEFAULT_EMOTION_MAP.get(int(c), f"class_{c}"))
                else:
                    class_names.append(str(c))
        else:
            predicted_label = DEFAULT_EMOTION_MAP[top_idx]
            class_names = list(DEFAULT_EMOTION_MAP.values())

        emoji = EMOJI_MAP.get(predicted_label, "🙂")

        # ================= DISPLAY =================
        with col2:
            st.markdown(f"""
            <div class="card">
                <div style="font-size:64px;text-align:center">{emoji}</div>
                <h2 style="text-align:center">{predicted_label.upper()}</h2>
                <p style="text-align:center">Confiance : <b>{confidence:.1%}</b></p>
                <p style="text-align:center">Temps : {duration:.2f} s</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### Probabilités")
            for cls, prob in zip(class_names, preds):
                st.markdown(f"""
                <div class="label"><span>{cls}</span><span>{prob:.1%}</span></div>
                <div class="progress" style="width:{prob*100:.1f}%;
                     background:linear-gradient(90deg,{PRIMARY},{ACCENT})"></div>
                """, unsafe_allow_html=True)

        st.session_state.history.append({
            "time": datetime.now(),
            "emotion": predicted_label,
            "confidence": confidence,
            "duration": duration
        })

        os.remove(tmp.name)

# ================= HISTORY =================
st.markdown("---")
st.subheader("📈 Historique")

if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)
else:
    st.info("Aucune analyse enregistrée.")
