import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image
from ultralytics import YOLO
import tempfile
import os

st.set_page_config(page_title="Birds vs Drones", layout="wide")
st.title("Birds vs Drones Detection System")
st.write("YOLO localizes flying objects; MobileNetV2 classifies fallback cases.")

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE, "models", "birds_vs_drones_mobilenetv2.h5")
MODEL_URL = ("https://github.com/ahmedashrafabdeltawab/birds-vs-drones-detection/"
             "releases/download/v1.0/birds_vs_drones_mobilenetv2.h5")


@st.cache_resource
def load_classifier():
    """Load the MobileNetV2 classifier, downloading it from the GitHub release on first run."""
    if not os.path.exists(MODEL_PATH):
        import urllib.request
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with st.spinner("Downloading classifier weights (~300 MB, first run only)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return load_model(MODEL_PATH)

@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")  # Ultralytics downloads the COCO weights automatically

classifier = load_classifier()
yolo_model = load_yolo()

LABELS = ["Bird", "Drone"]
FLYING_IDS = {4, 14, 33, 34, 38}       # COCO classes treated as candidates
YOLO_LABEL = {14: "Bird", 4: "Drone"}  # direct trust mapping

# Sidebar
mode = st.sidebar.selectbox(
    "Detection Mode",
    ["Image Detection", "Video Detection", "Webcam (Real-time)"],
)
yolo_conf = st.sidebar.slider("YOLO detection confidence", 0.05, 0.9, 0.25, 0.05)
clf_thresh = st.sidebar.slider("Classifier confidence threshold", 0.5, 0.99, 0.70, 0.01)
filter_flying = st.sidebar.checkbox("Only classify flying-object candidates (recommended)", True)
fallback = st.sidebar.checkbox("If YOLO finds nothing, classify the whole image", True)
frame_skip = st.sidebar.slider("Video frame skip (process 1 of N)", 1, 10, 2)


def letterbox(img, size=224):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None
    s = size / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    t, l = (size - nh) // 2, (size - nw) // 2
    return cv2.copyMakeBorder(
        r, t, size - nh - t, l, size - nw - l, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

def classify(crop_bgr):
    if crop_bgr is None or crop_bgr.size == 0:
        return "Unknown", 0.0
    boxed = letterbox(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), 224)
    if boxed is None:
        return "Unknown", 0.0
    arr = np.expand_dims(boxed.astype("float32") / 255.0, 0)
    pred = classifier.predict(arr, verbose=0)[0]
    idx = int(np.argmax(pred))
    prob = float(pred[idx])
    label = LABELS[idx]
    return (label if prob >= clf_thresh else f"Uncertain ({label})"), prob * 100

def color_of(label):
    if label.startswith("Bird"):
        return (0, 255, 0)
    if label.startswith("Drone"):
        return (0, 0, 255)
    return (0, 200, 255)

def draw(frame, x1, y1, x2, y2, label, conf):
    c = color_of(label)
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
    txt = f"{label}: {conf:.1f}%"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(y1 - 8, th + 4)
    cv2.rectangle(frame, (x1, y - th - 6), (x1 + tw + 6, y + 2), c, -1)
    cv2.putText(frame, txt, (x1 + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def process(frame):
    h, w = frame.shape[:2]
    results = yolo_model.predict(frame, conf=yolo_conf, verbose=False)
    findings, kept = [], False
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cid = int(b.cls[0])
            if filter_flying and cid not in FLYING_IDS:
                continue
            kept = True
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            if cid in YOLO_LABEL:
                label, conf = YOLO_LABEL[cid], float(b.conf[0]) * 100
            else:
                p = int(0.1 * max(x2 - x1, y2 - y1))
                crop = frame[max(0, y1 - p):min(h, y2 + p), max(0, x1 - p):min(w, x2 + p)]
                label, conf = classify(crop)
            draw(frame, x1, y1, x2, y2, label, conf)
            findings.append((label, conf))
    if not kept and fallback:
        label, conf = classify(frame)
        cv2.putText(
            frame, f"Whole-image: {label} ({conf:.1f}%)",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_of(label), 2,
        )
        findings.append((label, conf))
    return frame, findings


if mode == "Image Detection":
    f = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if f:
        rgb = np.array(Image.open(f).convert("RGB"))
        out, findings = process(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not findings:
            st.warning("No objects detected.")
        else:
            st.success(f"Detected {len(findings)} object(s).")
            for i, (l, c) in enumerate(findings, 1):
                st.write(f"{i}. **{l}** — {c:.1f}%")
        st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)

elif mode == "Video Detection":
    f = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv"])
    if f:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read()); tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        ph, last, i = st.empty(), None, 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % frame_skip != 0 and last is not None:
                ph.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), use_container_width=True)
                continue
            last, _ = process(frame)
            ph.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), use_container_width=True)
        cap.release()
        st.success("Video processing finished.")

else:
    cam = st.sidebar.number_input("Camera index", 0, 5, 0, 1)
    run = st.checkbox("Start webcam")
    ph = st.empty()
    if run:
        cap = cv2.VideoCapture(int(cam), cv2.CAP_DSHOW)
        if not cap.isOpened():
            st.error(f"Could not open camera {cam}.")
        else:
            last, i = None, 0
            while run:
                ok, frame = cap.read()
                if not ok:
                    break
                i += 1
                if i % frame_skip != 0 and last is not None:
                    ph.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), use_container_width=True)
                    continue
                last, _ = process(frame)
                ph.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), use_container_width=True)
            cap.release()
