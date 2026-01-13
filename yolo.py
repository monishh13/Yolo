import streamlit as st
from ultralytics import YOLO
import cv2

st.set_page_config(page_title="YOLO DETECTION", layout="wide")
st.title("YOLO DETECTION")

model = YOLO("yolov10n.pt")

start = st.checkbox("Start Webcam Detection")
stop = st.button("Stop")

frame_placeholder = st.empty()

if start:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("Unable to read from webcam")
            break

        results = model(frame, conf=0.5)
        annotated = results[0].plot()

        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")

        if stop:
            break

    cap.release()
