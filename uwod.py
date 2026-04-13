import os
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt

# Set up directories
ROOT_DIR = 'C:/Users/silve/Downloads/archive/aquarium_pretrain'
TRAIN_IMG_DIR = os.path.join(ROOT_DIR, 'train/images/train_img.jpg')
TEST_IMG_DIRS = [
    "C:/Users/silve/Downloads/archive/aquarium_pretrain/test/images/IMG_2574_jpeg_jpg.rf.ca0c3ad32384309a61e92d9a8bef87b9.jpg",
    "C:/Users/silve/Downloads/archive/aquarium_pretrain/test/images/IMG_2434_jpeg_jpg.rf.8b20d3270d4fbc497c64125273f46ecb.jpg",
    "C:/Users/silve/Downloads/archive/aquarium_pretrain/test/images/IMG_2387_jpeg_jpg.rf.09b38bacfab0922a3a6b66480f01b719.jpg",
    "C:/Users/silve/Downloads/archive/aquarium_pretrain/test/images/IMG_3173_jpeg_jpg.rf.09b38bacfab0922a3a6b66480f01b719.jpg",
    "C:/Users/silve/Downloads/archive/aquarium_pretrain/test/images/IMG_3134_jpeg_jpg.rf.09b38bacfab0922a3a6b66480f01b719.jpg"
]

# Initialize YOLO model
@st.cache_resource
def load_model():
    st.info("Loading YOLO model...")
    return YOLO('yolov8n.pt')

# Function to enhance and display images
def read_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        st.warning(f"Error: Unable to read image at {image_path}")
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Function to perform object detection
def detect_objects(model, image):
    results = model(image)
    for result in results:
        detected_img = result.plot()  # Get BGR image with detections
        return Image.fromarray(detected_img[..., ::-1])  # Convert to RGB for display

# Streamlit app layout
st.title("Underwater Object Detection with YOLO")
st.sidebar.header("Navigation")
page = st.sidebar.selectbox("Choose a page:", ["Home", "Train Model", "Test Detection"])

# Home page
if page == "Home":
    st.subheader("Welcome to the Underwater Object Detection App!")
    st.write("This app demonstrates object detection using YOLO for underwater images.")

    # Display train image
    train_img = read_image(TRAIN_IMG_DIR)
    if train_img is not None:
        st.image(train_img, caption="Sample Training Image", use_column_width=True)

# Train Model page
elif page == "Train Model":
    st.subheader("Train YOLO Model")
    st.write("This will train the YOLO model on the dataset. (This process can take time.)")

    if st.button("Train Model"):
        model = load_model()
        st.info("Training YOLO model... Please wait.")
        model.train(data=os.path.join(ROOT_DIR, 'data.yaml'), epochs=20)
        st.success("Training completed!")

# Test Detection page
elif page == "Test Detection":
    st.subheader("Test YOLO Object Detection")
    st.write("Upload an image or select a test image from the dataset.")

    # Upload image
    uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    selected_img_path = st.selectbox("Or choose a test image:", TEST_IMG_DIRS)

    # Load YOLO model
    model = load_model()

    if uploaded_img is not None:
        img = Image.open(uploaded_img)
        st.image(img, caption="Uploaded Image", use_column_width=True)
        st.info("Performing object detection...")
        result_img = detect_objects(model, np.array(img))
        st.image(result_img, caption="Detection Results", use_column_width=True)

    elif selected_img_path:
        img = read_image(selected_img_path)
        if img is not None:
            st.image(img, caption=f"Selected Image: {os.path.basename(selected_img_path)}", use_column_width=True)
            st.info("Performing object detection...")
            result_img = detect_objects(model, img)
            st.image(result_img, caption="Detection Results", use_column_width=True)