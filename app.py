from pathlib import Path
import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

from inference import run_segmentation

MODEL_PATH = Path("models/best.pt")
SAMPLE_DIR = Path("dataset/sample_images")

model = YOLO(str(MODEL_PATH))

sample_files = []
if SAMPLE_DIR.exists():
    sample_files = [
        str(p)
        for p in sorted(SAMPLE_DIR.iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ]


def predict_ui(image_rgb: np.ndarray, conf: float, min_area: float, mm_per_px: float):
    if image_rgb is None:
        return None, [], "No image provided."

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    annotated_rgb, rows, packets = run_segmentation(
        image_bgr=image_bgr,
        model=model,
        conf_threshold=conf,
        min_area_px=min_area,
        mm_per_pixel=mm_per_px,
    )
    return annotated_rgb, rows, packets or "No crops detected."


with gr.Blocks(title="Precision Weeder — YOLOv8 Segmentation Demo") as demo:
    gr.Markdown("# Precision Agricultural Weeder — YOLOv8 Instance Segmentation Demo")
    gr.Markdown(
        "Detects crop canopies, computes stable enclosing-circle centers, converts offsets to millimeters "
        "relative to the image center, and formats coordinate packets for an ESP32 controller."
    )

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="numpy", label="Input Field Image")
            conf_slider = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="Confidence Threshold")
            area_slider = gr.Slider(200, 5000, value=1200, step=100, label="Min Area (px²)")
            mm_input = gr.Number(value=0.52, label="Scale (mm per pixel)")
            run_btn = gr.Button("Run Segmentation", variant="primary")

        with gr.Column():
            output_img = gr.Image(type="numpy", label="Segmented Output & Centroids")
            packet_box = gr.Textbox(label="ESP32 Serial Packets", lines=5)

    coords_table = gr.Dataframe(
        headers=["ID", "cx (px)", "cy (px)", "dx (mm)", "dy (mm)", "Area (px²)", "Conf", "ESP32 Packet"],
        label="Detected Crop Coordinates",
    )

    if sample_files:
        gr.Examples(examples=[[f] for f in sample_files], inputs=[input_img], label="Sample Field Images")

    run_btn.click(
        fn=predict_ui,
        inputs=[input_img, conf_slider, area_slider, mm_input],
        outputs=[output_img, coords_table, packet_box],
    )

import os

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )