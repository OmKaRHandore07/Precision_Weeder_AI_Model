# Precision Agricultural Weeder — YOLOv8 Segmentation & Coordinate Pipeline

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-blue)](PASTE_YOUR_HUGGING_FACE_SPACE_URL_HERE)

Instance segmentation pipeline built with **YOLOv8** and **OpenCV** to detect crops in field imagery, compute stable center coordinates (`cx, cy` and `dx_mm, dy_mm`) using minimum enclosing circles, suppress duplicate masks, and generate `<CROP,id,dx_mm,dy_mm>` packets for an ESP32 controller.

## Dataset
- **Source / Configuration:** `dataset/data.yaml` and representative samples in `dataset/sample_images/`.
- **Full Dataset:** *Add your Kaggle / Hugging Face dataset link here if the full dataset is hosted externally.*

## Local Setup & Run
```bash
git clone [https://github.com/](https://github.com/)<your-github-username>/precision-weeder-jtp.git
cd precision-weeder-jtp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py