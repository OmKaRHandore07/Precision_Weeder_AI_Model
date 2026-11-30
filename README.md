# Precision Agricultural Weeder — YOLOv8 Segmentation & Coordinate Pipeline

- **GitHub Repository:** [https://github.com/OmKaRHandore07/Precision_Weeder_AI_Model](https://github.com/OmKaRHandore07/Precision_Weeder_AI_Model)
- **Live Demo (Render):** [https://precision-weeder-ai-model.onrender.com](https://precision-weeder-ai-model.onrender.com)

Instance segmentation pipeline using **YOLOv8** and **OpenCV** (`iou=0.3`, `conf=0.45`) to detect crop canopies, extract stable centers via minimum enclosing circles (`cv2.minEnclosingCircle`), suppress duplicate detections (`DUPLICATE_DIST_PX = 65`), and generate millimeter offsets (`dx_mm`, `dy_mm`) and `<CROP,id,dx_mm,dy_mm>` serial packets for an ESP32 controller.

## Project Structure
- `app.py` — Gradio web demo interface
- `inference.py` — YOLOv8 segmentation, centroid extraction, offset calculation, and ESP32 packet formatting
- `models/best.pt` — Trained crop segmentation weights
- `dataset/data.yaml` & `dataset/sample_images/` — Dataset configuration and sample field images
- `requirements.txt` & `.gitignore` — Dependencies and Git ignore rules

## Run Locally
```bash
git clone [https://github.com/OmKaRHandore07/Precision_Weeder_AI_Model.git](https://github.com/OmKaRHandore07/Precision_Weeder_AI_Model.git)
cd Precision_Weeder_AI_Model
pip install -r requirements.txt
python app.py