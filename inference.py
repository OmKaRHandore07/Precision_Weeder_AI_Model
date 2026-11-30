import cv2
import numpy as np
from ultralytics import YOLO


def run_segmentation(
    image_bgr: np.ndarray,
    model: YOLO,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.30,
    min_area_px: float = 1200.0,
    mm_per_pixel: float = 0.52,
    duplicate_dist_px: float = 65.0,
):
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid or empty image provided.")

    h, w, _ = image_bgr.shape
    center_x = w // 2
    center_y = h // 2

    results = model.predict(
        image_bgr,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=640,
        verbose=False,
    )[0]

    detected_crops = []

    if results.masks is not None and results.boxes is not None:
        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        mask_data = []
        for idx, poly in enumerate(results.masks.xy):
            if len(poly) < 3:
                continue
            mask_data.append((float(confs[idx]), boxes_xyxy[idx], poly))

        # Process highest-confidence detections first so duplicates are dropped cleanly
        mask_data.sort(key=lambda item: item[0], reverse=True)

        for conf, box, poly in mask_data:
            poly32 = poly.astype(np.float32)
            area = float(cv2.contourArea(poly32))
            if area < min_area_px:
                continue

            (x_center, y_center), _ = cv2.minEnclosingCircle(poly32)
            cx, cy = float(x_center), float(y_center)

            if any(
                np.hypot(cx - existing["cx"], cy - existing["cy"]) < duplicate_dist_px
                for existing in detected_crops
            ):
                continue

            dx_mm = (cx - center_x) * mm_per_pixel
            dy_mm = (center_y - cy) * mm_per_pixel
            x1, y1, x2, y2 = box

            detected_crops.append(
                {
                    "id": 0,
                    "cx": round(cx, 1),
                    "cy": round(cy, 1),
                    "dx_mm": round(dx_mm, 1),
                    "dy_mm": round(dy_mm, 1),
                    "area_px": round(area, 1),
                    "conf": round(conf, 3),
                    "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                    "poly": poly.astype(np.int32),
                }
            )

    detected_crops.sort(key=lambda item: item["dy_mm"])
    for rank, crop in enumerate(detected_crops, start=1):
        crop["id"] = rank

    annotated = image_bgr.copy()
    cv2.line(annotated, (center_x, 0), (center_x, h), (255, 255, 255), 1)
    cv2.line(annotated, (0, center_y), (w, center_y), (255, 255, 255), 1)
    cv2.circle(annotated, (center_x, center_y), 5, (255, 255, 0), -1)

    table_rows = []
    esp32_packets = []

    for crop in detected_crops:
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [crop["poly"]], (0, 230, 0))
        cv2.addWeighted(overlay, 0.40, annotated, 0.60, 0, annotated)
        cv2.polylines(annotated, [crop["poly"]], True, (0, 255, 0), 2)

        ix, iy = int(crop["cx"]), int(crop["cy"])
        cv2.circle(annotated, (ix, iy), 6, (0, 0, 255), -1)
        cv2.circle(annotated, (ix, iy), 20, (0, 0, 255), 1)

        tag = f"#{crop['id']} X:{crop['dx_mm']:+.1f}mm Y:{crop['dy_mm']:+.1f}mm"
        cv2.putText(
            annotated,
            tag,
            (ix - 50, iy - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            2,
        )

        packet = f"<CROP,{crop['id']},{crop['dx_mm']:+.1f},{crop['dy_mm']:+.1f}>"
        esp32_packets.append(packet)
        table_rows.append(
            [
                crop["id"],
                crop["cx"],
                crop["cy"],
                crop["dx_mm"],
                crop["dy_mm"],
                crop["area_px"],
                crop["conf"],
                packet,
            ]
        )

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return annotated_rgb, table_rows, "\n".join(esp32_packets)