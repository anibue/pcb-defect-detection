import base64
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from PIL import Image


def draw_detections(
    image_path: str,
    detections: List[Dict[str, Any]],
    class_names: List[str],
    save_path: Optional[str] = None,
) -> np.ndarray:
    """
    在图像上绘制检测结果，便于快速查看模型输出。
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        cls_id = int(det.get("class", det.get("cls", 0)))
        score = float(det["score"])
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{class_names[cls_id]}:{score:.2f}"
        cv2.putText(img, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_path, img)
    return img


def encode_image_to_base64(image_array: np.ndarray) -> str:
    """
    将图像编码为base64字符串，便于API返回。
    """
    img_rgb = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    buffer = BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


__all__ = ["draw_detections", "encode_image_to_base64"]
