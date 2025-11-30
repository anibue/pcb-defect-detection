from typing import List, Dict
import numpy as np


def compute_image_uncertainty(detections: List[Dict], method: str = "margin") -> float:
    """
    针对单张图像的检测结果计算不确定性分数，数值越大表示越不确定。
    """
    if not detections:
        return 1.0
    scores = np.array([det["score"] for det in detections], dtype=float)
    if method == "entropy":
        probs = scores / (scores.sum() + 1e-8)
        entropy = -(probs * np.log(probs + 1e-8)).sum()
        return float(entropy)
    if method == "margin":
        top2 = np.sort(scores)[-2:] if len(scores) >= 2 else np.array([scores.max(), 0.0])
        margin = top2[-1] - top2[-2] if len(top2) == 2 else top2[-1]
        return float(1.0 - margin)
    if method == "least_confidence":
        return float(1.0 - scores.max())
    return float(1.0 - scores.mean())


__all__ = ["compute_image_uncertainty"]
