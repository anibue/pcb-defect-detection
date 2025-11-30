from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class YoloPCBDataset(Dataset):
    """
    简单的YOLO格式数据集读取器，支持Albumentations增强。
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        transforms=None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transforms = transforms
        self.image_paths = sorted(
            [p for p in self.images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
        if not self.image_paths:
            raise RuntimeError(f"未找到图像: {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_labels(self, label_path: Path) -> Tuple[List[List[float]], List[int]]:
        """
        读取YOLO标签，返回bbox列表与类别列表。
        """
        boxes: List[List[float]] = []
        labels: List[int] = []
        if not label_path.exists():
            return boxes, labels
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                bbox = list(map(float, parts[1:]))
                labels.append(cls)
                boxes.append(bbox)
        return boxes, labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_path = self.image_paths[idx]
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        boxes, labels = self._load_labels(label_path)
        class_labels = labels.copy()
        if self.transforms:
            transformed = self.transforms(image=img, bboxes=boxes, class_labels=class_labels)
            img = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["class_labels"]
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        if boxes_tensor.numel() == 0:
            boxes_tensor = boxes_tensor.reshape(0, 4)
        sample = {
            "image": img,
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "path": str(image_path),
            "size": (h, w),
        }
        return sample


__all__ = ["YoloPCBDataset"]
