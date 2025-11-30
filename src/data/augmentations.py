from typing import Optional

import albumentations as A


def get_train_transforms(img_size: int = 640) -> A.Compose:
    """
    构建训练阶段的数据增强流水线，适合小样本场景以增加多样性。
    """
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, value=(114, 114, 114)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Rotate(limit=10, p=0.3),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.MotionBlur(blur_limit=3, p=0.2),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.3),
    )


def get_val_transforms(img_size: int = 640) -> A.Compose:
    """
    构建验证与测试的数据处理，仅做尺度与填充。
    """
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, value=(114, 114, 114)),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.0),
    )


__all__ = ["get_train_transforms", "get_val_transforms"]
