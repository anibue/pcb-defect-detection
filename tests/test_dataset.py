import cv2
import numpy as np
import pytest

from src.data.dataset import YoloPCBDataset
from src.data.augmentations import get_train_transforms


def create_dummy_sample(tmp_path):
    """
    创建简易的伪造数据用于测试。
    """
    img_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (70, 70), (255, 255, 255), -1)
    img_path = img_dir / "sample.jpg"
    cv2.imwrite(str(img_path), img)
    label_path = label_dir / "sample.txt"
    label_path.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    return img_dir, label_dir


def test_dataset_load(tmp_path):
    """
    验证数据集能正常读取并返回张量。
    """
    img_dir, label_dir = create_dummy_sample(tmp_path)
    ds = YoloPCBDataset(str(img_dir), str(label_dir))
    sample = ds[0]
    assert sample["image"].shape[1:] == (100, 100)
    assert sample["boxes"].shape[1] == 4
    assert (sample["boxes"] >= 0).all() and (sample["boxes"] <= 1).all()


def test_dataset_augmentations(tmp_path):
    """
    验证增强后bbox仍然保持合法范围。
    """
    img_dir, label_dir = create_dummy_sample(tmp_path)
    transforms = get_train_transforms(img_size=120)
    ds = YoloPCBDataset(str(img_dir), str(label_dir), transforms=transforms)
    sample = ds[0]
    assert sample["image"].shape[1:] == (120, 120)
    assert (sample["boxes"] >= 0).all() and (sample["boxes"] <= 1).all()
