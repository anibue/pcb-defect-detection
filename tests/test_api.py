import os
import numpy as np
import cv2
from fastapi.testclient import TestClient

os.environ["PCB_LOAD_MODEL"] = "0"

from src.api import server
from src.models.pcb_detector import PCBDefectDetector


class DummyTensor:
    """
    伪造张量，模拟YOLO输出。
    """

    def __init__(self, arr):
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class DummyBoxes:
    """
    伪造检测框集合。
    """

    def __init__(self):
        self.xyxy = DummyTensor(np.array([[0, 0, 10, 10]], dtype=float))
        self.conf = DummyTensor(np.array([0.8], dtype=float))
        self.cls = DummyTensor(np.array([0], dtype=float))


class DummyResult:
    """
    伪造单张图片检测结果。
    """

    def __init__(self):
        self.boxes = DummyBoxes()
        self.path = "dummy.jpg"


class DummyModel:
    """
    伪造模型预测函数。
    """

    def predict(self, *args, **kwargs):
        return [DummyResult()]


def test_health():
    """
    健康检查应返回ok。
    """
    client = TestClient(server.app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_infer_image(monkeypatch, tmp_path):
    """
    使用伪造模型测试推理接口结构。
    """
    detector = PCBDefectDetector(load_model=False)
    detector.model = DummyModel()
    monkeypatch.setattr(server, "detector", detector)
    monkeypatch.setattr(server, "CLASS_NAMES", ["defect"])

    img = np.zeros((20, 20, 3), dtype=np.uint8)
    img_path = tmp_path / "tmp.jpg"
    cv2.imwrite(str(img_path), img)
    client = TestClient(server.app)
    with open(img_path, "rb") as f:
        res = client.post("/infer/image", files={"file": ("tmp.jpg", f, "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    assert "detections" in body
    assert len(body["detections"]) == 1
