import numpy as np

from src.models.pcb_detector import PCBDefectDetector


class DummyTensor:
    """
    伪造的张量对象，模拟YOLO输出。
    """

    def __init__(self, arr):
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class DummyBoxes:
    """
    伪造的检测框集合。
    """

    def __init__(self):
        self.xyxy = DummyTensor(np.array([[0, 0, 10, 10]], dtype=float))
        self.conf = DummyTensor(np.array([0.5], dtype=float))
        self.cls = DummyTensor(np.array([0], dtype=float))


class DummyResult:
    """
    伪造的单张图片检测结果。
    """

    def __init__(self):
        self.boxes = DummyBoxes()
        self.path = "dummy.jpg"


class DummyModel:
    """
    伪造的YOLO模型，仅返回固定结果。
    """

    def predict(self, *args, **kwargs):
        return [DummyResult()]


def test_detector_init():
    """
    初始化包装类不应抛出异常。
    """
    detector = PCBDefectDetector(load_model=False)
    assert detector.model is None


def test_detector_predict_mock(monkeypatch):
    """
    使用伪造模型验证predict输出结构。
    """
    detector = PCBDefectDetector(load_model=False)
    detector.model = DummyModel()
    preds = detector.predict("whatever")
    assert len(preds) == 1
    assert preds[0]["class"] == 0
    assert isinstance(preds[0]["bbox"], list)
