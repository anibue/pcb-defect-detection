from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from ultralytics import YOLO

from src.utils.logging_utils import logger, setup_logging


class PCBDefectDetector:
    """
    封装YOLOv8模型的训练、评估与推理，便于在小样本PCB缺陷场景快速迭代。
    """

    def __init__(self, model_path: Optional[str] = "yolov8n.pt", device: Optional[str] = None, load_model: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path or "yolov8n.pt"
        self.model: Optional[YOLO] = YOLO(self.model_path) if load_model else None
        logger.info(f"使用设备: {self.device}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        加载YAML配置文件，返回字典配置。
        """
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cfg

    def _ensure_model(self) -> None:
        """
        确保模型已经加载，避免空指针。
        """
        if self.model is None:
            self.model = YOLO(self.model_path)

    def train(self, config_path: str) -> None:
        """
        根据配置启动训练，使用COCO预训练权重进行微调。
        """
        cfg = self._load_config(config_path)
        setup_logging(cfg.get("logging", {}).get("save_dir", "logs"))
        data_cfg = {
            "train": cfg["data"]["train"],
            "val": cfg["data"]["val"],
            "test": cfg["data"].get("test"),
            "names": cfg["data"]["names"],
            "nc": cfg["data"]["nc"],
        }
        model_args = cfg["model"]
        self.device = model_args.get("device", self.device)
        self._ensure_model()
        logger.info("开始训练YOLOv8模型...")
        results = self.model.train(
            data=data_cfg,
            imgsz=model_args.get("imgsz", 640),
            epochs=model_args.get("epochs", 50),
            batch=model_args.get("batch", 8),
            lr0=model_args.get("lr0", 0.001),
            weight_decay=model_args.get("weight_decay", 0.0005),
            patience=model_args.get("patience", 10),
            workers=model_args.get("workers", 2),
            device=self.device,
            freeze=model_args.get("freeze", 0),
            project=model_args.get("project", "runs/train"),
            name=model_args.get("name_suffix", "pcb_defects"),
            verbose=model_args.get("verbose", False),
            pretrained=model_args.get("pretrained", True),
        )
        metrics_file = Path(cfg.get("logging", {}).get("metrics_file", "logs/metrics.csv"))
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            metrics_dict = results.results_dict
        except Exception:
            metrics_dict = {}
        if metrics_dict:
            header = ",".join(metrics_dict.keys())
            values = ",".join(str(v) for v in metrics_dict.values())
            if not metrics_file.exists():
                metrics_file.write_text(header + "\n", encoding="utf-8")
            with metrics_file.open("a", encoding="utf-8") as f:
                f.write(values + "\n")
        logger.info("训练完成")

    def evaluate(self, config_path: str) -> Dict[str, Any]:
        """
        在验证或测试集上评估模型，返回关键指标。
        """
        cfg = self._load_config(config_path)
        setup_logging(cfg.get("logging", {}).get("save_dir", "logs"))
        data_cfg = {
            "train": cfg["data"]["train"],
            "val": cfg["data"]["val"],
            "test": cfg["data"].get("test"),
            "names": cfg["data"]["names"],
            "nc": cfg["data"]["nc"],
        }
        model_args = cfg["model"]
        self.device = model_args.get("device", self.device)
        self._ensure_model()
        logger.info("开始评估YOLOv8模型...")
        results = self.model.val(
            data=data_cfg,
            imgsz=model_args.get("imgsz", 640),
            device=self.device,
            split="val",
        )
        try:
            metrics = results.results_dict
        except Exception:
            metrics = {}
        logger.info(f"评估指标: {metrics}")
        return metrics

    def predict(
        self,
        source: Any,
        imgsz: int = 640,
        conf: float = 0.25,
        save_dir: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        对图像、文件夹或视频流进行推理，返回标准化的检测结果列表。
        """
        self._ensure_model()
        predictions: List[Dict[str, Any]] = []
        results = self.model.predict(source=source, imgsz=imgsz, conf=conf, device=self.device, save=bool(save_dir))
        for res in results:
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy()
            for bbox, score, cls_id in zip(boxes, scores, classes):
                predictions.append(
                    {
                        "bbox": bbox.tolist(),
                        "score": float(score),
                        "class": int(cls_id),
                        "path": res.path,
                    }
                )
        return predictions


__all__ = ["PCBDefectDetector"]
