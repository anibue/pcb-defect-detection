import os
import tempfile
from pathlib import Path
from typing import List, Optional

import uvicorn
import yaml
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from src.models.pcb_detector import PCBDefectDetector
from src.utils.visualization import draw_detections, encode_image_to_base64
from src.utils.logging_utils import logger, setup_logging


class Detection(BaseModel):
    bbox: List[float]
    score: float
    cls: int
    label: str


class InferenceResponse(BaseModel):
    detections: List[Detection]
    image_base64: Optional[str] = None


def load_class_names(config_path: str) -> List[str]:
    """
    从配置文件读取类别名称，缺省返回常见PCB缺陷类别。
    """
    default_names = [
        "missing_component",
        "solder_bridge",
        "misalignment",
        "tombstoning",
        "polarity_error",
        "cold_solder",
    ]
    if not Path(config_path).exists():
        return default_names
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("data", {}).get("names", default_names)


app = FastAPI(title="PCB Defect Detection API", version="0.1.0")

CONFIG_PATH = os.getenv("PCB_CONFIG", "configs/train_config.yaml")
MODEL_PATH = os.getenv("PCB_MODEL", "yolov8n.pt")
LOAD_MODEL = os.getenv("PCB_LOAD_MODEL", "1") == "1"

setup_logging("logs")
try:
    detector = PCBDefectDetector(model_path=MODEL_PATH, load_model=LOAD_MODEL)
    CLASS_NAMES = load_class_names(CONFIG_PATH)
except Exception as exc:
    logger.error(f"模型初始化失败: {exc}")
    detector = PCBDefectDetector(model_path=MODEL_PATH, load_model=False)
    CLASS_NAMES = load_class_names(CONFIG_PATH)


@app.get("/health")
def health() -> dict:
    """
    健康检查端点。
    """
    return {"status": "ok"}


@app.post("/infer/image", response_model=InferenceResponse)
async def infer_image(file: UploadFile = File(...), return_image: bool = False) -> InferenceResponse:
    """
    对上传的单张图像进行检测，可选择返回标注后的图像base64。
    """
    if detector.model is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    try:
        preds_raw = detector.predict(tmp_path)
        detections: List[Detection] = []
        for det in preds_raw:
            cls_id = det["class"]
            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
            detections.append(
                Detection(bbox=det["bbox"], score=det["score"], cls=cls_id, label=label)
            )
        image_base64 = None
        if return_image:
            vis_img = draw_detections(tmp_path, [d.dict() for d in detections], CLASS_NAMES)
            image_base64 = encode_image_to_base64(vis_img)
        return InferenceResponse(detections=detections, image_base64=image_base64)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


if __name__ == "__main__":
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=False)
