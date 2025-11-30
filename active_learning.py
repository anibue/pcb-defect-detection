import argparse
from pathlib import Path
from typing import Dict

import yaml

from src.active_learning.uncertainty_sampling import compute_image_uncertainty
from src.active_learning.select_samples import select_top_k
from src.active_learning.labelstudio_client import create_client, push_tasks
from src.models.pcb_detector import PCBDefectDetector
from src.utils.logging_utils import setup_logging, logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCB主动学习循环")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="配置文件路径")
    parser.add_argument("--limit", type=int, default=None, help="可选，限制从未标注池抽取的图像数量")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    setup_logging(cfg.get("logging", {}).get("save_dir", "logs"))
    al_cfg = cfg.get("active_learning", {})
    unlabeled_dir = Path(al_cfg.get("unlabeled_dir", "data/unlabeled"))
    selection_count = al_cfg.get("selection_count", 20)
    score_method = al_cfg.get("score_method", "margin")

    detector = PCBDefectDetector(model_path=cfg["model"]["name"])
    image_paths = sorted(
        [p for p in unlabeled_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    )
    if args.limit:
        image_paths = image_paths[: args.limit]
    logger.info(f"发现未标注图像 {len(image_paths)} 张，开始推理并计算不确定性...")

    uncertainty_map: Dict[str, float] = {}
    for img_path in image_paths:
        preds = detector.predict(str(img_path))
        score = compute_image_uncertainty(preds, method=score_method)
        uncertainty_map[str(img_path)] = score
    candidates = select_top_k(uncertainty_map, selection_count)
    logger.info(f"选出最不确定的样本 {len(candidates)} 张，准备推送到Label Studio")

    ls_cfg = al_cfg.get("label_studio", {})
    client = create_client(ls_cfg.get("url"), ls_cfg.get("api_token"))
    push_tasks(
        client,
        project_id=int(ls_cfg.get("project_id", 1)),
        image_paths=[c[0] for c in candidates],
        meta={"round": ls_cfg.get("round", 1)},
    )
    logger.info("任务推送完成，请在Label Studio中完成标注后再执行数据导出与训练。")


if __name__ == "__main__":
    main()
