import argparse
from collections import defaultdict
from pathlib import Path
from typing import List

import yaml

from src.models.pcb_detector import PCBDefectDetector
from src.utils.visualization import draw_detections


def load_class_names(config_path: str) -> List[str]:
    """
    从配置文件读取类别名称。
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("data", {}).get(
        "names",
        ["missing_component", "solder_bridge", "misalignment", "tombstoning", "polarity_error", "cold_solder"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCB缺陷检测推理")
    parser.add_argument("--source", type=str, required=True, help="图像/文件夹/视频路径")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="配置文件路径")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="模型权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--save-dir", type=str, default="runs/infer", help="可选，保存可视化结果目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.config)
    detector = PCBDefectDetector(model_path=args.weights)
    preds = detector.predict(args.source, conf=args.conf, save_dir=args.save_dir)
    grouped = defaultdict(list)
    for det in preds:
        grouped[det["path"]].append(det)
    if args.save_dir:
        save_root = Path(args.save_dir)
        for img_path, dets in grouped.items():
            out_path = save_root / Path(img_path).name
            draw_detections(img_path, dets, class_names, save_path=str(out_path))
    for img_path, dets in grouped.items():
        print(f"{img_path}: {len(dets)} detections")


if __name__ == "__main__":
    main()
