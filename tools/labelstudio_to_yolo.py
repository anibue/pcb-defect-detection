import argparse
import json
import shutil
from pathlib import Path
from typing import List, Dict, Any

from src.utils.logging_utils import logger, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将Label Studio导出转换为YOLO标签")
    parser.add_argument("--export", type=str, required=True, help="Label Studio导出的JSON路径")
    parser.add_argument("--images-root", type=str, default="data/raw/images", help="原始图像根目录")
    parser.add_argument("--out-images", type=str, default="data/processed/images", help="输出图像目录")
    parser.add_argument("--out-labels", type=str, default="data/processed/labels_yolo", help="输出标签目录")
    parser.add_argument(
        "--class-names",
        type=str,
        default="missing_component,solder_bridge,misalignment,tombstoning,polarity_error,cold_solder",
        help="逗号分隔的类别名称列表",
    )
    return parser.parse_args()


def convert_annotation(
    result: Dict[str, Any], class_to_id: Dict[str, int], img_width: float, img_height: float
) -> str:
    """
    将单个标注结果转换为YOLO格式字符串。
    """
    label = result["value"]["rectanglelabels"][0]
    if label not in class_to_id:
        return ""
    x = result["value"]["x"]
    y = result["value"]["y"]
    w = result["value"]["width"]
    h = result["value"]["height"]
    x_center = (x + w / 2) / 100.0
    y_center = (y + h / 2) / 100.0
    w_norm = w / 100.0
    h_norm = h / 100.0
    cls_id = class_to_id[label]
    return f"{cls_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"


def main() -> None:
    args = parse_args()
    setup_logging("logs")
    class_names = args.class_names.split(",")
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    export_path = Path(args.export)
    images_root = Path(args.images_root)
    out_images = Path(args.out_images)
    out_labels = Path(args.out_labels)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    with open(export_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    for task in tasks:
        if "annotations" not in task or not task["annotations"]:
            continue
        ann = task["annotations"][0]
        result_items = [r for r in ann.get("result", []) if r.get("type") == "rectanglelabels"]
        if not result_items:
            continue
        img_rel = Path(task["data"]["image"].replace("file://", "")).name
        src_img_path = images_root / img_rel
        dst_img_path = out_images / img_rel
        if src_img_path.exists():
            shutil.copy(src_img_path, dst_img_path)
        img_w = result_items[0].get("original_width", task.get("width", 1))
        img_h = result_items[0].get("original_height", task.get("height", 1))
        label_lines = []
        for res in result_items:
            yolo_line = convert_annotation(res, class_to_id, img_w, img_h)
            if yolo_line:
                label_lines.append(yolo_line)
        label_path = out_labels / f"{dst_img_path.stem}.txt"
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines))
    logger.info(f"转换完成，图像输出至 {out_images}，标签输出至 {out_labels}")


if __name__ == "__main__":
    main()
