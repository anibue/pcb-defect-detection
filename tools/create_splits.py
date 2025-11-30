import argparse
import random
from pathlib import Path
from typing import List

from src.utils.logging_utils import logger, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="创建YOLO训练/验证/测试划分")
    parser.add_argument("--images-dir", type=str, default="data/processed/images", help="输入图像目录")
    parser.add_argument("--out-dir", type=str, default="data/splits", help="输出划分目录")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def write_split(file_paths: List[Path], out_path: Path) -> None:
    """
    写入split文件列表。
    """
    with out_path.open("w", encoding="utf-8") as f:
        for p in file_paths:
            f.write(str(p.resolve()) + "\n")


def main() -> None:
    args = parse_args()
    setup_logging("logs")
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        [p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    )
    random.seed(args.seed)
    random.shuffle(images)
    n = len(images)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    train_files = images[:n_train]
    val_files = images[n_train : n_train + n_val]
    test_files = images[n_train + n_val :]
    write_split(train_files, out_dir / "train.txt")
    write_split(val_files, out_dir / "val.txt")
    write_split(test_files, out_dir / "test.txt")
    logger.info(f"数据划分完成: train {len(train_files)}, val {len(val_files)}, test {len(test_files)}")


if __name__ == "__main__":
    main()
