import argparse

from src.models.pcb_detector import PCBDefectDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练PCB缺陷检测模型")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="配置文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = PCBDefectDetector()
    detector.train(args.config)


if __name__ == "__main__":
    main()
