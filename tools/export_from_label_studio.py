import argparse
from pathlib import Path

from src.active_learning.labelstudio_client import create_client, export_labeled
from src.utils.logging_utils import logger, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从Label Studio导出标注任务")
    parser.add_argument("--url", type=str, required=True, help="Label Studio服务器URL")
    parser.add_argument("--token", type=str, required=True, help="Label Studio API Token")
    parser.add_argument("--project", type=int, required=True, help="项目ID")
    parser.add_argument("--out", type=str, default="data/raw/labelstudio_exports", help="导出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging("logs")
    client = create_client(args.url, args.token)
    export_dir = Path(args.out)
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_labeled(client, args.project, str(export_dir))
    logger.info(f"标注导出完成: {export_path}")


if __name__ == "__main__":
    main()
