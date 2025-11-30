from pathlib import Path
from loguru import logger


def setup_logging(save_dir: str) -> None:
    """
    配置日志输出到文件和控制台，确保训练与推理可追溯。
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), colorize=True)
    logger.add(Path(save_dir) / "runtime.log", rotation="1 week", enqueue=True)


__all__ = ["logger", "setup_logging"]
