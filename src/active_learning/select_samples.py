from typing import Dict, List, Tuple


def select_top_k(uncertainty_map: Dict[str, float], k: int) -> List[Tuple[str, float]]:
    """
    根据不确定性分数选择top-k图像。
    """
    sorted_items = sorted(uncertainty_map.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:k]


__all__ = ["select_top_k"]
