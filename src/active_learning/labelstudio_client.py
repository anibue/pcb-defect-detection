from pathlib import Path
from typing import List, Dict, Any

from label_studio_sdk import Client


def create_client(api_url: str, api_token: str) -> Client:
    """
    创建Label Studio客户端。
    """
    client = Client(url=api_url, api_key=api_token)
    return client


def push_tasks(client: Client, project_id: int, image_paths: List[str], meta: Dict[str, Any]) -> None:
    """
    将未标注图像作为任务推送到Label Studio。
    """
    project = client.get_project(project_id)
    tasks = []
    for img_path in image_paths:
        tasks.append(
            {
                "data": {"image": Path(img_path).as_uri()},
                "meta": meta,
            }
        )
    project.import_tasks(tasks)


def export_labeled(client: Client, project_id: int, export_dir: str) -> str:
    """
    从Label Studio导出标注结果到本地JSON文件，返回路径。
    """
    project = client.get_project(project_id)
    Path(export_dir).mkdir(parents=True, exist_ok=True)
    export_path = Path(export_dir) / "labelstudio_export.json"
    export = project.export_tasks(export_type="JSON")
    with open(export_path, "w", encoding="utf-8") as f:
        f.write(export)
    return str(export_path)


__all__ = ["create_client", "push_tasks", "export_labeled"]
