from pathlib import Path
import subprocess

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "model_trainer" / "best.pt"


class TrainPipeline:
    """Safe wrapper around Ultralytics YOLO segmentation training."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)

    def build_command(self, data_yaml: str | Path, epochs: int = 50, imgsz: int = 640) -> list[str]:
        yaml_path = Path(data_yaml)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Base model weights not found: {self.model_path}")
        if not yaml_path.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
        if epochs < 1 or imgsz < 32:
            raise ValueError("epochs must be >= 1 and imgsz must be >= 32")
        return [
            "yolo",
            "task=segment",
            "mode=train",
            f"model={self.model_path}",
            f"data={yaml_path}",
            f"epochs={int(epochs)}",
            f"imgsz={int(imgsz)}",
        ]

    def run_pipeline(self, data_yaml: str | Path, epochs: int = 50, imgsz: int = 640) -> None:
        cmd = self.build_command(data_yaml=data_yaml, epochs=epochs, imgsz=imgsz)
        subprocess.run(cmd, check=True)
