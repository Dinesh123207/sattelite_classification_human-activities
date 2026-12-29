import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as sat_app  # noqa: E402
from changeSegmentation.pipeline.training_pipeline import TrainPipeline  # noqa: E402
from changeSegmentation.utils.main_utils import decodeImage, encodeImageIntoBase64  # noqa: E402


def _make_png_bytes(width: int = 32, height: int = 24, color: tuple[int, int, int] = (20, 120, 200)) -> bytes:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def client():
    sat_app.app.config["TESTING"] = True
    with sat_app.app.test_client() as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["modelPath"] == "best.pt"
    assert data["modelAvailable"] is True


def test_home_serves_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Satellite Classification" in resp.data


def test_predict_missing_input_returns_400(client):
    resp = client.post("/predict", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_resize_image_clamps_minimum():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    out = sat_app.resize_image(img, (1, 0))
    assert out.shape[0] == 3 and out.shape[1] == 3


def test_heatmap_missing_or_corrupt_returns_400(client):
    resp = client.post("/generate_heatmap", data={})
    assert resp.status_code == 400

    bad = (io.BytesIO(b"not-an-image"), "bad.png")
    resp2 = client.post(
        "/generate_heatmap",
        data={"image1": bad, "image2": (io.BytesIO(_make_png_bytes()), "ok.png")},
        content_type="multipart/form-data",
    )
    assert resp2.status_code == 400


def test_heatmap_color_and_gray_modes(client):
    b1 = _make_png_bytes(40, 30, (0, 0, 0))
    b2 = _make_png_bytes(48, 36, (255, 255, 255))

    resp_color = client.post(
        "/generate_heatmap",
        data={"image1": (io.BytesIO(b1), "a.png"), "image2": (io.BytesIO(b2), "b.png")},
        content_type="multipart/form-data",
    )
    assert resp_color.status_code == 200
    dc = resp_color.get_json()
    assert dc["mode"] == "color"
    assert dc["width"] == 40 and dc["height"] == 30
    raw = base64.b64decode(dc["heatmap"])
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded.ndim == 3

    resp_gray = client.post(
        "/generate_heatmap?mode=gray",
        data={"image1": (io.BytesIO(b1), "a.png"), "image2": (io.BytesIO(b2), "b.png")},
        content_type="multipart/form-data",
    )
    assert resp_gray.status_code == 200
    dg = resp_gray.get_json()
    assert dg["mode"] == "gray"
    raw_g = base64.b64decode(dg["heatmap"])
    decoded_g = cv2.imdecode(np.frombuffer(raw_g, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded_g.ndim == 2


def test_decode_and_encode_roundtrip_with_data_uri(tmp_path):
    raw = _make_png_bytes(12, 12)
    b64 = base64.b64encode(raw).decode("utf-8")
    out_file = tmp_path / "nested" / "img.png"
    decodeImage(f"data:image/png;base64,{b64}", str(out_file))
    assert out_file.exists()
    assert encodeImageIntoBase64(str(out_file)).decode("utf-8") == b64


def test_train_pipeline_validation_and_command(tmp_path):
    yaml_file = tmp_path / "data.yaml"
    yaml_file.write_text("train: .\nval: .\n", encoding="utf-8")
    pipe = TrainPipeline()
    cmd = pipe.build_command(data_yaml=yaml_file, epochs=10, imgsz=320)
    assert cmd[0] == "yolo"
    assert any("best.pt" in part for part in cmd)
    with pytest.raises(FileNotFoundError):
        pipe.build_command(data_yaml=tmp_path / "missing.yaml")
    with pytest.raises(ValueError):
        pipe.build_command(data_yaml=yaml_file, epochs=0)
