import base64
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from changeSegmentation.constant.application import APP_HOST, APP_PORT
from changeSegmentation.utils.main_utils import decodeImage, encodeImageIntoBase64

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(BASE_DIR / "changeSegmentation" / "artifacts" / "model_trainer" / "best.pt"),
    )
)

app = Flask(__name__, static_folder=str(BASE_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload guard
CORS(app)

_model = None


def get_model():
    """Lazily load and cache the YOLO segmentation model once per worker."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model weights not found at {MODEL_PATH}")
        from ultralytics import YOLO

        _model = YOLO(str(MODEL_PATH))
    return _model


def resize_image(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    width = max(int(target_size[0]), 3)
    height = max(int(target_size[1]), 3)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def generate_heatmap(image1: np.ndarray, image2: np.ndarray, grayscale: bool = False) -> np.ndarray:
    if image1 is None or image2 is None:
        raise ValueError("Both input images must be valid decoded images")
    target_size = (min(image1.shape[1], image2.shape[1]), min(image1.shape[0], image2.shape[0]))
    img1 = resize_image(image1, target_size)
    img2 = resize_image(image2, target_size)

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray1, gray2)

    heatmap_color = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    if grayscale:
        return cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2GRAY)
    return heatmap_color


@app.route("/", methods=["GET"])
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "modelPath": str(MODEL_PATH.name),
        "modelAvailable": MODEL_PATH.exists(),
    })


@app.route("/predict", methods=["POST"])
def predict_route():
    start_time = time.time()
    try:
        conf_raw = request.form.get("conf") if request.form else None
        if conf_raw is None and request.is_json:
            conf_raw = (request.get_json(silent=True) or {}).get("conf")
        conf = float(conf_raw) if conf_raw is not None else 0.35
        conf = min(max(conf, 0.05), 0.99)

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "inputImage.jpg"
            if "image" in request.files and request.files["image"].filename:
                request.files["image"].save(str(input_path))
            elif request.is_json:
                body = request.get_json(silent=True) or {}
                image_b64 = body.get("image")
                if not image_b64:
                    return jsonify({"error": "Missing 'image' field in JSON payload"}), 400
                decodeImage(image_b64, str(input_path))
            else:
                return jsonify({"error": "Provide an 'image' file upload or JSON base64 payload"}), 400

            model = get_model()
            results = model.predict(
                source=str(input_path),
                conf=conf,
                save=True,
                project=tmpdir,
                name="pred",
                exist_ok=True,
                verbose=False,
            )

            out_path = Path(tmpdir) / "pred" / input_path.name
            if not out_path.exists():
                candidates = list((Path(tmpdir) / "pred").glob("*"))
                if not candidates:
                    return jsonify({"error": "Inference produced no output image"}), 500
                out_path = candidates[0]

            encoded = encodeImageIntoBase64(str(out_path)).decode("utf-8")
            boxes = results[0].boxes
            classes = boxes.cls.cpu().numpy().tolist() if boxes is not None and boxes.cls is not None else []
            scores = boxes.conf.cpu().numpy().tolist() if boxes is not None and boxes.conf is not None else []

            return jsonify({
                "image": encoded,
                "detections": len(classes),
                "classes": classes,
                "scores": [round(float(s), 4) for s in scores],
                "elapsedSec": round(time.time() - start_time, 3),
            })
    except ValueError as err:
        return jsonify({"error": f"Invalid input: {err}"}), 400
    except FileNotFoundError as err:
        return jsonify({"error": str(err)}), 500
    except Exception as err:
        return jsonify({"error": f"Prediction failed: {err}"}), 500


@app.route("/generate_heatmap", methods=["POST"])
def generate_heatmap_api():
    try:
        if "image1" not in request.files or "image2" not in request.files:
            return jsonify({"error": "Both 'image1' and 'image2' files are required"}), 400

        raw1 = request.files["image1"].read()
        raw2 = request.files["image2"].read()
        image1 = cv2.imdecode(np.frombuffer(raw1, np.uint8), cv2.IMREAD_COLOR)
        image2 = cv2.imdecode(np.frombuffer(raw2, np.uint8), cv2.IMREAD_COLOR)
        if image1 is None or image2 is None:
            return jsonify({"error": "Could not decode one or both uploaded images"}), 400

        grayscale = request.args.get("mode", "color").lower() == "gray"
        heatmap = generate_heatmap(image1, image2, grayscale=grayscale)
        ok, buf = cv2.imencode(".png", heatmap)
        if not ok:
            return jsonify({"error": "Failed to encode heatmap PNG"}), 500

        return jsonify({
            "heatmap": base64.b64encode(buf).decode("utf-8"),
            "mode": "gray" if grayscale else "color",
            "width": int(heatmap.shape[1]),
            "height": int(heatmap.shape[0]),
        })
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        return jsonify({"error": f"Heatmap generation failed: {err}"}), 500


if __name__ == "__main__":
    app.run(host=APP_HOST, port=APP_PORT)
