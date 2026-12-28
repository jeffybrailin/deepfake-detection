"""Flask application for image and video deepfake decisions."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from config import MAX_CONTENT_LENGTH, UPLOAD_DIR, ensure_runtime_dirs
from detect import predict_image, predict_video

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("deepfake")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "mp4", "avi", "mov"}
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}

ensure_runtime_dirs()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    from src.model_registry import runtime_status

    status = runtime_status()
    code = 200 if status.get("model_file_present") else 503
    return jsonify(status), code


@app.route("/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "Please select a file"}), 400
    upload = request.files["file"]
    if upload.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(upload.filename):
        return jsonify({"error": "Unsupported file format"}), 400

    extension = upload.filename.rsplit(".", 1)[1].lower()
    stored_name = f"{uuid.uuid4().hex}.{extension}"
    filepath = Path(app.config["UPLOAD_FOLDER"]) / stored_name
    upload.save(filepath)
    explain = request.form.get("explain", "0") == "1"
    try:
        if extension in IMAGE_EXTENSIONS:
            result = predict_image(str(filepath), explain=explain)
        else:
            result = predict_video(str(filepath))
        status = 200
        if result.get("result") == "INVALID_MEDIA":
            status = 200
        return jsonify(result), status
    except FileNotFoundError as error:
        logger.error("Model unavailable: %s", error)
        return jsonify({"error": str(error)}), 503
    except Exception:
        logger.exception("Detection failed")
        return jsonify({"error": "Detection failed. Check the server log."}), 500
    finally:
        if filepath.exists():
            filepath.unlink()


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "File is too large. Maximum size is 100 MB."}), 413


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug)
