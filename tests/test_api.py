import io

import pytest

import app as app_module


@pytest.fixture()
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_health_reports_the_baseline_file(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["model_file_present"] is True
    assert payload["model_is_lfs_pointer"] is False
    assert payload["class_mapping"]["FAKE"] == 1
    assert payload["input_mode"] == "full_image"


def test_missing_upload_is_a_client_error(client):
    response = client.post("/detect")
    assert response.status_code == 400


def test_unsupported_extension_is_rejected(client):
    response = client.post(
        "/detect",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_detect_returns_the_predictor_payload(client, monkeypatch):
    monkeypatch.setattr(
        app_module,
        "predict_image",
        lambda path, explain=False: {
            "result": "NO_FACE",
            "score_type": None,
            "model_score": None,
            "media_type": "Image",
            "message": "No face was detected. The file was not classified as real.",
        },
    )
    response = client.post(
        "/detect",
        data={"file": (io.BytesIO(b"not-a-real-jpeg"), "photo.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.get_json()["result"] == "NO_FACE"


def test_missing_model_is_a_service_error(client, monkeypatch):
    def explode(path, explain=False):
        raise FileNotFoundError("AI model not found at model/deepfake_model.keras.")

    monkeypatch.setattr(app_module, "predict_image", explode)
    response = client.post(
        "/detect",
        data={"file": (io.BytesIO(b"jpeg"), "photo.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert "model" in response.get_json()["error"].lower()
