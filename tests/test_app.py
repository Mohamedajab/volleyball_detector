from fastapi.testclient import TestClient
from app import app


def test_app_renders_upload_without_import_errors():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="video-file"' in response.text
    assert "Streamlit" not in response.text
