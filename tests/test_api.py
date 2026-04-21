"""
Tests for vLLM serving API.
"""

import pytest
from fastapi.testclient import TestClient

from src.serving.vllm_server import app, model_manager


client = TestClient(app)


class TestHealthEndpoints:
    def test_health(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
    
    def test_ready(self):
        response = client.get("/ready")
        # May be 503 if model not loaded
        assert response.status_code in [200, 503]
    
    def test_metrics(self):
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "vlm_requests_total" in response.text


class TestModelEndpoints:
    def test_model_info(self):
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data


class TestInference:
    def test_predict_no_image(self):
        """Test predict endpoint without image returns 422."""
        response = client.post("/predict", data={"prompt": "test"})
        assert response.status_code == 422
