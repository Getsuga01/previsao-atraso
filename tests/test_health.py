"""Health check tests for the Previsão Atraso API."""
import pytest
from pathlib import Path


class TestHealthEndpoint:
    """Test the health endpoint."""

    def test_health_endpoint_returns_200(self):
        """Test that GET /health returns 200 OK."""
        # This test will fail until the FastAPI app is implemented
        from previsao_atraso.main import app
        from fastapi.testclient import TestClient

        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestDataDownload:
    """Test that Olist dataset is downloaded and present."""

    def test_raw_data_directory_exists(self):
        """Test that data/raw directory exists."""
        raw_dir = Path("data/raw")
        assert raw_dir.exists(), "data/raw directory should exist"

    def test_all_olist_csvs_present(self):
        """Test that all 8 Olist CSV files are present and non-empty."""
        raw_dir = Path("data/raw")
        expected_files = [
            "olist_orders_dataset.csv",
            "olist_order_items_dataset.csv",
            "olist_products_dataset.csv",
            "olist_customers_dataset.csv",
            "olist_sellers_dataset.csv",
            "olist_geolocation_dataset.csv",
            "olist_order_payments_dataset.csv",
            "olist_order_reviews_dataset.csv",
        ]

        for filename in expected_files:
            file_path = raw_dir / filename
            assert file_path.exists(), f"Missing file: {filename}"
            assert file_path.stat().st_size > 0, f"File is empty: {filename}"
