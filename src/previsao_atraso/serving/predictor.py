"""Model predictor for Previsão Atraso - loads from MLflow, caches, enriches features."""
import mlflow
import mlflow.lightgbm
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import logging
import threading
import time
from functools import lru_cache

from previsao_atraso.config import settings
from previsao_atraso.features.store import FeatureStore
from previsao_atraso.serving.schemas import PredictRequest, map_confidence

logger = logging.getLogger(__name__)

MODEL_URI = f"models:/{settings.mlflow_model_name}/Production"


class ModelPredictor:
    """Loads model from MLflow Production stage, caches in memory, enriches features."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton pattern for model caching."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.model = None
        self.model_version = None
        self.feature_columns = None
        self.categorical_features = None
        self.best_iteration = None
        self.calibrator = None  # Platt/isotonic calibrator
        self.feature_store = None
        self._load_model()
        self._init_feature_store()
        self._fit_calibration()

    def _load_model(self):
        """Load model from MLflow Model Registry Production stage."""
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        logger.info(f"Loading model from {MODEL_URI}")
        start = time.time()

        try:
            self.model = mlflow.lightgbm.load_model(MODEL_URI)
            # Get model metadata
            client = mlflow.tracking.MlflowClient()
            model_version = client.get_model_version_by_alias(settings.mlflow_model_name, "Production")
            self.model_version = f"v{model_version.version}"

            # Get feature info from run
            run = client.get_run(model_version.run_id)
            if "feature_info" in run.data.tags:
                import json
                feature_info = json.loads(run.data.tags["feature_info"])
                self.feature_columns = feature_info.get("feature_columns", [])
                self.categorical_features = feature_info.get("categorical_features", [])

            self.best_iteration = getattr(self.model, "best_iteration", None)
            logger.info(f"Model loaded in {time.time() - start:.2f}s: {self.model_version}")

        except Exception as e:
            logger.error(f"Failed to load model from MLflow: {e}")
            # Fallback: try loading from local MLflow if file-based
            self._load_fallback_model()

    def _load_fallback_model(self):
        """Fallback model loading for local development."""
        # This would be used when MLflow server isn't running
        logger.warning("Using fallback - model not loaded from MLflow")
        self.model = None
        self.model_version = "v0-fallback"

    def _init_feature_store(self):
        """Initialize feature store connection."""
        try:
            self.feature_store = FeatureStore()
            logger.info("Feature store connected")
        except Exception as e:
            logger.warning(f"Feature store not available: {e}")
            self.feature_store = None

    def _fit_calibration(self):
        """Fit Platt scaling or isotonic regression on validation data.

        In production, this would be fitted on a held-out validation set
        during training and saved as part of the model artifact.
        For now, we use a simple heuristic mapping.
        """
        # Placeholder: In production, load calibrator from MLflow artifacts
        # For now, use simple threshold-based confidence mapping
        self.calibrator = None
        logger.info("Using simple threshold-based confidence mapping (no calibrator fitted)")

    def _prepare_features(self, request: PredictRequest) -> pd.DataFrame:
        """Convert request to model-ready feature DataFrame."""
        # Start with request features
        features = {}

        # Customer features
        features["customer_state"] = request.customer_state
        features["customer_city"] = request.customer_city.lower()

        # Product features
        features["product_category"] = request.product_category

        # Order features
        features["total_price"] = request.price
        features["total_freight"] = request.freight_value
        features["item_count"] = 1  # Single item per request
        features["payment_type"] = request.payment_type
        features["payment_installments"] = request.payment_installments

        # Seller features - lookup from feature store
        seller_metrics = self._get_seller_metrics(request.seller_id)
        features.update(seller_metrics)

        # Customer features - lookup from feature store
        customer_metrics = self._get_customer_metrics(
            request.customer_state, request.customer_city
        )
        features.update(customer_metrics)

        # Product features - static (would be looked up by product_id in real scenario)
        # For now, use defaults based on category
        product_metrics = self._get_product_metrics(request.product_category)
        features.update(product_metrics)

        # Create DataFrame with correct column order
        df = pd.DataFrame([features])

        # Ensure all expected columns exist
        if self.feature_columns:
            for col in self.feature_columns:
                if col not in df.columns:
                    df[col] = 0

            # Reorder columns to match training
            df = df[self.feature_columns]

        # Encode categorical features
        if self.categorical_features:
            for col in self.categorical_features:
                if col in df.columns:
                    df[col] = df[col].astype("category").cat.codes

        # Fill NaN
        df = df.fillna(0)

        return df

    def _get_seller_metrics(self, seller_id: str) -> Dict[str, float]:
        """Get seller historical metrics from feature store."""
        defaults = {
            "seller_total_orders": 0,
            "seller_avg_delivery_days": 0.0,
            "seller_delay_rate": 0.0,
            "seller_cancellation_rate": 0.0,
        }

        if not self.feature_store:
            return defaults

        try:
            df = self.feature_store.get_seller_metrics([seller_id])
            if df.empty:
                return defaults

            row = df.iloc[0]
            return {
                "seller_total_orders": int(row.get("total_orders", 0)),
                "seller_avg_delivery_days": float(row.get("avg_delivery_days", 0.0)),
                "seller_delay_rate": float(row.get("delay_rate", 0.0)),
                "seller_cancellation_rate": float(row.get("cancellation_rate", 0.0)),
            }
        except Exception as e:
            logger.warning(f"Failed to get seller metrics for {seller_id}: {e}")
            return defaults

    def _get_customer_metrics(self, state: str, city: str) -> Dict[str, float]:
        """Get customer historical metrics (aggregated by state/city)."""
        # In production, this would be looked up by customer_id
        # For now, return defaults with state/city info
        return {
            "customer_state": state,
            "customer_city": city.lower(),
            "customer_order_count": 0,
            "customer_avg_ticket": 0.0,
        }

    def _get_product_metrics(self, category: str) -> Dict[str, float]:
        """Get product features by category."""
        # Default metrics by category (would be looked up by product_id)
        category_defaults = {
            "bed_bath_table": {"weight_g": 1000, "length_cm": 30, "height_cm": 20, "width_cm": 15, "price_percentile": 0.5},
            "health_beauty": {"weight_g": 200, "length_cm": 10, "height_cm": 5, "width_cm": 5, "price_percentile": 0.3},
            "sports_leisure": {"weight_g": 500, "length_cm": 25, "height_cm": 15, "width_cm": 10, "price_percentile": 0.6},
            "furniture_decor": {"weight_g": 5000, "length_cm": 80, "height_cm": 50, "width_cm": 40, "price_percentile": 0.8},
        }

        defaults = category_defaults.get(category, {
            "weight_g": 1000, "length_cm": 30, "height_cm": 20, "width_cm": 15, "price_percentile": 0.5
        })

        return {
            "product_category": category,
            "product_weight_g": defaults["weight_g"],
            "product_length_cm": defaults["length_cm"],
            "product_height_cm": defaults["height_cm"],
            "product_width_cm": defaults["width_cm"],
            "product_price_percentile": defaults["price_percentile"],
        }

    def predict(self, request: PredictRequest) -> Dict[str, Any]:
        """Make prediction for a single order.

        Args:
            request: Prediction request with purchase-time features

        Returns:
            Dictionary with risk_score, predicted_delay_days, confidence, model_version
        """
        start = time.time()

        # Prepare features
        X = self._prepare_features(request)

        # Predict
        if self.model is not None:
            # Get probability of delay
            risk_score = float(self.model.predict(X, num_iteration=self.best_iteration)[0])
        else:
            # Fallback: heuristic based on seller delay rate
            seller_delay = X.get("seller_delay_rate", 0).values[0] if hasattr(X.get("seller_delay_rate", 0), 'values') else X.get("seller_delay_rate", 0)
            risk_score = float(np.clip(seller_delay * 1.5, 0, 1))

        # Predicted delay days (regression approximation)
        # Using risk_score * expected max delay
        predicted_delay_days = float(risk_score * 10)  # Rough approximation

        # Confidence mapping
        confidence = map_confidence(risk_score)

        # Ensure deterministic: same input -> same output
        # (model prediction is deterministic, no randomness)

        latency_ms = (time.time() - start) * 1000
        logger.debug(f"Prediction latency: {latency_ms:.1f}ms")

        return {
            "risk_score": risk_score,
            "predicted_delay_days": predicted_delay_days,
            "confidence": confidence,
            "model_version": self.model_version,
        }

    def predict_batch(self, requests: List[PredictRequest]) -> List[Dict[str, Any]]:
        """Make predictions for multiple orders."""
        return [self.predict(req) for req in requests]

    def reload_model(self):
        """Reload model from MLflow (for model updates)."""
        logger.info("Reloading model from MLflow...")
        self.model = None
        self._load_model()
        self._fit_calibration()

    @property
    def is_ready(self) -> bool:
        """Check if model is loaded and ready."""
        return self.model is not None


# Global predictor instance
_predictor = None


def get_predictor() -> ModelPredictor:
    """Get singleton predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = ModelPredictor()
    return _predictor


def predict_single(request: PredictRequest) -> Dict[str, Any]:
    """Convenience function for single prediction."""
    return get_predictor().predict(request)


def predict_batch(requests: List[PredictRequest]) -> List[Dict[str, Any]]:
    """Convenience function for batch prediction."""
    return get_predictor().predict_batch(requests)


if __name__ == "__main__":
    # Quick test
    from previsao_atraso.serving.schemas import PredictRequest

    request = PredictRequest(
        customer_state="SP",
        customer_city="sao paulo",
        product_category="bed_bath_table",
        price=150.0,
        freight_value=25.0,
        payment_type="credit_card",
        payment_installments=1,
        seller_id="seller_123",
    )

    predictor = get_predictor()
    result = predictor.predict(request)
    print(f"Prediction: {result}")