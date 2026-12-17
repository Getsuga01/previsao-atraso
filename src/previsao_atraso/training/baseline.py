"""Baseline LogisticRegression trainer for Previsão Atraso."""
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    mean_squared_error,
    log_loss,
)
from typing import Dict, Any, Tuple, Optional
import logging

from previsao_atraso.config import settings

logger = logging.getLogger(__name__)


class BaselineTrainer:
    """LogisticRegression baseline with StandardScaler pipeline."""

    def __init__(
        self,
        random_state: int = 42,
        max_iter: int = 1000,
        class_weight: str = "balanced",
    ):
        """Initialize baseline trainer.

        Args:
            random_state: Random seed
            max_iter: Max iterations for solver
            class_weight: Class weighting for imbalance
        """
        self.random_state = random_state
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.pipeline = None
        self.feature_columns = None

    def _prepare_features(
        self,
        df: pd.DataFrame,
        target_col: str = "delayed",
        is_train: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features and target from DataFrame.

        Args:
            df: Input DataFrame
            target_col: Target column name
            is_train: Whether this is training data (to fit scalers)

        Returns:
            Tuple of (X, y)
        """
        # Select numeric features only for baseline
        exclude_cols = {
            "order_id", "customer_id", "seller_id", "product_id",
            "order_purchase_timestamp", "order_approved_at",
            "order_delivered_customer_date", "order_estimated_delivery_date",
            "order_status", "customer_state", "customer_city",
            "product_category", "payment_type",
            "delayed", "delay_days", "delay_days_raw",
            "created_at",
        }

        feature_cols = [c for c in df.columns if c not in exclude_cols]

        # Keep only numeric columns
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        if is_train:
            self.feature_columns = numeric_cols

        X = df[self.feature_columns].fillna(0).values
        y = df[target_col].values

        return X, y

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        target_col: str = "delayed",
        mlflow_run_name: str = "baseline-logistic-regression",
    ) -> Dict[str, float]:
        """Train baseline model and log to MLflow.

        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame (optional)
            target_col: Target column ('delayed' or 'delay_days')
            mlflow_run_name: Name for MLflow run

        Returns:
            Dictionary of metrics
        """
        # Prepare data
        X_train, y_train = self._prepare_features(train_df, target_col, is_train=True)

        # Create pipeline
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                random_state=self.random_state,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                solver="lbfgs",
                n_jobs=-1,
            )),
        ])

        # Train
        logger.info(f"Training baseline on {len(X_train)} samples, {X_train.shape[1]} features")
        self.pipeline.fit(X_train, y_train)

        # Evaluate on training set
        train_metrics = self._evaluate(train_df, target_col, prefix="train")

        metrics = {**train_metrics}

        # Evaluate on validation set if provided
        if val_df is not None:
            val_metrics = self._evaluate(val_df, target_col, prefix="val")
            metrics.update(val_metrics)

        # Log to MLflow
        self._log_to_mlflow(metrics, mlflow_run_name, target_col)

        return metrics

    def _evaluate(
        self,
        df: pd.DataFrame,
        target_col: str,
        prefix: str = ""
    ) -> Dict[str, float]:
        """Evaluate model on DataFrame."""
        X, y = self._prepare_features(df, target_col, is_train=False)

        y_pred_proba = self.pipeline.predict_proba(X)[:, 1]
        y_pred = self.pipeline.predict(X)

        metrics = {}

        if target_col == "delayed":
            # Classification metrics
            metrics[f"{prefix}_auc"] = roc_auc_score(y, y_pred_proba)
            metrics[f"{prefix}_pr_auc"] = average_precision_score(y, y_pred_proba)
            metrics[f"{prefix}_log_loss"] = log_loss(y, y_pred_proba)
        else:
            # Regression metrics
            metrics[f"{prefix}_rmse"] = np.sqrt(mean_squared_error(y, y_pred))
            metrics[f"{prefix}_mae"] = np.mean(np.abs(y - y_pred))

        logger.info(f"{prefix.capitalize()} metrics: {metrics}")
        return metrics

    def _log_to_mlflow(
        self,
        metrics: Dict[str, float],
        run_name: str,
        target_col: str,
    ) -> None:
        """Log parameters, metrics, and model to MLflow."""
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("previsao-atraso-baseline")

        with mlflow.start_run(run_name=run_name) as run:
            # Log parameters
            mlflow.log_params({
                "model_type": "LogisticRegression",
                "random_state": self.random_state,
                "max_iter": self.max_iter,
                "class_weight": self.class_weight,
                "target": target_col,
                "n_features": len(self.feature_columns) if self.feature_columns else 0,
            })

            # Log metrics
            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            # Log feature names as artifact
            if self.feature_columns:
                import json
                feature_info = {
                    "feature_columns": self.feature_columns,
                    "n_features": len(self.feature_columns),
                }
                mlflow.log_dict(feature_info, "feature_info.json")

            # Log model
            mlflow.sklearn.log_model(
                self.pipeline,
                artifact_path="model",
                registered_model_name=None,  # Don't register baseline
            )

            logger.info(f"Logged baseline to MLflow run: {run.info.run_id}")

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict probabilities."""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        X, _ = self._prepare_features(df, is_train=False)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        X, _ = self._prepare_features(df, is_train=False)
        return self.pipeline.predict(X)


def train_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame = None,
    target_col: str = "delayed",
) -> Tuple[BaselineTrainer, Dict[str, float]]:
    """Convenience function to train baseline.

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        target_col: Target column

    Returns:
        Tuple of (trainer, metrics)
    """
    trainer = BaselineTrainer()
    metrics = trainer.train(train_df, val_df, target_col)
    return trainer, metrics


if __name__ == "__main__":
    # Quick test with synthetic data
    from previsao_atraso.features.engineering import run_feature_engineering

    train_df, test_df = run_feature_engineering()

    # Use test as validation for quick test
    trainer, metrics = train_baseline(train_df, test_df, target_col="delayed")
    print(f"Baseline metrics: {metrics}")