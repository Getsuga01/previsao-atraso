"""LightGBM trainer for Previsão Atraso with MLflow tracking."""
import mlflow
import mlflow.lightgbm
import lightgbm as lgb
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import logging
import json

from previsao_atraso.config import settings
from previsao_atraso.training.baseline import BaselineTrainer

logger = logging.getLogger(__name__)


class LightGBMTrainer:
    """LightGBM trainer with early stopping, categorical features, and MLflow tracking."""

    def __init__(
        self,
        num_leaves: int = 63,
        max_depth: int = -1,
        learning_rate: float = 0.05,
        n_estimators: int = 1000,
        early_stopping_rounds: int = 50,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 0.1,
        random_state: int = 42,
        class_weight: str = "balanced",
        verbose: int = -1,
    ):
        """Initialize LightGBM trainer.

        Args:
            num_leaves: Number of leaves in tree
            max_depth: Max tree depth (-1 for no limit)
            learning_rate: Learning rate
            n_estimators: Max number of boosting rounds
            early_stopping_rounds: Early stopping rounds
            min_child_samples: Minimum samples per leaf
            subsample: Row subsample ratio
            colsample_bytree: Column subsample ratio
            reg_alpha: L1 regularization
            reg_lambda: L2 regularization
            random_state: Random seed
            class_weight: Class weighting
            verbose: Verbosity level
        """
        self.params = {
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "class_weight": class_weight,
            "verbose": verbose,
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_jobs": -1,
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None
        self.feature_columns = None
        self.categorical_features = None
        self.best_iteration = None

    def _prepare_features(
        self,
        df: pd.DataFrame,
        target_col: str = "delayed",
        is_train: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare features and target from DataFrame.

        Args:
            df: Input DataFrame
            target_col: Target column name
            is_train: Whether this is training data

        Returns:
            Tuple of (X, y, feature_names)
        """
        # Exclude non-feature columns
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

        # Identify categorical features
        categorical_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        # For LightGBM, we need to encode categorical features as integers
        X_df = df[feature_cols].copy()

        # Encode categorical features
        for col in categorical_cols:
            X_df[col] = X_df[col].astype("category").cat.codes

        # Fill NaN
        X_df = X_df.fillna(0)

        if is_train:
            self.feature_columns = feature_cols
            self.categorical_features = categorical_cols

        X = X_df.values
        y = df[target_col].values

        return X, y, feature_cols

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        target_col: str = "delayed",
        mlflow_run_name: str = "lightgbm-delay-prediction",
        baseline_metrics: Dict[str, float] = None,
    ) -> Dict[str, float]:
        """Train LightGBM model with early stopping and log to MLflow.

        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame (required for early stopping)
            target_col: Target column ('delayed' or 'delay_days')
            mlflow_run_name: Name for MLflow run
            baseline_metrics: Baseline metrics to compare against

        Returns:
            Dictionary of metrics
        """
        if val_df is None:
            raise ValueError("Validation DataFrame is required for early stopping")

        # Prepare data
        X_train, y_train, feature_names = self._prepare_features(train_df, target_col, is_train=True)
        X_val, y_val, _ = self._prepare_features(val_df, target_col, is_train=False)

        logger.info(f"Training LightGBM on {len(X_train)} samples, {X_train.shape[1]} features")
        logger.info(f"Validation set: {len(X_val)} samples")
        logger.info(f"Categorical features: {self.categorical_features}")

        # Create LightGBM datasets
        lgb_train = lgb.Dataset(
            X_train, label=y_train,
            feature_name=feature_names,
            categorical_feature=self.categorical_features,
            free_raw_data=False,
        )
        lgb_val = lgb.Dataset(
            X_val, label=y_val,
            feature_name=feature_names,
            categorical_feature=self.categorical_features,
            reference=lgb_train,
            free_raw_data=False,
        )

        # Train with early stopping
        self.model = lgb.train(
            self.params,
            lgb_train,
            num_boost_round=self.params["n_estimators"],
            valid_sets=[lgb_train, lgb_val],
            valid_names=["train", "valid"],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds),
                lgb.log_evaluation(period=100),
            ],
        )

        self.best_iteration = self.model.best_iteration
        logger.info(f"Best iteration: {self.best_iteration}")

        # Evaluate
        train_metrics = self._evaluate(train_df, target_col, prefix="train")
        val_metrics = self._evaluate(val_df, target_col, prefix="val")

        metrics = {**train_metrics, **val_metrics}

        # Compare with baseline
        if baseline_metrics and "val_auc" in baseline_metrics:
            auc_improvement = val_metrics.get("val_auc", 0) - baseline_metrics["val_auc"]
            metrics["auc_improvement_over_baseline"] = auc_improvement
            logger.info(f"AUC improvement over baseline: {auc_improvement:.4f}")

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
        X, y, _ = self._prepare_features(df, target_col, is_train=False)

        y_pred_proba = self.model.predict(X, num_iteration=self.best_iteration)
        y_pred = (y_pred_proba > 0.5).astype(int)

        metrics = {}

        from sklearn.metrics import (
            roc_auc_score,
            average_precision_score,
            mean_squared_error,
            log_loss,
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
        )

        if target_col == "delayed":
            # Classification metrics
            metrics[f"{prefix}_auc"] = roc_auc_score(y, y_pred_proba)
            metrics[f"{prefix}_pr_auc"] = average_precision_score(y, y_pred_proba)
            metrics[f"{prefix}_log_loss"] = log_loss(y, y_pred_proba)
            metrics[f"{prefix}_accuracy"] = accuracy_score(y, y_pred)
            metrics[f"{prefix}_precision"] = precision_score(y, y_pred, zero_division=0)
            metrics[f"{prefix}_recall"] = recall_score(y, y_pred, zero_division=0)
            metrics[f"{prefix}_f1"] = f1_score(y, y_pred, zero_division=0)
        else:
            # Regression metrics
            metrics[f"{prefix}_rmse"] = np.sqrt(mean_squared_error(y, y_pred_proba))
            metrics[f"{prefix}_mae"] = np.mean(np.abs(y - y_pred_proba))

        logger.info(f"{prefix.capitalize()} metrics: {metrics}")
        return metrics

    def _log_to_mlflow(
        self,
        metrics: Dict[str, float],
        run_name: str,
        target_col: str,
    ) -> None:
        """Log parameters, metrics, feature importance, and model to MLflow."""
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("previsao-atraso-training")

        with mlflow.start_run(run_name=run_name) as run:
            # Log parameters
            mlflow.log_params({
                **self.params,
                "early_stopping_rounds": self.early_stopping_rounds,
                "target": target_col,
                "n_features": len(self.feature_columns) if self.feature_columns else 0,
                "best_iteration": self.best_iteration,
                "categorical_features": json.dumps(self.categorical_features) if self.categorical_features else "[]",
            })

            # Log metrics
            for key, value in metrics.items():
                mlflow.log_metric(key, value)

            # Log feature importance
            if self.model is not None:
                importance_df = pd.DataFrame({
                    "feature": self.feature_columns,
                    "importance_split": self.model.feature_importance(importance_type="split"),
                    "importance_gain": self.model.feature_importance(importance_type="gain"),
                }).sort_values("importance_gain", ascending=False)

                # Log as artifact
                mlflow.log_dict(
                    importance_df.to_dict(orient="records"),
                    "feature_importance.json"
                )

                # Log top features as metrics
                for i, row in importance_df.head(20).iterrows():
                    mlflow.log_metric(f"feature_importance_gain_{row['feature']}", row["importance_gain"])
                    mlflow.log_metric(f"feature_importance_split_{row['feature']}", row["importance_split"])

            # Log feature info
            if self.feature_columns:
                feature_info = {
                    "feature_columns": self.feature_columns,
                    "n_features": len(self.feature_columns),
                    "categorical_features": self.categorical_features,
                }
                mlflow.log_dict(feature_info, "feature_info.json")

            # Log model
            mlflow.lightgbm.log_model(
                self.model,
                artifact_path="model",
                registered_model_name=None,  # Registry handles registration
            )

            logger.info(f"Logged LightGBM to MLflow run: {run.info.run_id}")

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict probabilities."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        X, _, _ = self._prepare_features(df, is_train=False)
        return self.model.predict(X, num_iteration=self.best_iteration)

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(df)
        return (proba > threshold).astype(int)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance DataFrame."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        return pd.DataFrame({
            "feature": self.feature_columns,
            "importance_split": self.model.feature_importance(importance_type="split"),
            "importance_gain": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance_gain", ascending=False)


def train_lightgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "delayed",
    baseline_metrics: Dict[str, float] = None,
) -> Tuple[LightGBMTrainer, Dict[str, float]]:
    """Convenience function to train LightGBM.

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        target_col: Target column
        baseline_metrics: Baseline metrics for comparison

    Returns:
        Tuple of (trainer, metrics)
    """
    trainer = LightGBMTrainer()
    metrics = trainer.train(train_df, val_df, target_col, baseline_metrics=baseline_metrics)
    return trainer, metrics


if __name__ == "__main__":
    # Quick test with synthetic data
    from previsao_atraso.features.engineering import run_feature_engineering

    train_df, test_df = run_feature_engineering()

    # Train baseline first
    baseline_trainer, baseline_metrics = BaselineTrainer().train(train_df, test_df, target_col="delayed")
    print(f"Baseline metrics: {baseline_metrics}")

    # Train LightGBM
    trainer, metrics = train_lightgbm(train_df, test_df, target_col="delayed", baseline_metrics=baseline_metrics)
    print(f"LightGBM metrics: {metrics}")

    # Print feature importance
    print("\nTop 20 features by gain:")
    print(trainer.get_feature_importance().head(20))