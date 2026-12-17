"""MLflow Model Registry for Previsão Atraso - Champion/Challenger management."""
import mlflow
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional, Tuple
import logging
import pandas as pd

from previsao_atraso.config import settings

logger = logging.getLogger(__name__)

MODEL_NAME = settings.mlflow_model_name  # "previsao-atraso-champion"
AUC_IMPROVEMENT_THRESHOLD = settings.retrain_auc_improvement_threshold  # 0.01

# MLflow 3.x compatibility
try:
    from mlflow.entities.model_registry import ModelVersionStatus
except ImportError:
    # MLflow 3.x uses string status
    class ModelVersionStatus:
        READY = "READY"
        PENDING_REGISTRATION = "PENDING_REGISTRATION"
        FAILED_REGISTRATION = "FAILED_REGISTRATION"


class ModelRegistry:
    """Manage MLflow Model Registry with champion/challenger pattern."""

    def __init__(self, tracking_uri: str = None):
        """Initialize ModelRegistry.

        Args:
            tracking_uri: MLflow tracking URI. Defaults to settings.mlflow_tracking_uri
        """
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        self._ensure_model_exists()

    def _ensure_model_exists(self):
        """Ensure the registered model exists."""
        try:
            self.client.get_registered_model(MODEL_NAME)
            logger.info(f"Model '{MODEL_NAME}' exists in registry")
        except Exception:
            logger.info(f"Creating registered model '{MODEL_NAME}'")
            self.client.create_registered_model(MODEL_NAME)

    def register_model(
        self,
        run_id: str,
        model_path: str = "model",
        description: str = None,
    ) -> str:
        """Register a model from an MLflow run.

        Args:
            run_id: MLflow run ID
            model_path: Artifact path within the run
            description: Optional description for the model version

        Returns:
            Model version string
        """
        model_uri = f"runs:/{run_id}/{model_path}"

        logger.info(f"Registering model from run {run_id} as '{MODEL_NAME}'")
        mv = self.client.create_model_version(
            name=MODEL_NAME,
            source=model_uri,
            run_id=run_id,
            description=description,
        )

        # Wait for model to be ready
        self._wait_for_model_version(mv.version)

        logger.info(f"Registered model version {mv.version}")
        return mv.version

    def _wait_for_model_version(self, version: str, timeout: int = 60):
        """Wait for model version to be ready."""
        import time
        start = time.time()
        while time.time() - start < timeout:
            mv = self.client.get_model_version(MODEL_NAME, version)
            if mv.status == ModelVersionStatus.READY:
                return
            time.sleep(1)
        raise TimeoutError(f"Model version {version} not ready after {timeout}s")

    def get_model_version(self, version: str) -> Dict[str, Any]:
        """Get model version details."""
        mv = self.client.get_model_version(MODEL_NAME, version)
        return {
            "version": mv.version,
            "stage": mv.current_stage,
            "run_id": mv.run_id,
            "status": mv.status,
            "description": mv.description,
            "creation_timestamp": mv.creation_timestamp,
            "last_updated_timestamp": mv.last_updated_timestamp,
        }

    def get_latest_version(self, stage: str = "Production") -> Optional[str]:
        """Get latest model version in a stage."""
        versions = self.client.get_latest_versions(MODEL_NAME, stages=[stage])
        if versions:
            return versions[0].version
        return None

    def get_champion_version(self) -> Optional[str]:
        """Get current champion (Production) model version."""
        return self.get_latest_version("Production")

    def get_challenger_version(self) -> Optional[str]:
        """Get current challenger (Staging) model version."""
        return self.get_latest_version("Staging")

    def transition_stage(
        self,
        version: str,
        stage: str,
        archive_existing: bool = True,
    ) -> None:
        """Transition model version to a stage.

        Args:
            version: Model version
            stage: Target stage ('Staging', 'Production', 'Archived', 'None')
            archive_existing: Whether to archive existing versions in target stage
        """
        logger.info(f"Transitioning version {version} to {stage}")
        self.client.transition_model_version_stage(
            name=MODEL_NAME,
            version=version,
            stage=stage,
            archive_existing_versions=archive_existing,
        )

    def promote_challenger_to_production(
        self,
        challenger_version: str,
        current_champion_version: str = None,
    ) -> bool:
        """Promote challenger to production, archiving current champion.

        Args:
            challenger_version: Version to promote
            current_champion_version: Current production version (optional, auto-detected)

        Returns:
            True if promotion successful
        """
        if current_champion_version is None:
            current_champion_version = self.get_champion_version()

        # Archive current champion if exists
        if current_champion_version:
            logger.info(f"Archiving current champion v{current_champion_version}")
            self.transition_stage(current_champion_version, "Archived")

        # Promote challenger
        logger.info(f"Promoting challenger v{challenger_version} to Production")
        self.transition_stage(challenger_version, "Production")
        return True

    def demote_to_staging(self, version: str) -> None:
        """Move a version to Staging (for challenger evaluation)."""
        self.transition_stage(version, "Staging")

    def evaluate_challenger(
        self,
        challenger_version: str,
        test_df: pd.DataFrame,
        target_col: str = "delayed",
    ) -> Dict[str, float]:
        """Evaluate a challenger model on test data.

        Args:
            challenger_version: Model version to evaluate
            test_df: Test DataFrame
            target_col: Target column

        Returns:
            Dictionary of metrics
        """
        from previsao_atraso.training.trainer import LightGBMTrainer

        # Load model
        model_uri = f"models:/{MODEL_NAME}/{challenger_version}"
        model = mlflow.lightgbm.load_model(model_uri)

        # Get feature info from run
        mv = self.client.get_model_version(MODEL_NAME, challenger_version)
        run = self.client.get_run(mv.run_id)
        feature_info = run.data.tags.get("feature_info", {})

        # Prepare features (same as trainer)
        trainer = LightGBMTrainer()
        trainer.model = model
        trainer.feature_columns = feature_info.get("feature_columns", [])
        trainer.categorical_features = feature_info.get("categorical_features", [])
        trainer.best_iteration = model.best_iteration

        # Evaluate
        metrics = trainer._evaluate(test_df, target_col, prefix="test")
        return metrics

    def compare_champion_challenger(
        self,
        test_df: pd.DataFrame,
        target_col: str = "delayed",
    ) -> Dict[str, Any]:
        """Compare champion vs challenger on test set.

        Args:
            test_df: Test DataFrame
            target_col: Target column

        Returns:
            Dictionary with comparison results
        """
        champion_version = self.get_champion_version()
        challenger_version = self.get_challenger_version()

        results = {
            "champion_version": champion_version,
            "challenger_version": challenger_version,
            "champion_metrics": None,
            "challenger_metrics": None,
            "auc_delta": None,
            "should_promote": False,
        }

        if not champion_version:
            results["error"] = "No champion model in Production"
            return results

        if not challenger_version:
            results["error"] = "No challenger model in Staging"
            return results

        # Evaluate both
        logger.info(f"Evaluating champion v{champion_version} vs challenger v{challenger_version}")
        champion_metrics = self.evaluate_challenger(champion_version, test_df, target_col)
        challenger_metrics = self.evaluate_challenger(challenger_version, test_df, target_col)

        results["champion_metrics"] = champion_metrics
        results["challenger_metrics"] = challenger_metrics

        # Compare AUC
        champion_auc = champion_metrics.get("test_auc", 0)
        challenger_auc = challenger_metrics.get("test_auc", 0)
        auc_delta = challenger_auc - champion_auc
        results["auc_delta"] = auc_delta

        # Decision
        if auc_delta > AUC_IMPROVEMENT_THRESHOLD:
            results["should_promote"] = True
            logger.info(f"Challenger beats champion by {auc_delta:.4f} > {AUC_IMPROVEMENT_THRESHOLD} - PROMOTE")
        else:
            results["should_promote"] = False
            logger.info(f"Challenger AUC delta {auc_delta:.4f} <= {AUC_IMPROVEMENT_THRESHOLD} - NO PROMOTE")

        return results

    def auto_promote_if_better(
        self,
        test_df: pd.DataFrame,
        target_col: str = "delayed",
    ) -> Dict[str, Any]:
        """Automatically promote challenger if it beats champion.

        Args:
            test_df: Test DataFrame
            target_col: Target column

        Returns:
            Comparison results with promotion action taken
        """
        comparison = self.compare_champion_challenger(test_df, target_col)

        if comparison.get("should_promote"):
            challenger_version = comparison["challenger_version"]
            champion_version = comparison["champion_version"]
            self.promote_challenger_to_production(challenger_version, champion_version)
            comparison["action"] = "promoted"
        else:
            comparison["action"] = "no_promotion"

        return comparison

    def load_production_model(self):
        """Load the current production model."""
        version = self.get_champion_version()
        if not version:
            raise ValueError("No model in Production stage")
        model_uri = f"models:/{MODEL_NAME}/{version}"
        return mlflow.lightgbm.load_model(model_uri)

    def load_model_by_version(self, version: str):
        """Load a specific model version."""
        model_uri = f"models:/{MODEL_NAME}/{version}"
        return mlflow.lightgbm.load_model(model_uri)

    def list_versions(self) -> pd.DataFrame:
        """List all model versions with their stages."""
        versions = self.client.search_model_versions(f"name='{MODEL_NAME}'")
        data = []
        for v in versions:
            data.append({
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "status": v.status,
                "creation_timestamp": v.creation_timestamp,
                "description": v.description,
            })
        return pd.DataFrame(data).sort_values("version", ascending=False)

    def add_tags_to_version(self, version: str, tags: Dict[str, str]) -> None:
        """Add tags to a model version."""
        for key, value in tags.items():
            self.client.set_model_version_tag(MODEL_NAME, version, key, value)


def get_registry() -> ModelRegistry:
    """Get ModelRegistry instance."""
    return ModelRegistry()


if __name__ == "__main__":
    # Quick test
    registry = get_registry()
    print("Model versions:")
    print(registry.list_versions())