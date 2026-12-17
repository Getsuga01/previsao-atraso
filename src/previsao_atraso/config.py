"""Configuration settings for Previsão Atraso ML Pipeline."""
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    project_root: Path = Field(default=Path(__file__).parent.parent.parent)
    data_raw_dir: Path = Field(default=Path("data/raw"))
    data_processed_dir: Path = Field(default=Path("data/processed"))

    # MLflow
    mlflow_tracking_uri: str = Field(default="http://localhost:5000")
    mlflow_model_name: str = Field(default="previsao-atraso-champion")
    mlflow_artifact_location: str = Field(default="s3://mlflow-artifacts")

    # Feature Store (PostgreSQL)
    feature_store_host: str = Field(default="localhost")
    feature_store_port: int = Field(default=5432)
    feature_store_db: str = Field(default="feature_store")
    feature_store_user: str = Field(default="postgres")
    feature_store_password: str = Field(default="postgres")

    @property
    def feature_store_url(self) -> str:
        """PostgreSQL connection URL."""
        return (
            f"postgresql://{self.feature_store_user}:{self.feature_store_password}"
            f"@{self.feature_store_host}:{self.feature_store_port}/{self.feature_store_db}"
        )

    # MinIO (S3-compatible)
    minio_endpoint: str = Field(default="localhost:9000")
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin")
    minio_bucket: str = Field(default="mlflow-artifacts")
    minio_secure: bool = Field(default=False)

    @property
    def minio_url(self) -> str:
        """MinIO endpoint URL."""
        protocol = "https" if self.minio_secure else "http"
        return f"{protocol}://{self.minio_endpoint}"

    # Model
    model_threshold_days: int = Field(default=3)
    temporal_split_date: str = Field(default="2018-06-01")

    # Retraining
    retrain_schedule_cron: str = Field(default="0 2 1 * *")  # Monthly at 2 AM on 1st
    retrain_min_new_orders: int = Field(default=1000)
    retrain_auc_improvement_threshold: float = Field(default=0.01)

    # Monitoring
    drift_psi_threshold: float = Field(default=0.1)
    monitoring_report_retention_days: int = Field(default=30)

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_workers: int = Field(default=4)

    # Kaggle
    kaggle_username: str | None = Field(default=None)
    kaggle_key: str | None = Field(default=None)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()