"""Pydantic schemas for Previsão Atraso API."""
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Single order prediction request.

    All features must be available at purchase time.
    """

    # Customer features (available at purchase)
    customer_state: str = Field(..., description="Customer state (UF)", example="SP")
    customer_city: str = Field(..., description="Customer city", example="sao paulo")

    # Product features (available at purchase)
    product_category: str = Field(..., description="Product category", example="bed_bath_table")

    # Order features (available at purchase)
    price: float = Field(..., gt=0, description="Total order price", example=150.0)
    freight_value: float = Field(..., ge=0, description="Freight value", example=25.0)
    payment_type: str = Field(..., description="Payment type", example="credit_card")
    payment_installments: int = Field(..., ge=1, le=24, description="Number of installments", example=1)

    # Seller ID for historical metrics lookup
    seller_id: str = Field(..., description="Seller ID", example="seller_123")

    @field_validator("customer_state")
    @classmethod
    def validate_state(cls, v: str) -> str:
        return v.upper().strip()

    @field_validator("payment_type")
    @classmethod
    def validate_payment_type(cls, v: str) -> str:
        allowed = {"credit_card", "boleto", "voucher", "debit_card", "unknown"}
        if v.lower() not in allowed:
            return "unknown"
        return v.lower()


class BatchPredictRequest(BaseModel):
    """Batch prediction request."""

    orders: List[PredictRequest] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    """Single order prediction response."""

    order_id: str = Field(..., description="Unique prediction ID")
    risk_score: float = Field(..., ge=0, le=1, description="Probability of delay > 3 days")
    predicted_delay_days: float = Field(..., ge=0, description="Predicted delay in days")
    confidence: str = Field(..., description="Confidence level: low, medium, high")
    model_version: str = Field(..., description="Model version used for prediction")

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        allowed = {"low", "medium", "high"}
        if v.lower() not in allowed:
            raise ValueError(f"Confidence must be one of {allowed}")
        return v.lower()


class BatchPredictResponse(BaseModel):
    """Batch prediction response."""

    predictions: List[PredictResponse]
    model_version: str
    total_orders: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    model_loaded: bool = False
    model_version: Optional[str] = None


class ErrorResponse(BaseModel):
    """Error response."""

    detail: str
    code: str = "PREDICTION_ERROR"


# Confidence thresholds (configurable via environment)
CONFIDENCE_THRESHOLDS = {
    "low_high": 0.3,    # Below this = low confidence
    "high_low": 0.7,    # Above this = high confidence
    # Between = medium confidence
}


def map_confidence(probability: float, low_threshold: float = 0.3, high_threshold: float = 0.7) -> str:
    """Map predicted probability to confidence level.

    Args:
        probability: Predicted probability (0-1)
        low_threshold: Below this = "low"
        high_threshold: Above this = "high"

    Returns:
        Confidence level: "low", "medium", or "high"
    """
    if probability < low_threshold:
        return "low"
    elif probability > high_threshold:
        return "high"
    else:
        return "medium"