"""FastAPI serving endpoints for Previsão Atraso predictions."""
from fastapi import APIRouter, HTTPException, Request
from typing import List
import time
import logging

from previsao_atraso.serving.schemas import (
    PredictRequest,
    PredictResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ErrorResponse,
)
from previsao_atraso.serving.predictor import get_predictor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post(
    "",
    response_model=PredictResponse,
    summary="Predict delivery delay risk for a single order",
    description="Predicts delay risk at purchase time using customer, product, order, and seller features.",
    responses={
        200: {"description": "Successful prediction", "model": PredictResponse},
        422: {"description": "Validation error", "model": ErrorResponse},
        500: {"description": "Prediction error", "model": ErrorResponse},
    },
)
async def predict(request: PredictRequest) -> PredictResponse:
    """Predict delivery delay risk for a single order.

    Args:
        request: Purchase-time features for the order

    Returns:
        Prediction with risk score, predicted delay days, and confidence
    """
    start = time.time()

    try:
        predictor = get_predictor()

        if not predictor.is_ready:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Please check MLflow connection.",
            )

        result = predictor.predict(request)

        # Generate unique prediction ID
        import uuid
        order_id = f"pred_{uuid.uuid4().hex[:8]}"

        latency_ms = (time.time() - start) * 1000

        if latency_ms > 100:
            logger.warning(f"Prediction latency {latency_ms:.1f}ms exceeded 100ms target")

        logger.info(f"Prediction {order_id}: risk={result['risk_score']:.3f}, "
                    f"delay={result['predicted_delay_days']:.1f} days, "
                    f"confidence={result['confidence']}, latency={latency_ms:.1f}ms")

        return PredictResponse(
            order_id=order_id,
            risk_score=result["risk_score"],
            predicted_delay_days=result["predicted_delay_days"],
            confidence=result["confidence"],
            model_version=result["model_version"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )


@router.post(
    "/batch",
    response_model=BatchPredictResponse,
    summary="Predict delivery delay risk for multiple orders",
    description="Batch prediction for up to 1000 orders.",
    responses={
        200: {"description": "Successful batch prediction", "model": BatchPredictResponse},
        422: {"description": "Validation error", "model": ErrorResponse},
        500: {"description": "Prediction error", "model": ErrorResponse},
    },
)
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Predict delivery delay risk for multiple orders.

    Args:
        request: List of orders with purchase-time features

    Returns:
        List of predictions with risk scores, predicted delay days, and confidence
    """
    start = time.time()

    try:
        predictor = get_predictor()

        if not predictor.is_ready:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded. Please check MLflow connection.",
            )

        results = predictor.predict_batch(request.orders)

        import uuid
        predictions = []
        for i, result in enumerate(results):
            order_id = f"pred_{uuid.uuid4().hex[:8]}"
            predictions.append(PredictResponse(
                order_id=order_id,
                risk_score=result["risk_score"],
                predicted_delay_days=result["predicted_delay_days"],
                confidence=result["confidence"],
                model_version=result["model_version"],
            ))

        latency_ms = (time.time() - start) * 1000
        logger.info(f"Batch prediction: {len(predictions)} orders, "
                    f"latency={latency_ms:.1f}ms ({latency_ms/len(predictions):.1f}ms/order)")

        return BatchPredictResponse(
            predictions=predictions,
            model_version=results[0]["model_version"] if results else "unknown",
            total_orders=len(predictions),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}",
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Model health check",
    description="Check if model is loaded and ready for predictions.",
)
async def model_health() -> HealthResponse:
    """Health check endpoint for model serving."""
    predictor = get_predictor()
    return HealthResponse(
        status="ok" if predictor.is_ready else "degraded",
        model_loaded=predictor.is_ready,
        model_version=predictor.model_version if predictor.is_ready else None,
    )