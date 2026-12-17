"""Main FastAPI application for Previsão Atraso de Entrega."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from previsao_atraso.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print(f"Starting {settings.mlflow_model_name} API on {settings.api_host}:{settings.api_port}")
    print(f"MLflow tracking URI: {settings.mlflow_tracking_uri}")
    yield
    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title="Previsão de Atraso de Entrega",
    description="ML API for predicting delivery delays in Brazilian e-commerce",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Previsão de Atraso de Entrega",
        "version": "0.1.0",
        "description": "ML API for predicting delivery delays in Brazilian e-commerce",
        "docs": "/docs",
    }


# Import and include routers
from previsao_atraso.serving.api import router as predict_router
app.include_router(predict_router, prefix="/api/v1")

# from previsao_atraso.monitoring.scheduler import router as monitoring_router
# app.include_router(monitoring_router, prefix="/api/v1/monitoring")