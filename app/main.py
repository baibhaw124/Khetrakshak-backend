import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.database import Base, engine
from app import models  # noqa: F401
from app.limiter import limiter
from app.routers import auth, disease, farm
from app.routers.weather import router as weather_router

Base.metadata.create_all(bind=engine)

IS_PROD = os.getenv("ENV", "development").lower() == "production"

app = FastAPI(
    title="Khetrakshak AI API",
    description="AI-powered crop health, disease detection and risk assessment system",
    version="1.2.0",
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://khetrakshak-ai.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(auth.router)
app.include_router(disease.router)
app.include_router(farm.router)
app.include_router(weather_router)


@app.get("/")
def root():
    return {
        "project": "Khetrakshak AI",
        "status": "online",
        "message": "Khetrakshak AI backend is running",
    }


@app.get("/health")
@app.get("/healthz")
def health_check():
    return {"status": "healthy", "service": "khetrakshak-backend"}


@app.get("/readyz")
def readiness_check():
    return {"status": "ready", "service": "khetrakshak-backend"}