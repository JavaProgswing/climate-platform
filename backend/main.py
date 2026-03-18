# backend/main.py

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import store
from backend.routers import flood, heat, energy, city
from backend.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all models on startup — runs once before first request
    store.load_all()
    yield
    # Cleanup on shutdown (nothing needed here)


app = FastAPI(
    title="Climate Adaptation Platform API",
    description="AI-driven flood prediction, urban heat monitoring, and energy forecasting",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow React frontend (port 3000) to call the API (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(flood.router)
app.include_router(heat.router)
app.include_router(energy.router)
app.include_router(city.router)


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        models_loaded=store.loaded,
        available_endpoints=[
            "POST /flood/predict",
            "POST /heat/predict",
            "POST /energy/predict",
            "GET  /flood/cities",
            "GET  /heat/cities",
            "GET  /energy/cities",
        ],
    )


@app.get("/")
def root():
    return {
        "message": "Climate Adaptation Platform API",
        "docs": "http://localhost:8000/docs",
        "health": "http://localhost:8000/health",
    }
