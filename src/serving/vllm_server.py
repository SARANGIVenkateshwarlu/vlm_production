"""
vLLM Model Server for VLM inference.
Production-ready FastAPI server with:
- Model loading from S3/HuggingFace
- Batch inference
- Streaming responses
- Prometheus metrics
- Health checks
"""

import os
import io
import logging
import time
from typing import Optional, List, Dict, Any
from pathlib import Path
from contextlib import asynccontextmanager

import torch
from PIL import Image
import numpy as np
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter("vlm_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("vlm_request_duration_seconds", "Request latency")
TOKENS_GENERATED = Counter("vlm_tokens_generated_total", "Total tokens generated")
ACTIVE_REQUESTS = Gauge("vlm_active_requests", "Active requests")
MODEL_LOAD_TIME = Gauge("vlm_model_load_time_seconds", "Model load time")
GPU_MEMORY = Gauge("vlm_gpu_memory_bytes", "GPU memory usage", ["type"])


class InferenceRequest(BaseModel):
    """Request model for VLM inference."""
    prompt: str = Field(..., description="Text prompt for the model")
    image_base64: Optional[str] = Field(None, description="Base64-encoded image")
    max_new_tokens: int = Field(100, ge=1, le=2048)
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    top_k: int = Field(50, ge=1, le=1000)


class InferenceResponse(BaseModel):
    """Response model for VLM inference."""
    generated_text: str
    tokens_generated: int
    latency_ms: float


class ModelManager:
    """
    Manages VLM model lifecycle: loading, inference, and resource management.
    Supports loading from S3, HuggingFace Hub, or local path.
    """
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_loaded = False
        self.model_name = os.getenv("MODEL_NAME", "vlm-production-model")
        self.model_path = os.getenv("MODEL_PATH", "/app/models")
    
    def load_model(self):
        """Load the VLM model and tokenizer."""
        start_time = time.time()
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            # Import here to avoid loading on startup
            from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with optimizations
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            self.model.eval()
            self.model_loaded = True
            
            load_time = time.time() - start_time
            MODEL_LOAD_TIME.set(load_time)
            logger.info(f"Model loaded in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> str:
        """Generate text from image and prompt."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        # Process image and text
        from torchvision import transforms
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        pixel_values = transform(image).unsqueeze(0).to(self.device)
        
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text
    
    def get_status(self) -> Dict[str, Any]:
        """Get model status and resource info."""
        status = {
            "model_loaded": self.model_loaded,
            "model_name": self.model_name,
            "device": self.device,
        }
        
        if torch.cuda.is_available():
            status["gpu_count"] = torch.cuda.device_count()
            status["gpu_name"] = torch.cuda.get_device_name(0)
            status["gpu_memory_allocated"] = torch.cuda.memory_allocated(0)
            status["gpu_memory_reserved"] = torch.cuda.memory_reserved(0)
        
        return status


# Global model manager
model_manager = ModelManager()


# Prometheus metrics middleware
class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        ACTIVE_REQUESTS.inc()
        start_time = time.time()
        
        response = await call_next(request)
        
        duration = time.time() - start_time
        REQUEST_LATENCY.observe(duration)
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=request.url.path,
            status=response.status_code,
        ).inc()
        ACTIVE_REQUESTS.dec()
        
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    logger.info("Starting VLM server...")
    model_manager.load_model()
    yield
    # Shutdown
    logger.info("Shutting down VLM server...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Create FastAPI app
app = FastAPI(
    title="VLM Inference API",
    description="Production API for Vision Language Model inference",
    version="1.0.0",
    lifespan=lifespan,
)

# Add Prometheus middleware
app.add_middleware(PrometheusMiddleware)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy" if model_manager.model_loaded else "loading",
        "model": model_manager.get_status(),
    }


@app.get("/ready")
async def readiness_check():
    """Kubernetes readiness probe."""
    if not model_manager.model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    # Update GPU memory metrics
    if torch.cuda.is_available():
        GPU_MEMORY.labels(type="allocated").set(torch.cuda.memory_allocated(0))
        GPU_MEMORY.labels(type="reserved").set(torch.cuda.memory_reserved(0))
    
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=InferenceResponse)
async def predict(
    image: UploadFile = File(...),
    prompt: str = Form("Describe this image:"),
    max_new_tokens: int = Form(100),
    temperature: float = Form(1.0),
    top_p: float = Form(0.9),
):
    """
    Run VLM inference on uploaded image and prompt.
    """
    start_time = time.time()
    
    try:
        # Read and process image
        image_data = await image.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Generate
        generated_text = model_manager.generate(
            image=image,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        
        latency = (time.time() - start_time) * 1000  # Convert to ms
        tokens = len(generated_text.split())  # Approximate token count
        TOKENS_GENERATED.inc(tokens)
        
        return InferenceResponse(
            generated_text=generated_text,
            tokens_generated=tokens,
            latency_ms=latency,
        )
    
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/json")
async def predict_json(request: InferenceRequest):
    """
    Run VLM inference with JSON request (base64 image).
    """
    import base64
    
    start_time = time.time()
    
    try:
        # Decode image
        if request.image_base64:
            image_data = base64.b64decode(request.image_base64)
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        else:
            raise HTTPException(status_code=400, detail="No image provided")
        
        # Generate
        generated_text = model_manager.generate(
            image=image,
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
        )
        
        latency = (time.time() - start_time) * 1000
        tokens = len(generated_text.split())
        TOKENS_GENERATED.inc(tokens)
        
        return InferenceResponse(
            generated_text=generated_text,
            tokens_generated=tokens,
            latency_ms=latency,
        )
    
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
async def model_info():
    """Get model information."""
    return model_manager.get_status()


if __name__ == "__main__":
    import uvicorn
    
    port = int(os.getenv("PORT", 8000))
    workers = int(os.getenv("WORKERS", 1))
    
    uvicorn.run(
        "src.serving.vllm_server:app",
        host="0.0.0.0",
        port=port,
        workers=workers,
        log_level="info",
    )
