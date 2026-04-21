# VLM Production Platform

**Vision Language Model (VLM) Training & Serving Platform**

A production-ready, end-to-end system for converting text-based language models into Vision Language Models (VLMs). Built on AWS with Kubernetes, featuring automated training pipelines, scalable inference serving, and comprehensive monitoring.

```
Data Ingestion → Preprocessing → Training → Model Registry → Serving → Monitoring
```

## Architecture

```mermaid
graph TB
    subgraph Data["Data Layer"]
        S3[(S3 Buckets)]
        Airflow[Airflow/Dagster]
        Ray[Ray Cluster]
    end
    
    subgraph Training["Training Layer"]
        SM[SageMaker]
        GPU[GPU Nodes EKS]
        WandB[Weights & Biases]
    end
    
    subgraph Registry["Model Registry"]
        MLflow[MLflow]
        S3Models[(S3 Model Artifacts)]
        HF[HuggingFace Hub]
    end
    
    subgraph Serving["Serving Layer"]
        vLLM[vLLM Server]
        EKS[EKS Cluster]
        LB[Load Balancer]
    end
    
    subgraph UI["User Interface"]
        Streamlit[Streamlit App]
        API[REST API]
    end
    
    subgraph Monitoring["Monitoring Layer"]
        Prom[Prometheus]
        Graf[Grafana]
        CW[CloudWatch]
    end
    
    S3 --> Ray --> SM
    SM --> GPU --> MLflow
    MLflow --> S3Models --> vLLM
    vLLM --> EKS --> LB --> Streamlit
    vLLM --> API
    EKS --> Prom --> Graf
    SM --> WandB
    EKS --> CW
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Training** | PyTorch, Transformers, PEFT (LoRA), Lightning |
| **Serving** | vLLM, FastAPI, NVIDIA Triton |
| **Orchestration** | Kubernetes (EKS), Helm |
| **Data** | S3, Ray, Dagster |
| **CI/CD** | GitHub Actions |
| **IaC** | Terraform |
| **Monitoring** | Prometheus, Grafana, CloudWatch |
| **UI** | Streamlit |

## Project Structure

```
vlm-production/
├── src/
│   ├── ingestion/          # Data ingestion pipelines
│   │   ├── ingest.py       # S3/local/HF data ingestion with Ray
│   │   └── dagster_pipeline.py  # Dagster orchestration
│   ├── training/           # Training modules
│   │   ├── q_former.py     # Q-Former architecture
│   │   ├── lm_to_vlm.py    # VLM wrapper with LoRA
│   │   └── trainer.py      # Production trainer
│   ├── serving/            # Model serving
│   │   └── vllm_server.py  # vLLM FastAPI server
│   └── monitoring/         # Monitoring utilities
├── infra/
│   └── terraform/          # AWS infrastructure (EKS, S3, ECR, IAM)
├── k8s/                    # Kubernetes manifests
├── notebooks/              # Jupyter notebooks for training
├── streamlit/              # Streamlit UI application
├── monitoring/             # Prometheus & Grafana configs
├── .github/workflows/      # CI/CD pipelines
├── Dockerfile.vlm-train    # Training container
├── Dockerfile.vllm-serve   # Serving container
├── Dockerfile.streamlit    # UI container
├── docker-compose.yml      # Local development stack
├── Makefile               # Command shortcuts
└── requirements.txt       # Python dependencies
```

## Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- AWS CLI configured
- kubectl
- Terraform 1.5+

### 1. Install Dependencies

```bash
make install
# or
pip install -r requirements.txt
```

### 2. Start Local Development Stack

```bash
make dev-up
```

Services will be available at:
- **Streamlit UI**: http://localhost:8501
- **vLLM API**: http://localhost:8000
- **MLflow**: http://localhost:5000
- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090

### 3. Run Training (Notebook)

```bash
jupyter notebook notebooks/vlm_full_pipeline.ipynb
```

### 4. Deploy to AWS

```bash
# Create infrastructure
make infra-up

# Configure kubectl
make kubeconfig

# Build and push images
make push

# Deploy to EKS
make deploy
```

## Training Pipeline

### Q-Former Training (Stage 1)

Trains a Query Transformer to align visual features with text embeddings using contrastive learning (CLIP-style).

```bash
python -m src.training.trainer \
    --stage qformer \
    --epochs 5 \
    --batch-size 8 \
    --lr 1e-4
```

### VLM Fine-tuning (Stage 2)

Adapts a pretrained LLM (SmolLM/Qwen) to understand visual inputs through the trained Q-Former with LoRA.

```bash
python -m src.training.trainer \
    --stage vlm \
    --epochs 5 \
    --batch-size 8 \
    --lr 5e-4 \
    --lora-r 16
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ready` | GET | Readiness probe |
| `/predict` | POST | Image + text inference (multipart) |
| `/predict/json` | POST | JSON inference (base64 image) |
| `/metrics` | GET | Prometheus metrics |
| `/model/info` | GET | Model information |

### Example API Call

```bash
curl -X POST http://localhost:8000/predict \
  -F "image=@photo.jpg" \
  -F "prompt=Describe this image:" \
  -F "max_new_tokens=100"
```

## Infrastructure

### AWS Resources Created by Terraform

| Resource | Purpose |
|----------|---------|
| EKS Cluster | Kubernetes orchestration |
| GPU Node Group | g5.4xlarge for inference |
| CPU Node Group | m6i.2xlarge for general workloads |
| S3 Buckets | Training data, model artifacts |
| ECR Repositories | Container image registry |
| IAM Roles | Service permissions |
| Security Groups | Network access control |
| CloudWatch Logs | Centralized logging |

### Kubernetes Architecture

```
┌─────────────────────────────────────────┐
│              Ingress (ALB)              │
│         vlm.example.com                 │
├──────────────────┬──────────────────────┤
│  /               │  /api                │
│  Streamlit       │  vLLM Service        │
│  (2-10 replicas) │  (1-4 replicas, GPU) │
└──────────────────┴──────────────────────┘
```

### Autoscaling Configuration

| Component | Min | Max | Metric |
|-----------|-----|-----|--------|
| vLLM | 1 | 4 | Latency, CPU |
| Streamlit | 2 | 10 | CPU, Memory |
| GPU Nodes | 0 | 4 | Pending pods |

## Monitoring

### Metrics Collected

| Category | Metrics |
|----------|---------|
| **Inference** | Request rate, latency (p50/p95/p99), tokens/sec |
| **GPU** | Utilization, memory usage, temperature |
| **Model** | Model load status, drift detection |
| **System** | CPU, memory, disk I/O |

### Alerts

| Alert | Condition | Severity |
|-------|-----------|----------|
| HighLatency | p95 > 2s | Warning |
| HighErrorRate | 5xx > 0.1/s | Critical |
| ModelNotLoaded | model_loaded == 0 | Critical |
| HighGPUMemory | usage > 90% | Warning |

### Dashboards

Access Grafana at `http://localhost:3000` (local) or via LoadBalancer (AWS).

## Development

### Code Quality

```bash
make lint        # Run all linters
make format      # Format code with black/isort
make test        # Run test suite
```

### CI/CD Pipeline

1. **Lint & Test**: Code quality checks
2. **Build Images**: Docker build with vulnerability scanning
3. **Terraform**: Infrastructure as Code validation and apply
4. **Deploy**: Kubernetes manifest application
5. **Smoke Tests**: Health check verification

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_REGION` | AWS region | `us-east-1` |
| `MODEL_PATH` | Model directory | `/app/models` |
| `API_ENDPOINT` | vLLM API URL | `http://localhost:8000` |
| `USE_WANDB` | Enable W&B logging | `true` |
| `CUDA_VISIBLE_DEVICES` | GPU selection | `0` |

## License

MIT License - See LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Run tests: `make test`
4. Submit a pull request

## Acknowledgments

- Based on [Q-Former](https://arxiv.org/abs/2301.12597) architecture
- Uses [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct) by HuggingFaceTB
- Inspired by [AVBiswas/vlm](https://github.com/avbiswas/vlm) reference implementation
