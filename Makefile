# ============================================================
# VLM Production Makefile
# Commands for infrastructure, training, and deployment
# ============================================================

.PHONY: help install test lint build push deploy train clean infra-up infra-down

# Default target
help:
	@echo "VLM Production - Available Commands:"
	@echo ""
	@echo "  Setup & Development:"
	@echo "    make install          Install dependencies"
	@echo "    make install-dev      Install dev dependencies"
	@echo "    make test             Run tests"
	@echo "    make lint             Run linting"
	@echo "    make format           Format code"
	@echo ""
	@echo "  Local Development:"
	@echo "    make dev-up           Start local dev stack (docker-compose)"
	@echo "    make dev-down         Stop local dev stack"
	@echo "    make dev-logs         View dev stack logs"
	@echo ""
	@echo "  Infrastructure:"
	@echo "    make infra-init       Initialize Terraform"
	@echo "    make infra-plan       Plan Terraform changes"
	@echo "    make infra-up         Apply Terraform (create infrastructure)"
	@echo "    make infra-down       Destroy Terraform infrastructure"
	@echo ""
	@echo "  Build & Push:"
	@echo "    make build            Build all Docker images"
	@echo "    make build-train      Build training image"
	@echo "    make build-serve      Build serving image"
	@echo "    make build-ui         Build UI image"
	@echo "    make push             Push images to ECR"
	@echo ""
	@echo "  Deploy:"
	@echo "    make deploy           Deploy to EKS"
	@echo "    make deploy-k8s       Apply Kubernetes manifests"
	@echo "    make undeploy         Remove from EKS"
	@echo ""
	@echo "  Training:"
	@echo "    make train            Run training locally"
	@echo "    make train-sagemaker  Submit SageMaker training job"
	@echo "    make notebook         Start Jupyter notebook"
	@echo ""
	@echo "  Monitoring:"
	@echo "    make monitoring       Deploy monitoring stack"
	@echo "    make port-forward     Port-forward services"
	@echo ""
	@echo "  Utility:"
	@echo "    make clean            Clean generated files"
	@echo "    make kubeconfig       Update kubeconfig for EKS"

# ============================================================
# Setup & Development
# ============================================================

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -r requirements-dev.txt
	pip install -e .
	pre-commit install

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	flake8 src/ streamlit/ tests/ --max-line-length=100
	pylint src/ --disable=R,C
	mypy src/ --ignore-missing-imports

format:
	black src/ streamlit/ tests/
	isort src/ streamlit/ tests/

# ============================================================
# Local Development
# ============================================================

dev-up:
	docker-compose up -d
	@echo "Services starting..."
	@echo "  Streamlit UI:  http://localhost:8501"
	@echo "  vLLM API:      http://localhost:8000"
	@echo "  MLflow:        http://localhost:5000"
	@echo "  Grafana:       http://localhost:3000"
	@echo "  Prometheus:    http://localhost:9090"
	@echo "  MinIO:         http://localhost:9001"

dev-down:
	docker-compose down

dev-logs:
	docker-compose logs -f

# ============================================================
# Infrastructure (Terraform)
# ============================================================

infra-init:
	cd infra/terraform && terraform init

infra-plan:
	cd infra/terraform && terraform plan

infra-up: infra-init
	cd infra/terraform && terraform apply -auto-approve
	@echo "Infrastructure created!"
	@echo "Run 'make kubeconfig' to configure kubectl"

infra-down:
	cd infra/terraform && terraform destroy -auto-approve

# ============================================================
# Docker Build
# ============================================================

build: build-train build-serve build-ui

build-train:
	docker build -f Dockerfile.vlm-train -t vlm-train:latest .

build-serve:
	docker build -f Dockerfile.vllm-serve -t vllm-serve:latest .

build-ui:
	docker build -f Dockerfile.streamlit -t vlm-streamlit:latest .

push: build
	@echo "Pushing images to ECR..."
	$$(aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin $(ECR_REGISTRY))
	docker tag vlm-train:latest $(ECR_REGISTRY)/vlm-train:latest
	docker tag vllm-serve:latest $(ECR_REGISTRY)/vllm-serve:latest
	docker tag vlm-streamlit:latest $(ECR_REGISTRY)/vlm-streamlit:latest
	docker push $(ECR_REGISTRY)/vlm-train:latest
	docker push $(ECR_REGISTRY)/vllm-serve:latest
	docker push $(ECR_REGISTRY)/vlm-streamlit:latest

# ============================================================
# Kubernetes Deployment
# ============================================================

deploy: kubeconfig deploy-k8s monitoring

deploy-k8s:
	@echo "Applying Kubernetes manifests..."
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/service-account.yaml
	kubectl apply -f k8s/model-pvc.yaml
	kubectl apply -f k8s/gpu-device-plugin.yaml
	kubectl apply -f k8s/vllm-deployment.yaml
	kubectl apply -f k8s/streamlit.yaml
	kubectl apply -f k8s/ingress.yaml
	@echo "Waiting for deployments to be ready..."
	kubectl rollout status deployment/vllm-service -n vlm --timeout=600s
	kubectl rollout status deployment/vlm-ui -n vlm --timeout=300s

undeploy:
	kubectl delete -f k8s/ --ignore-not-found=true

kubeconfig:
	aws eks update-kubeconfig --region us-east-1 --name vlm-eks-cluster

port-forward:
	@echo "Port-forwarding services..."
	@echo "  UI:    http://localhost:8501"
	@echo "  API:   http://localhost:8000"
	@kubectl port-forward svc/vlm-ui 8501:80 -n vlm &
	@kubectl port-forward svc/vllm-service 8000:8000 -n vlm &

# ============================================================
# Training
# ============================================================

train:
	python -m src.training.trainer \
		--config configs/training.yaml \
		--output-dir ./checkpoints

train-sagemaker:
	python scripts/submit_training_job.py \
		--image $(ECR_REGISTRY)/vlm-train:latest \
		--role-arn $(SAGEMAKER_ROLE_ARN) \
		--instance-type g5.4xlarge

notebook:
	jupyter notebook notebooks/ --ip=0.0.0.0 --port=8888 --no-browser --allow-root

# ============================================================
# Monitoring
# ============================================================

monitoring:
	kubectl apply -f monitoring/prometheus/
	kubectl apply -f monitoring/grafana/
	@echo "Monitoring deployed!"
	@echo "  Grafana:    kubectl port-forward svc/grafana 3000:80 -n monitoring"
	@echo "  Prometheus: kubectl port-forward svc/prometheus 9090:9090 -n monitoring"

# ============================================================
# Utility
# ============================================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .coverage htmlcov/

clean-all: clean
	docker-compose down -v
	rm -rf checkpoints/ logs/ models/
