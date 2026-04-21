# ============================================================
# Terraform Infrastructure for VLM Production Platform
# AWS: EKS, S3, ECR, IAM, VPC, SageMaker
# ============================================================

terraform {
  required_version = ">= 1.5.0"
  
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.23"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.11"
    }
  }
  
  backend "s3" {
    bucket         = "vlm-terraform-state"
    key            = "infrastructure/terraform.tfstate"
    region         = "us-east-1"
    encrypt        = true
    dynamodb_table = "vlm-terraform-locks"
  }
}

provider "aws" {
  region = var.aws_region
  
  default_tags {
    tags = {
      Project     = "vlm-production"
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}

# ============================================================
# Variables
# ============================================================

variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Environment name"
  type        = string
  default     = "production"
}

variable "cluster_name" {
  description = "EKS cluster name"
  type        = string
  default     = "vlm-eks-cluster"
}

variable "cluster_version" {
  description = "Kubernetes version"
  type        = string
  default     = "1.29"
}

variable "gpu_instance_types" {
  description = "GPU instance types for training/inference"
  type        = list(string)
  default     = ["p4d.24xlarge", "p4de.24xlarge", "g5.4xlarge"]
}

variable "cpu_instance_types" {
  description = "CPU instance types for general workloads"
  type        = list(string)
  default     = ["m6i.2xlarge", "c6i.2xlarge"]
}

# ============================================================
# Data Sources
# ============================================================

data "aws_caller_identity" "current" {}
data "aws_availability_zones" "available" {
  state = "available"
}

# ============================================================
# VPC & Networking
# ============================================================

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"
  
  name = "vlm-vpc"
  cidr = "10.0.0.0/16"
  
  azs             = slice(data.aws_availability_zones.available.names, 0, 3)
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]
  
  enable_nat_gateway     = true
  single_nat_gateway     = false
  enable_dns_hostnames   = true
  enable_dns_support     = true
  
  # Tags for EKS auto-discovery
  tags = {
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
  }
  
  public_subnet_tags = {
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
    "kubernetes.io/role/elb"                    = "1"
  }
  
  private_subnet_tags = {
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
    "kubernetes.io/role/internal-elb"           = "1"
  }
}

# ============================================================
# EKS Cluster
# ============================================================

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"
  
  cluster_name    = var.cluster_name
  cluster_version = var.cluster_version
  
  cluster_endpoint_public_access  = true
  cluster_endpoint_private_access = true
  
  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets
  
  # EKS managed node groups
  eks_managed_node_groups = {
    # CPU nodes for general workloads
    general = {
      desired_size = 2
      min_size     = 1
      max_size     = 5
      
      instance_types = var.cpu_instance_types
      capacity_type  = "ON_DEMAND"
      
      labels = {
        workload = "general"
      }
      
      tags = {
        Name = "vlm-general-nodes"
      }
    }
    
    # GPU nodes for inference (auto-scaling)
    gpu = {
      desired_size = 1
      min_size     = 0
      max_size     = 4
      
      instance_types = ["g5.4xlarge"]
      capacity_type  = "ON_DEMAND"
      
      ami_type       = "AL2_x86_64_GPU"
      
      labels = {
        workload = "gpu-inference"
        nvidia.com/gpu = "true"
      }
      
      taints = [{
        key    = "nvidia.com/gpu"
        value  = "true"
        effect = "NO_SCHEDULE"
      }]
      
      tags = {
        Name = "vlm-gpu-nodes"
      }
    }
  }
  
  # Fargate profile for serverless workloads
  fargate_profiles = {
    monitoring = {
      name = "monitoring"
      selectors = [
        { namespace = "monitoring" }
      ]
      subnet_ids = module.vpc.private_subnets
    }
  }
  
  # Cluster addons
  cluster_addons = {
    coredns = {
      most_recent = true
    }
    kube-proxy = {
      most_recent = true
    }
    vpc-cni = {
      most_recent = true
    }
    aws-ebs-csi-driver = {
      most_recent = true
    }
  }
  
  # Enable IRSA (IAM Roles for Service Accounts)
  enable_irsa = true
  
  tags = {
    Name = var.cluster_name
  }
}

# ============================================================
# IAM Roles
# ============================================================

# SageMaker execution role
resource "aws_iam_role" "sagemaker_execution" {
  name = "vlm-sagemaker-execution-role"
  
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = {
        Service = "sagemaker.amazonaws.com"
      }
    }]
  })
}

resource "aws_iam_role_policy" "sagemaker_policy" {
  name = "vlm-sagemaker-policy"
  role = aws_iam_role.sagemaker_execution.id
  
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:ListBucket",
        ]
        Resource = [
          aws_s3_bucket.model_artifacts.arn,
          "${aws_s3_bucket.model_artifacts.arn}/*",
        ]
      },
      {
        Effect = "Allow"
        Action = [
          "ecr:GetAuthorizationToken",
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
        ]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "cloudwatch:PutMetricData",
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents",
        ]
        Resource = "*"
      },
    ]
  })
}

# EKS node IAM role for GPU nodes
resource "aws_iam_role_policy_attachment" "eks_worker_policy" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKSWorkerNodePolicy"
  role       = module.eks.eks_managed_node_groups["gpu"].iam_role_name
}

resource "aws_iam_role_policy_attachment" "eks_cni_policy" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEKS_CNI_Policy"
  role       = module.eks.eks_managed_node_groups["gpu"].iam_role_name
}

resource "aws_iam_role_policy_attachment" "ec2_container_registry" {
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
  role       = module.eks.eks_managed_node_groups["gpu"].iam_role_name
}

# ============================================================
# S3 Buckets
# ============================================================

# Training data bucket
resource "aws_s3_bucket" "training_data" {
  bucket = "vlm-training-data-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_versioning" "training_data" {
  bucket = aws_s3_bucket.training_data.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "training_data" {
  bucket = aws_s3_bucket.training_data.id
  
  rule {
    id     = "archive-old-versions"
    status = "Enabled"
    
    noncurrent_version_transition {
      noncurrent_days = 30
      storage_class   = "STANDARD_IA"
    }
    
    noncurrent_version_expiration {
      noncurrent_days = 90
    }
  }
}

# Model artifacts bucket
resource "aws_s3_bucket" "model_artifacts" {
  bucket = "vlm-model-artifacts-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_versioning" "model_artifacts" {
  bucket = aws_s3_bucket.model_artifacts.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "model_artifacts" {
  bucket = aws_s3_bucket.model_artifacts.id
  
  rule {
    id     = "transition-to-glacier"
    status = "Enabled"
    
    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
    
    transition {
      days          = 90
      storage_class = "GLACIER"
    }
  }
}

# Terraform state bucket
resource "aws_s3_bucket" "terraform_state" {
  bucket = "vlm-terraform-state"
}

resource "aws_s3_bucket_versioning" "terraform_state" {
  bucket = aws_s3_bucket.terraform_state.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_dynamodb_table" "terraform_locks" {
  name         = "vlm-terraform-locks"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "LockID"
  
  attribute {
    name = "LockID"
    type = "S"
  }
}

# ============================================================
# ECR Repositories
# ============================================================

resource "aws_ecr_repository" "vlm_train" {
  name                 = "vlm-train"
  image_tag_mutability = "IMMUTABLE"
  
  image_scanning_configuration {
    scan_on_push = true
  }
  
  force_delete = true
}

resource "aws_ecr_repository" "vlm_serve" {
  name                 = "vllm-serve"
  image_tag_mutability = "IMMUTABLE"
  
  image_scanning_configuration {
    scan_on_push = true
  }
  
  force_delete = true
}

resource "aws_ecr_repository" "vlm_ui" {
  name                 = "vlm-streamlit"
  image_tag_mutability = "IMMUTABLE"
  
  image_scanning_configuration {
    scan_on_push = true
  }
  
  force_delete = true
}

# Lifecycle policies for ECR
resource "aws_ecr_lifecycle_policy" "vlm_train" {
  repository = aws_ecr_repository.vlm_train.name
  
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep last 30 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 30
      }
      action = {
        type = "expire"
      }
    }]
  })
}

# ============================================================
# Security Groups
# ============================================================

resource "aws_security_group" "vlm_cluster" {
  name_prefix = "vlm-cluster-"
  description = "Security group for VLM EKS cluster"
  vpc_id      = module.vpc.vpc_id
  
  ingress {
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTPS access"
  }
  
  ingress {
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "HTTP access"
  }
  
  ingress {
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = [module.vpc.vpc_cidr_block]
    description = "vLLM API"
  }
  
  ingress {
    from_port   = 8501
    to_port     = 8501
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
    description = "Streamlit UI"
  }
  
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  
  tags = {
    Name = "vlm-cluster-sg"
  }
}

# ============================================================
# CloudWatch Log Groups
# ============================================================

resource "aws_cloudwatch_log_group" "vlm_training" {
  name              = "/aws/vlm/training"
  retention_in_days = 30
}

resource "aws_cloudwatch_log_group" "vlm_inference" {
  name              = "/aws/vlm/inference"
  retention_in_days = 30
}

# ============================================================
# Secrets Manager
# ============================================================

resource "aws_secretsmanager_secret" "huggingface_token" {
  name                    = "vlm/huggingface-token"
  description             = "HuggingFace API token for model access"
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret" "wandb_api_key" {
  name                    = "vlm/wandb-api-key"
  description             = "Weights & Biases API key"
  recovery_window_in_days = 7
}

# ============================================================
# Outputs
# ============================================================

output "cluster_endpoint" {
  description = "EKS cluster endpoint"
  value       = module.eks.cluster_endpoint
}

output "cluster_name" {
  description = "EKS cluster name"
  value       = module.eks.cluster_name
}

output "s3_training_bucket" {
  description = "S3 bucket for training data"
  value       = aws_s3_bucket.training_data.bucket
}

output "s3_model_bucket" {
  description = "S3 bucket for model artifacts"
  value       = aws_s3_bucket.model_artifacts.bucket
}

output "ecr_train_repo" {
  description = "ECR repository for training"
  value       = aws_ecr_repository.vlm_train.repository_url
}

output "ecr_serve_repo" {
  description = "ECR repository for serving"
  value       = aws_ecr_repository.vlm_serve.repository_url
}

output "ecr_ui_repo" {
  description = "ECR repository for UI"
  value       = aws_ecr_repository.vlm_ui.repository_url
}

output "sagemaker_role_arn" {
  description = "SageMaker execution role ARN"
  value       = aws_iam_role.sagemaker_execution.arn
}

output "vpc_id" {
  description = "VPC ID"
  value       = module.vpc.vpc_id
}
