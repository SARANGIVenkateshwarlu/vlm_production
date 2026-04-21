# Variable declarations for VLM infrastructure

variable "aws_region" {
  description = "AWS region for infrastructure"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Environment (production, staging, dev)"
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
  description = "GPU instance types for ML workloads"
  type        = list(string)
  default     = ["g5.4xlarge"]
}

variable "cpu_instance_types" {
  description = "CPU instance types for general workloads"
  type        = list(string)
  default     = ["m6i.2xlarge"]
}
