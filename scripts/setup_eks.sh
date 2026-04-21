#!/bin/bash
# Setup script for EKS cluster
# Usage: ./scripts/setup_eks.sh

set -e

echo "Setting up VLM EKS cluster..."

# Variables
AWS_REGION="${AWS_REGION:-us-east-1}"
CLUSTER_NAME="${CLUSTER_NAME:-vlm-eks-cluster}"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

# 1. Update kubeconfig
echo "Updating kubeconfig..."
aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER_NAME"

# 2. Install NVIDIA device plugin
echo "Installing NVIDIA GPU device plugin..."
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.5/nvidia-device-plugin.yml

# 3. Install AWS Load Balancer Controller
echo "Installing AWS Load Balancer Controller..."
helm repo add eks https://aws.github.io/eks-charts
helm repo update
helm install aws-load-balancer-controller eks/aws-load-balancer-controller \
  -n kube-system \
  --set clusterName="$CLUSTER_NAME" \
  --set serviceAccount.create=true \
  --set serviceAccount.name=aws-load-balancer-controller \
  --set region="$AWS_REGION" \
  --set vpcId=$(aws eks describe-cluster --name "$CLUSTER_NAME" --query "cluster.resourcesVpcConfig.vpcId" --output text)

# 4. Install Cluster Autoscaler
echo "Installing Cluster Autoscaler..."
helm install cluster-autoscaler eks/cluster-autoscaler \
  -n kube-system \
  --set autoDiscovery.clusterName="$CLUSTER_NAME" \
  --set awsRegion="$AWS_REGION"

# 5. Install Prometheus Stack
echo "Installing Prometheus..."
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f monitoring/prometheus/

# 6. Install Grafana
echo "Installing Grafana..."
kubectl apply -f monitoring/grafana/

echo "EKS setup complete!"
echo ""
echo "Services:"
echo "  Grafana:    kubectl port-forward svc/grafana 3000:80 -n monitoring"
echo "  Prometheus: kubectl port-forward svc/prometheus 9090:9090 -n monitoring"
