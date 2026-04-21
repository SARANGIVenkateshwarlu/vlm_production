# Additional outputs for VLM infrastructure

output "kubeconfig_command" {
  description = "Command to update kubeconfig"
  value       = "aws eks update-kubeconfig --region ${var.aws_region} --name ${module.eks.cluster_name}"
}

output "deploy_command" {
  description = "Command to deploy VLM services"
  value       = "kubectl apply -f k8s/"
}
