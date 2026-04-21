"""
Script to submit SageMaker training jobs.
"""

import argparse
import boto3
import sagemaker
from sagemaker.pytorch import PyTorch


def submit_training_job(
    image_uri: str,
    role_arn: str,
    instance_type: str = "g5.4xlarge",
    instance_count: int = 1,
    data_s3: str = None,
    output_s3: str = None,
    hyperparameters: dict = None,
):
    """Submit a training job to SageMaker."""
    
    sagemaker_session = sagemaker.Session()
    
    # Default S3 paths
    if output_s3 is None:
        account = boto3.client("sts").get_caller_identity()["Account"]
        output_s3 = f"s3://vlm-model-artifacts-{account}/training-jobs"
    
    estimator = PyTorch(
        image_uri=image_uri,
        role=role_arn,
        instance_type=instance_type,
        instance_count=instance_count,
        output_path=output_s3,
        sagemaker_session=sagemaker_session,
        hyperparameters=hyperparameters or {},
        environment={
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
        debugger_hook_config=False,
    )
    
    # Set data channels
    inputs = {}
    if data_s3:
        inputs["training"] = data_s3
    
    estimator.fit(inputs=inputs if inputs else None, wait=False)
    
    print(f"Training job submitted: {estimator.latest_training_job.name}")
    print(f"Output path: {output_s3}")
    
    return estimator.latest_training_job.name


def main():
    parser = argparse.ArgumentParser(description="Submit SageMaker training job")
    parser.add_argument("--image", required=True, help="ECR image URI")
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--instance-type", default="g5.4xlarge")
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--data-s3", help="S3 path to training data")
    parser.add_argument("--output-s3", help="S3 path for model output")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    
    args = parser.parse_args()
    
    hyperparameters = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
    }
    
    job_name = submit_training_job(
        image_uri=args.image,
        role_arn=args.role_arn,
        instance_type=args.instance_type,
        instance_count=args.instance_count,
        data_s3=args.data_s3,
        output_s3=args.output_s3,
        hyperparameters=hyperparameters,
    )
    
    print(f"Job Name: {job_name}")


if __name__ == "__main__":
    main()
