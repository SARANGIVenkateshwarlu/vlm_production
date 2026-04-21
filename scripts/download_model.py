"""
Script to download models from S3/HuggingFace for serving.
"""

import argparse
import os
import boto3
from pathlib import Path
from huggingface_hub import snapshot_download


def download_from_s3(s3_uri: str, local_path: str):
    """Download model artifacts from S3."""
    s3 = boto3.client("s3")
    
    # Parse S3 URI
    s3_path = s3_uri.replace("s3://", "")
    bucket, prefix = s3_path.split("/", 1)
    
    local_path = Path(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    
    # List and download objects
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative_path = key[len(prefix):].lstrip("/")
            file_path = local_path / relative_path
            
            if not relative_path:  # Skip directory markers
                continue
                
            file_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading: {key} -> {file_path}")
            s3.download_file(bucket, key, str(file_path))
    
    print(f"Model downloaded to {local_path}")


def download_from_huggingface(repo_id: str, local_path: str):
    """Download model from HuggingFace Hub."""
    local_path = Path(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading from HuggingFace: {repo_id}")
    snapshot_download(repo_id, local_dir=str(local_path))
    print(f"Model downloaded to {local_path}")


def main():
    parser = argparse.ArgumentParser(description="Download model for serving")
    parser.add_argument("--source", required=True, help="S3 URI or HuggingFace repo")
    parser.add_argument("--output", default="./models/vlm_servable", help="Local output path")
    parser.add_argument("--type", choices=["s3", "huggingface"], default="s3")
    
    args = parser.parse_args()
    
    if args.type == "s3":
        download_from_s3(args.source, args.output)
    else:
        download_from_huggingface(args.source, args.output)


if __name__ == "__main__":
    main()
