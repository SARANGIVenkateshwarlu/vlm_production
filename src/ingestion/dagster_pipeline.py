"""
Dagster pipeline definition for VLM data ingestion orchestration.
"""

from dagster import (
    asset,
    Definitions,
    OpExecutionContext,
    MetadataValue,
    file_relative_path,
    AssetExecutionContext,
)
from dagster_aws.s3 import S3Resource
import pandas as pd
import json

from src.ingestion.ingest import DataIngestionPipeline, IngestionConfig


@asset
def raw_dataset(context: AssetExecutionContext, s3: S3Resource) -> str:
    """
    Asset representing the raw dataset from S3.
    """
    config = {
        "bucket": "vlm-training-data",
        "prefix": "raw/conceptual-captions/",
    }
    
    context.log.info(f"Fetching raw dataset from s3://{config['bucket']}/{config['prefix']}")
    
    # Return S3 path as string
    raw_path = f"s3://{config['bucket']}/{config['prefix']}"
    
    context.add_output_metadata({
        "s3_path": MetadataValue.text(raw_path),
        "description": MetadataValue.text("Raw conceptual captions dataset"),
    })
    
    return raw_path


@asset
def processed_dataset(context: AssetExecutionContext, raw_dataset: str) -> str:
    """
    Asset representing the preprocessed dataset ready for training.
    """
    context.log.info(f"Processing dataset from {raw_dataset}")
    
    ingestion_config = IngestionConfig(
        source_path=raw_dataset,
        output_path="s3://vlm-training-data/processed/",
        source_type="s3",
        use_ray=True,
        num_workers=4,
        max_samples=100000,  # Configurable
    )
    
    pipeline = DataIngestionPipeline(ingestion_config)
    output_path = pipeline.run()
    
    context.add_output_metadata({
        "output_path": MetadataValue.text(output_path),
        "description": MetadataValue.text("Preprocessed dataset with image-text pairs"),
    })
    
    return output_path


@asset
def train_val_split(context: AssetExecutionContext, processed_dataset: str) -> dict:
    """
    Asset representing train/validation split.
    """
    context.log.info(f"Splitting dataset from {processed_dataset}")
    
    # In production, this would read from S3 and split
    # For now, return metadata about the split
    split_info = {
        "train_path": f"{processed_dataset}/train",
        "val_path": f"{processed_dataset}/val",
        "train_ratio": 0.9,
        "val_ratio": 0.1,
    }
    
    context.add_output_metadata({
        "split_info": MetadataValue.json(split_info),
    })
    
    return split_info


@asset
 def training_job_config(context: AssetExecutionContext, train_val_split: dict) -> dict:
    """
    Asset representing the training job configuration.
    """
    config = {
        "train_data": train_val_split["train_path"],
        "val_data": train_val_split["val_path"],
        "model_name": "HuggingFaceTB/SmolLM-135M-Instruct",
        "batch_size": 8,
        "epochs": 5,
        "learning_rate": 5e-4,
        "use_lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "mixed_precision": "bf16",
    }
    
    context.add_output_metadata({
        "config": MetadataValue.json(config),
    })
    
    return config


# Define Dagster definitions
defs = Definitions(
    assets=[raw_dataset, processed_dataset, train_val_split, training_job_config],
    resources={
        "s3": S3Resource(
            region_name="us-east-1",
            # In production, use environment variables or secrets manager
            # aws_access_key_id=EnvVar("AWS_ACCESS_KEY_ID"),
            # aws_secret_access_key=EnvVar("AWS_SECRET_ACCESS_KEY"),
        ),
    },
)
