"""
Data Ingestion Pipeline for VLM Training
Supports S3, local files, and streaming sources.
Uses Ray for scalable preprocessing and Dagster for orchestration.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass
from datetime import datetime

import boto3
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset, Dataset
import ray
from ray.data import read_parquet, read_images, Dataset as RayDataset

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class IngestionConfig:
    """Configuration for data ingestion pipeline."""
    source_path: str  # S3 URI or local path
    output_path: str  # S3 URI or local path
    source_type: str = "s3"  # s3, local, hf
    dataset_name: Optional[str] = None  # HuggingFace dataset name
    image_column: str = "image_url"
    caption_column: str = "caption"
    batch_size: int = 1000
    num_workers: int = 4
    image_size: int = 224
    max_samples: Optional[int] = None
    format: str = "parquet"  # parquet, json, csv
    aws_region: str = "us-east-1"
    use_ray: bool = True


class S3DataConnector:
    """Handles S3 data operations for VLM datasets."""
    
    def __init__(self, region_name: str = "us-east-1"):
        self.s3_client = boto3.client("s3", region_name=region_name)
        self.s3_resource = boto3.resource("s3", region_name=region_name)
        logger.info(f"Initialized S3 connector for region: {region_name}")
    
    def download_file(self, bucket: str, key: str, local_path: str) -> str:
        """Download a file from S3."""
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        self.s3_client.download_file(bucket, key, local_path)
        logger.info(f"Downloaded s3://{bucket}/{key} to {local_path}")
        return local_path
    
    def upload_file(self, local_path: str, bucket: str, key: str) -> str:
        """Upload a file to S3."""
        self.s3_client.upload_file(local_path, bucket, key)
        logger.info(f"Uploaded {local_path} to s3://{bucket}/{key}")
        return f"s3://{bucket}/{key}"
    
    def list_objects(self, bucket: str, prefix: str = "") -> List[Dict[str, Any]]:
        """List objects in an S3 bucket with given prefix."""
        paginator = self.s3_client.get_paginator("list_objects_v2")
        objects = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            objects.extend(page.get("Contents", []))
        return objects
    
    def read_parquet(self, bucket: str, prefix: str) -> pd.DataFrame:
        """Read parquet files from S3 into a pandas DataFrame."""
        objects = self.list_objects(bucket, prefix)
        parquet_keys = [obj["Key"] for obj in objects if obj["Key"].endswith(".parquet")]
        
        dfs = []
        for key in parquet_keys:
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            df = pd.read_parquet(response["Body"])
            dfs.append(df)
        
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


class DataIngestionPipeline:
    """
    Production data ingestion pipeline for VLM training.
    Supports multimodal datasets with images and text.
    """
    
    def __init__(self, config: IngestionConfig):
        self.config = config
        self.s3_connector = S3DataConnector(region_name=config.aws_region)
        if config.use_ray:
            if not ray.is_initialized():
                ray.init(ignore_reinit_error=True)
                logger.info("Ray initialized for distributed processing")
    
    def ingest_from_huggingface(self, dataset_name: str, split: str = "train", 
                                streaming: bool = True) -> Dataset:
        """Ingest dataset from HuggingFace Hub."""
        logger.info(f"Loading dataset {dataset_name} (split={split})")
        dataset = load_dataset(dataset_name, split=split, streaming=streaming)
        if self.config.max_samples:
            dataset = dataset.take(self.config.max_samples)
        logger.info("Dataset loaded from HuggingFace")
        return dataset
    
    def ingest_from_s3(self, bucket: str, prefix: str) -> pd.DataFrame:
        """Ingest data from S3 bucket."""
        logger.info(f"Reading data from s3://{bucket}/{prefix}")
        df = self.s3_connector.read_parquet(bucket, prefix)
        if self.config.max_samples:
            df = df.head(self.config.max_samples)
        logger.info(f"Loaded {len(df)} samples from S3")
        return df
    
    def ingest_from_local(self, path: str) -> pd.DataFrame:
        """Ingest data from local filesystem."""
        path = Path(path)
        logger.info(f"Reading data from {path}")
        
        if path.is_file():
            if path.suffix == ".parquet":
                df = pd.read_parquet(path)
            elif path.suffix == ".json":
                df = pd.read_json(path)
            elif path.suffix == ".csv":
                df = pd.read_csv(path)
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}")
        elif path.is_dir():
            # Read all parquet files in directory
            files = list(path.glob("*.parquet"))
            dfs = [pd.read_parquet(f) for f in files]
            df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        else:
            raise FileNotFoundError(f"Path not found: {path}")
        
        if self.config.max_samples:
            df = df.head(self.config.max_samples)
        logger.info(f"Loaded {len(df)} samples from local path")
        return df
    
    def preprocess_with_ray(self, df: pd.DataFrame) -> RayDataset:
        """Preprocess data using Ray for scalability."""
        logger.info("Starting Ray preprocessing")
        
        # Convert to Ray dataset
        ds = ray.data.from_pandas(df)
        
        # Define preprocessing function
        def preprocess_batch(batch: pd.DataFrame) -> pd.DataFrame:
            """Clean and validate batch data."""
            # Remove rows with missing images or captions
            batch = batch.dropna(subset=[self.config.caption_column])
            # Clean captions
            batch[self.config.caption_column] = batch[self.config.caption_column].astype(str).str.strip()
            batch = batch[batch[self.config.caption_column].str.len() > 0]
            return batch
        
        ds = ds.map_batches(preprocess_batch, batch_format="pandas")
        logger.info("Ray preprocessing complete")
        return ds
    
    def save_to_s3(self, df: pd.DataFrame, bucket: str, key: str):
        """Save processed data to S3 as parquet."""
        # Save to temporary local file first
        temp_path = "/tmp/processed_data.parquet"
        df.to_parquet(temp_path, index=False)
        self.s3_connector.upload_file(temp_path, bucket, key)
        os.remove(temp_path)
    
    def save_to_local(self, df: pd.DataFrame, path: str):
        """Save processed data to local filesystem."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            df.to_parquet(path, index=False)
        elif path.suffix == ".json":
            df.to_json(path, orient="records", lines=True)
        elif path.suffix == ".csv":
            df.to_csv(path, index=False)
        logger.info(f"Saved processed data to {path}")
    
    def run(self) -> str:
        """Execute full ingestion pipeline."""
        logger.info("Starting data ingestion pipeline")
        start_time = datetime.now()
        
        # Ingest based on source type
        if self.config.source_type == "hf":
            dataset = self.ingest_from_huggingface(self.config.dataset_name or "conceptual_captions")
            df = dataset.to_pandas() if hasattr(dataset, "to_pandas") else pd.DataFrame(dataset)
        elif self.config.source_type == "s3":
            # Parse S3 URI
            s3_path = self.config.source_path.replace("s3://", "")
            bucket, prefix = s3_path.split("/", 1)
            df = self.ingest_from_s3(bucket, prefix)
        else:
            df = self.ingest_from_local(self.config.source_path)
        
        logger.info(f"Ingested {len(df)} raw samples")
        
        # Preprocess
        if self.config.use_ray:
            ds = self.preprocess_with_ray(df)
            df = ds.to_pandas()
        
        logger.info(f"After preprocessing: {len(df)} samples")
        
        # Save to output
        if self.config.output_path.startswith("s3://"):
            s3_path = self.config.output_path.replace("s3://", "")
            bucket, prefix = s3_path.split("/", 1)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            key = f"{prefix}/processed_{timestamp}.parquet"
            self.save_to_s3(df, bucket, key)
            output_uri = f"s3://{bucket}/{key}"
        else:
            self.save_to_local(df, self.config.output_path)
            output_uri = self.config.output_path
        
        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info(f"Pipeline completed in {elapsed:.2f}s. Output: {output_uri}")
        
        return output_uri


def main():
    """CLI entry point for data ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="VLM Data Ingestion Pipeline")
    parser.add_argument("--source", required=True, help="Source path (S3 URI or local path)")
    parser.add_argument("--output", required=True, help="Output path (S3 URI or local path)")
    parser.add_argument("--source-type", default="s3", choices=["s3", "local", "hf"])
    parser.add_argument("--dataset-name", help="HuggingFace dataset name")
    parser.add_argument("--max-samples", type=int, help="Maximum samples to ingest")
    parser.add_argument("--use-ray", action="store_true", default=True)
    parser.add_argument("--workers", type=int, default=4)
    
    args = parser.parse_args()
    
    config = IngestionConfig(
        source_path=args.source,
        output_path=args.output,
        source_type=args.source_type,
        dataset_name=args.dataset_name,
        max_samples=args.max_samples,
        use_ray=args.use_ray,
        num_workers=args.workers,
    )
    
    pipeline = DataIngestionPipeline(config)
    output_uri = pipeline.run()
    print(f"Output saved to: {output_uri}")


if __name__ == "__main__":
    main()
