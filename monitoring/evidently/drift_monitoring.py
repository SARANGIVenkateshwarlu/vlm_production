"""
Model Drift Monitoring with Evidently AI
Monitors data drift, prediction drift, and model performance degradation.
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TextOverviewPreset, RegressionPreset
from evidently.metrics import *

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VLMDriftMonitor:
    """
    Monitors VLM model for drift and performance degradation.
    Tracks: input image distribution, text output quality, latency patterns
    """
    
    def __init__(self, reference_data_path: Optional[str] = None):
        self.reference_data = None
        self.column_mapping = ColumnMapping()
        
        if reference_data_path and os.path.exists(reference_data_path):
            self.reference_data = pd.read_parquet(reference_data_path)
            logger.info(f"Loaded reference data: {len(self.reference_data)} samples")
    
    def create_reference_data(self, data: pd.DataFrame, save_path: str):
        """Create and save reference dataset for drift detection."""
        self.reference_data = data
        data.to_parquet(save_path)
        logger.info(f"Reference data saved to {save_path}")
    
    def analyze_data_drift(self, current_data: pd.DataFrame) -> Dict:
        """Analyze data drift between reference and current data."""
        if self.reference_data is None:
            raise ValueError("Reference data not set")
        
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )
        
        results = report.as_dict()
        
        drift_summary = {
            "timestamp": datetime.now().isoformat(),
            "drift_detected": results["metrics"][0]["result"]["dataset_drift"],
            "drift_share": results["metrics"][0]["result"]["drift_share"],
            "number_of_columns": results["metrics"][0]["result"]["number_of_columns"],
            "number_of_drifted_columns": results["metrics"][0]["result"]["number_of_drifted_columns"],
            "column_drifts": {},
        }
        
        for column_name, column_data in results["metrics"][0]["result"]["drift_by_columns"].items():
            drift_summary["column_drifts"][column_name] = {
                "drift_detected": column_data["drift_detected"],
                "drift_score": column_data["drift_score"],
            }
        
        return drift_summary
    
    def analyze_text_quality(self, texts: List[str]) -> Dict:
        """Analyze quality of generated text outputs."""
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "avg_length": np.mean([len(t.split()) for t in texts]),
            "avg_char_length": np.mean([len(t) for t in texts]),
            "empty_responses": sum(1 for t in texts if not t.strip()),
            "repetition_score": self._compute_repetition_score(texts),
        }
        
        # ROUGE-like simple metric
        if self.reference_data is not None and "generated_text" in self.reference_data.columns:
            ref_texts = self.reference_data["generated_text"].tolist()
            metrics["rouge_l"] = self._compute_rouge_l(texts, ref_texts)
        
        return metrics
    
    def analyze_latency_patterns(self, latencies: List[float]) -> Dict:
        """Analyze inference latency patterns for anomalies."""
        latencies = np.array(latencies)
        
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "mean_ms": float(np.mean(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "std_ms": float(np.std(latencies)),
            "anomaly_count": int(np.sum(latencies > np.percentile(latencies, 99))),
        }
        
        return metrics
    
    def generate_drift_report(self, current_data: pd.DataFrame, output_path: str):
        """Generate full HTML drift report."""
        report = Report(metrics=[DataDriftPreset(), TextOverviewPreset()])
        report.run(
            reference_data=self.reference_data,
            current_data=current_data,
            column_mapping=self.column_mapping,
        )
        report.save_html(output_path)
        logger.info(f"Drift report saved to {output_path}")
    
    @staticmethod
    def _compute_repetition_score(texts: List[str]) -> float:
        """Compute text repetition score (lower is better)."""
        scores = []
        for text in texts:
            words = text.split()
            if len(words) < 2:
                scores.append(0)
                continue
            unique_trigrams = set()
            total_trigrams = max(1, len(words) - 2)
            for i in range(len(words) - 2):
                unique_trigrams.add(tuple(words[i:i+3]))
            scores.append(len(unique_trigrams) / total_trigrams)
        return float(np.mean(scores))
    
    @staticmethod
    def _compute_rouge_l(hypotheses: List[str], references: List[str]) -> float:
        """Compute ROUGE-L score (simplified)."""
        scores = []
        for hyp, ref in zip(hypotheses, references):
            hyp_tokens = set(hyp.split())
            ref_tokens = set(ref.split())
            if not ref_tokens:
                continue
            lcs_len = len(hyp_tokens & ref_tokens)
            scores.append(lcs_len / len(ref_tokens))
        return float(np.mean(scores)) if scores else 0.0


def main():
    """CLI entry point for drift monitoring."""
    import argparse
    
    parser = argparse.ArgumentParser(description="VLM Drift Monitoring")
    parser.add_argument("--reference", required=True, help="Reference data path")
    parser.add_argument("--current", required=True, help="Current data path")
    parser.add_argument("--output", default="drift_report.html", help="Output report path")
    
    args = parser.parse_args()
    
    # Load data
    reference_data = pd.read_parquet(args.reference)
    current_data = pd.read_parquet(args.current)
    
    # Create monitor
    monitor = VLMDriftMonitor()
    monitor.create_reference_data(reference_data, args.reference)
    
    # Analyze drift
    drift_results = monitor.analyze_data_drift(current_data)
    print(json.dumps(drift_results, indent=2))
    
    # Generate report
    monitor.generate_drift_report(current_data, args.output)


if __name__ == "__main__":
    main()
