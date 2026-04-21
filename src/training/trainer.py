"""
Production training script for VLM with SageMaker and Lightning support.
Supports distributed training, checkpointing, and experiment tracking.
"""

import os
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Optional imports for production features
try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
    from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
    LIGHTNING_AVAILABLE = True
except ImportError:
    LIGHTNING_AVAILABLE = False

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from accelerate import Accelerator
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False

from src.training.q_former import QFormer
from src.training.lm_to_vlm import LM2VLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Configuration for VLM training."""
    
    def __init__(self, **kwargs):
        # Model
        self.model_name = kwargs.get("model_name", "HuggingFaceTB/SmolLM-135M-Instruct")
        self.qformer_path = kwargs.get("qformer_path", None)
        self.use_lora = kwargs.get("use_lora", True)
        self.lora_r = kwargs.get("lora_r", 16)
        self.lora_alpha = kwargs.get("lora_alpha", 32)
        
        # Training
        self.batch_size = kwargs.get("batch_size", 8)
        self.epochs = kwargs.get("epochs", 5)
        self.learning_rate = kwargs.get("learning_rate", 5e-4)
        self.lr_slow = kwargs.get("lr_slow", 1e-4)
        self.lr_fast = kwargs.get("lr_fast", 5e-4)
        self.weight_decay = kwargs.get("weight_decay", 0.01)
        self.warmup_steps = kwargs.get("warmup_steps", 500)
        self.max_grad_norm = kwargs.get("max_grad_norm", 1.0)
        self.gradient_accumulation_steps = kwargs.get("gradient_accumulation_steps", 4)
        
        # System
        self.mixed_precision = kwargs.get("mixed_precision", "bf16")
        self.num_workers = kwargs.get("num_workers", 4)
        self.device = kwargs.get("device", "auto")
        
        # Paths
        self.output_dir = kwargs.get("output_dir", "./checkpoints")
        self.logging_dir = kwargs.get("logging_dir", "./logs")
        
        # Checkpointing
        self.save_every_n_steps = kwargs.get("save_every_n_steps", 500)
        self.eval_every_n_steps = kwargs.get("eval_every_n_steps", 250)
        
        # Experiment tracking
        self.use_wandb = kwargs.get("use_wandb", True)
        self.wandb_project = kwargs.get("wandb_project", "vlm-training")
        self.wandb_run_name = kwargs.get("wandb_run_name", None)


class VLMTrainer:
    """
    Production trainer for Vision Language Models.
    Supports mixed precision, gradient accumulation, and distributed training.
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._setup_device()
        self.global_step = 0
        self.epoch = 0
        
        # Initialize accelerator if available
        if ACCELERATE_AVAILABLE:
            self.accelerator = Accelerator(
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                mixed_precision=config.mixed_precision,
            )
            self.device = self.accelerator.device
        
        # Initialize tracking
        self._setup_tracking()
    
    def _setup_device(self):
        """Setup compute device."""
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    
    def _setup_tracking(self):
        """Initialize experiment tracking."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.logging_dir, exist_ok=True)
        
        if self.config.use_wandb and WANDB_AVAILABLE:
            run_name = self.config.wandb_run_name or f"vlm-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            wandb.init(
                project=self.config.wandb_project,
                name=run_name,
                config=vars(self.config),
            )
            logger.info(f"W&B initialized: {run_name}")
    
    def create_optimizer(self, model):
        """Create optimizer with different learning rates for different components."""
        if isinstance(model, LM2VLM):
            qformer_params = model.qformer.get_grouped_params()
            optimizer = optim.AdamW([
                {"params": qformer_params["default"], "lr": self.config.lr_slow},
                {"params": qformer_params["cross_blocks"], "lr": self.config.lr_slow},
                {"params": qformer_params["query_embeddings"], "lr": self.config.lr_slow},
                {"params": model.adapter.parameters(), "lr": self.config.lr_fast},
                {"params": filter(lambda p: p.requires_grad, model.llm.parameters()), 
                 "lr": self.config.lr_fast},
            ], weight_decay=self.config.weight_decay)
        else:
            optimizer = optim.AdamW(
                model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        return optimizer
    
    def create_scheduler(self, optimizer, num_training_steps):
        """Create learning rate scheduler."""
        from transformers import get_cosine_schedule_with_warmup
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=num_training_steps,
        )
    
    def train_qformer(self, model, train_loader, val_loader=None):
        """Train Q-Former with contrastive learning."""
        logger.info("Starting Q-Former training")
        
        optimizer = self.create_optimizer(model)
        num_steps = len(train_loader) * self.config.epochs
        scheduler = self.create_scheduler(optimizer, num_steps)
        
        if ACCELERATE_AVAILABLE:
            model, optimizer, train_loader = self.accelerator.prepare(
                model, optimizer, train_loader
            )
        
        best_loss = float("inf")
        
        for epoch in range(self.config.epochs):
            model.train()
            epoch_losses = []
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs}")
            for batch in pbar:
                pixel_values = batch["pixel_values"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                
                # Forward pass
                vision_embeds, text_embeds = model(pixel_values, input_ids, attention_mask)
                loss = model.contrastive_loss(vision_embeds, text_embeds)
                
                # Backward pass
                if ACCELERATE_AVAILABLE:
                    self.accelerator.backward(loss)
                else:
                    loss.backward()
                
                # Gradient clipping
                if ACCELERATE_AVAILABLE:
                    self.accelerator.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                epoch_losses.append(loss.item())
                self.global_step += 1
                
                # Logging
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                
                if self.config.use_wandb and WANDB_AVAILABLE and self.global_step % 10 == 0:
                    wandb.log({
                        "train/loss": loss.item(),
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/epoch": epoch,
                        "train/step": self.global_step,
                    })
                
                # Save checkpoint
                if self.global_step % self.config.save_every_n_steps == 0:
                    self._save_checkpoint(model, optimizer, scheduler, is_best=False)
            
            avg_loss = np.mean(epoch_losses)
            logger.info(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}")
            
            # Validation
            if val_loader is not None:
                val_loss = self.evaluate_qformer(model, val_loader)
                if val_loss < best_loss:
                    best_loss = val_loss
                    self._save_checkpoint(model, optimizer, scheduler, is_best=True)
        
        return model
    
    def train_vlm(self, model, train_loader, val_loader=None):
        """Train full VLM (Q-Former + LLM)."""
        logger.info("Starting VLM training")
        
        optimizer = self.create_optimizer(model)
        num_steps = len(train_loader) * self.config.epochs
        scheduler = self.create_scheduler(optimizer, num_steps)
        
        if ACCELERATE_AVAILABLE:
            model, optimizer, train_loader = self.accelerator.prepare(
                model, optimizer, train_loader
            )
        
        best_loss = float("inf")
        
        for epoch in range(self.config.epochs):
            model.train()
            epoch_losses = []
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs}")
            for batch in pbar:
                pixel_values = batch["pixel_values"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                outputs = model(pixel_values, input_ids, attention_mask, labels)
                loss = outputs.loss
                
                # Normalize for gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps
                
                # Backward pass
                if ACCELERATE_AVAILABLE:
                    self.accelerator.backward(loss)
                else:
                    loss.backward()
                
                # Gradient clipping and optimization step
                if self.global_step % self.config.gradient_accumulation_steps == 0:
                    if ACCELERATE_AVAILABLE:
                        self.accelerator.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                
                epoch_losses.append(loss.item() * self.config.gradient_accumulation_steps)
                self.global_step += 1
                
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                
                if self.config.use_wandb and WANDB_AVAILABLE and self.global_step % 10 == 0:
                    wandb.log({
                        "train/loss": loss.item(),
                        "train/lr": scheduler.get_last_lr()[0],
                        "train/epoch": epoch,
                        "train/step": self.global_step,
                    })
                
                if self.global_step % self.config.save_every_n_steps == 0:
                    self._save_checkpoint(model, optimizer, scheduler, is_best=False)
            
            avg_loss = np.mean(epoch_losses)
            logger.info(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}")
            
            if val_loader is not None:
                val_loss = self.evaluate_vlm(model, val_loader)
                if val_loss < best_loss:
                    best_loss = val_loss
                    self._save_checkpoint(model, optimizer, scheduler, is_best=True)
        
        return model
    
    @torch.no_grad()
    def evaluate_qformer(self, model, val_loader):
        """Evaluate Q-Former."""
        model.eval()
        losses = []
        
        for batch in tqdm(val_loader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            
            vision_embeds, text_embeds = model(pixel_values, input_ids, attention_mask)
            loss = model.contrastive_loss(vision_embeds, text_embeds)
            losses.append(loss.item())
        
        avg_loss = np.mean(losses)
        logger.info(f"Validation Loss: {avg_loss:.4f}")
        
        if self.config.use_wandb and WANDB_AVAILABLE:
            wandb.log({"val/loss": avg_loss, "val/step": self.global_step})
        
        return avg_loss
    
    @torch.no_grad()
    def evaluate_vlm(self, model, val_loader):
        """Evaluate VLM."""
        model.eval()
        losses = []
        
        for batch in tqdm(val_loader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            outputs = model(pixel_values, input_ids, attention_mask, labels)
            losses.append(outputs.loss.item())
        
        avg_loss = np.mean(losses)
        logger.info(f"Validation Loss: {avg_loss:.4f}")
        
        if self.config.use_wandb and WANDB_AVAILABLE:
            wandb.log({"val/loss": avg_loss, "val/step": self.global_step})
        
        return avg_loss
    
    def _save_checkpoint(self, model, optimizer, scheduler, is_best=False):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config.output_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if is_best:
            save_path = checkpoint_dir / "best"
        else:
            save_path = checkpoint_dir / f"checkpoint-{self.global_step}"
        
        save_path.mkdir(parents=True, exist_ok=True)
        
        if isinstance(model, LM2VLM):
            model.save_pretrained(save_path)
        else:
            model.save_pretrained(save_path)
        
        # Save training state
        torch.save({
            "global_step": self.global_step,
            "epoch": self.epoch,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, save_path / "training_state.pt")
        
        logger.info(f"Checkpoint saved: {save_path}")
    
    def load_checkpoint(self, model, checkpoint_path):
        """Load model from checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        
        if (checkpoint_path / "training_state.pt").exists():
            state = torch.load(checkpoint_path / "training_state.pt")
            self.global_step = state["global_step"]
            self.epoch = state["epoch"]
            logger.info(f"Resumed from step {self.global_step}")
        
        return model


def train_with_lightning(config: TrainingConfig, train_loader, val_loader):
    """
    Train VLM using PyTorch Lightning for advanced features.
    """
    if not LIGHTNING_AVAILABLE:
        raise ImportError("PyTorch Lightning not installed. Install with: pip install pytorch-lightning")
    
    class VLMModule(pl.LightningModule):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = LM2VLM(
                model_name=config.model_name,
                use_lora=config.use_lora,
                lora_r=config.lora_r,
                lora_alpha=config.lora_alpha,
            )
            self.save_hyperparameters()
        
        def forward(self, pixel_values, input_ids, attention_mask, labels=None):
            return self.model(pixel_values, input_ids, attention_mask, labels)
        
        def training_step(self, batch, batch_idx):
            outputs = self(
                batch["pixel_values"],
                batch["input_ids"],
                batch["attention_mask"],
                batch["labels"],
            )
            loss = outputs.loss if hasattr(outputs, "loss") else outputs
            self.log("train_loss", loss, prog_bar=True)
            return loss
        
        def validation_step(self, batch, batch_idx):
            outputs = self(
                batch["pixel_values"],
                batch["input_ids"],
                batch["attention_mask"],
                batch["labels"],
            )
            loss = outputs.loss if hasattr(outputs, "loss") else outputs
            self.log("val_loss", loss, prog_bar=True)
            return loss
        
        def configure_optimizers(self):
            optimizer = optim.AdamW(self.parameters(), lr=self.config.learning_rate)
            return optimizer
    
    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.output_dir,
        filename="vlm-{epoch:02d}-{val_loss:.2f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
    )
    
    early_stop = EarlyStopping(monitor="val_loss", patience=3, mode="min")
    lr_monitor = LearningRateMonitor(logging_interval="step")
    
    # Logger
    logger_pl = WandbLogger(project=config.wandb_project) if config.use_wandb else TensorBoardLogger(config.logging_dir)
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=config.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices="auto",
        precision=config.mixed_precision,
        accumulate_grad_batches=config.gradient_accumulation_steps,
        callbacks=[checkpoint_callback, early_stop, lr_monitor],
        logger=logger_pl,
    )
    
    module = VLMModule(config)
    trainer.fit(module, train_loader, val_loader)
    
    return module.model
