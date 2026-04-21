"""
VLM wrapper: Adapts a pretrained language model to understand visual inputs.
Uses LoRA for efficient fine-tuning.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType

from src.training.q_former import QFormer


class LM2VLM(nn.Module):
    """
    Vision Language Model that wraps a pretrained LLM with Q-Former visual input.
    Uses LoRA for parameter-efficient fine-tuning.
    """
    
    def __init__(
        self,
        model_name="HuggingFaceTB/SmolLM-135M-Instruct",
        qformer_model_path=None,
        pad_token_id=0,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        vision_hidden_size=768,
    ):
        super().__init__()
        
        # Load language model
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Apply LoRA
        if use_lora:
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            self.llm = get_peft_model(self.llm, lora_config)
            self.llm.print_trainable_parameters()
        
        # Load Q-Former
        if qformer_model_path:
            self.qformer = QFormer.from_pretrained(qformer_model_path)
        else:
            self.qformer = QFormer()
        
        # MLP Adapter to project Q-Former outputs to LLM embedding space
        llm_hidden_size = self.llm.config.hidden_size
        self.adapter = nn.Sequential(
            nn.Linear(vision_hidden_size, llm_hidden_size),
            nn.GELU(),
            nn.LayerNorm(llm_hidden_size),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )
        
        self.pad_token_id = pad_token_id
    
    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        """
        Forward pass for VLM training.
        
        Args:
            pixel_values: Image features from ViT [B, N, H]
            input_ids: Tokenized text [B, T]
            attention_mask: Attention mask [B, T]
            labels: Labels for language modeling [B, T]
        """
        batch_size = pixel_values.size(0)
        
        # Get visual embeddings from Q-Former
        vision_embeds = self.qformer.forward_vision(pixel_values)  # [B, num_queries, H]
        
        # Project to LLM space
        vision_embeds = self.adapter(vision_embeds)  # [B, num_queries, llm_hidden]
        
        # Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # [B, T, llm_hidden]
        
        # Concatenate vision and text embeddings
        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)  # [B, Q+T, llm_hidden]
        
        # Extend attention mask for vision tokens
        vision_attention = torch.ones(
            batch_size, vision_embeds.size(1),
            device=attention_mask.device,
            dtype=attention_mask.dtype
        )
        extended_attention_mask = torch.cat([vision_attention, attention_mask], dim=1)
        
        # Extend labels for vision tokens (use -100 to ignore)
        if labels is not None:
            vision_labels = torch.full(
                (batch_size, vision_embeds.size(1)),
                -100,
                device=labels.device,
                dtype=labels.dtype
            )
            extended_labels = torch.cat([vision_labels, labels], dim=1)
        else:
            extended_labels = None
        
        # Forward through LLM
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
            labels=extended_labels,
            return_dict=True,
        )
        
        return outputs
    
    @torch.no_grad()
    def generate(self, pixel_values, prompt, max_new_tokens=100, temperature=1.0, top_p=0.9):
        """Generate text given image and prompt."""
        self.eval()
        
        # Tokenize prompt
        prompt_tokens = self.tokenizer(prompt, return_tensors="pt").to(pixel_values.device)
        
        # Get embeddings
        vision_embeds = self.qformer.forward_vision(pixel_values)
        vision_embeds = self.adapter(vision_embeds)
        text_embeds = self.llm.get_input_embeddings()(prompt_tokens.input_ids)
        
        # Concatenate
        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)
        
        # Generate
        outputs = self.llm.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
        # Decode (skip the prompt tokens)
        generated_text = self.tokenizer.decode(
            outputs[0][prompt_tokens.input_ids.size(1):],
            skip_special_tokens=True
        )
        
        return generated_text
    
    def save_pretrained(self, save_directory):
        """Save the full VLM model."""
        import os
        import json
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Save LoRA adapters
        self.llm.save_pretrained(save_directory)
        self.tokenizer.save_pretrained(save_directory)
        
        # Save adapter
        torch.save(self.adapter.state_dict(), os.path.join(save_directory, "adapter.pt"))
        
        # Save config
        config = {
            "model_name": self.llm.config.name_or_path if hasattr(self.llm.config, "name_or_path") else "unknown",
            "use_lora": True,
            "vision_hidden_size": 768,
        }
        with open(os.path.join(save_directory, "vlm_config.json"), "w") as f:
            json.dump(config, f, indent=2)
    
    def merge_and_unload(self):
        """Merge LoRA weights for inference optimization."""
        if hasattr(self.llm, "merge_and_unload"):
            self.llm = self.llm.merge_and_unload()
        return self
