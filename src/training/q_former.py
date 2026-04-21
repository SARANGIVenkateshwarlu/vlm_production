"""
Q-Former (Query Transformer) implementation for vision-language alignment.
Production-ready version with checkpointing and logging support.
"""

from typing import Literal
import torch
import torch.nn as nn
import copy
import os
import json
from transformers import DistilBertConfig, DistilBertModel


def create_attention_mask(
    B,  # batch size
    I,  # image tokens size
    text_presence_mask,  # pad token mask
    mode: Literal["uni_modal", "multi_modal", "multi_modal_causal"],
):
    """Create attention mask for different Q-Former modes."""
    T = text_presence_mask.size(1)  # text token size
    device = text_presence_mask.device
    mask = torch.zeros(B, T + I, T + I, device=device, dtype=torch.bool)
    
    img_self = torch.ones(B, I, I, device=device, dtype=torch.bool)
    text_self = torch.ones(B, T, T, device=device, dtype=torch.bool)
    
    if mode == "multi_modal_causal":
        text_self = torch.tril(text_self)
    
    multimodal_cross_fn = torch.zeros if mode == "uni_modal" else torch.ones
    
    img_cross = multimodal_cross_fn(B, T, I, device=device, dtype=torch.bool)
    text_cross = multimodal_cross_fn(B, I, T, device=device, dtype=torch.bool)
    
    mask[:, :T, :T] = text_self
    mask[:, -I:, -I:] = img_self
    mask[:, :T, -I:] = img_cross
    mask[:, -I:, :T] = text_cross
    
    presence_mask = torch.cat([
        text_presence_mask,
        torch.ones(B, I, dtype=torch.bool, device=device)
    ], dim=1)
    presence_mask = presence_mask.unsqueeze(2) & presence_mask.unsqueeze(1)
    mask = mask & presence_mask
    
    return mask.unsqueeze(1)


class CrossAttentionBlock(nn.Module):
    """Cross-attention block for Q-Former."""
    
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.ffn_layernorm = nn.LayerNorm(hidden_size)
    
    def forward(self, queries, context, attn_mask=None):
        # Cross attention
        attn_output, _ = self.cross_attn(
            queries, context, context, attn_mask=attn_mask
        )
        queries = self.layernorm(queries + attn_output)
        
        # FFN
        ffn_output = self.ffn(queries)
        queries = self.ffn_layernorm(queries + ffn_output)
        
        return queries


class QFormer(nn.Module):
    """
    Q-Former: Query Transformer for vision-language alignment.
    Compresses image features into a fixed number of query tokens.
    """
    
    def __init__(
        self,
        num_query_tokens=32,
        hidden_size=768,
        num_cross_attention_heads=12,
        num_cross_attention_layers=2,
        dropout=0.1,
        text_encoder_name="distilbert-base-uncased",
    ):
        super().__init__()
        
        self.num_query_tokens = num_query_tokens
        self.hidden_size = hidden_size
        
        # Learnable query embeddings
        self.query_embeddings = nn.Parameter(
            torch.randn(1, num_query_tokens, hidden_size)
        )
        
        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossAttentionBlock(hidden_size, num_cross_attention_heads)
            for _ in range(num_cross_attention_layers)
        ])
        
        # Self-attention layers for query interaction
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_cross_attention_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.self_attention = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Text encoder for contrastive learning
        self.text_encoder = DistilBertModel.from_pretrained(text_encoder_name)
        
        # Projection layers for contrastive learning
        self.vision_proj = nn.Linear(hidden_size, hidden_size)
        self.text_proj = nn.Linear(hidden_size, hidden_size)
        
        self.logit_scale = nn.Parameter(torch.ones([]) * 0.07)
    
    def forward_vision(self, image_features):
        """Process image features through Q-Former."""
        B = image_features.size(0)
        queries = self.query_embeddings.expand(B, -1, -1)
        
        # Cross-attention with image features
        for cross_attn_layer in self.cross_attention_layers:
            queries = cross_attn_layer(queries, image_features)
        
        # Self-attention for query interaction
        queries = self.self_attention(queries)
        
        # Project
        vision_embeds = self.vision_proj(queries)
        vision_embeds = vision_embeds / vision_embeds.norm(dim=-1, keepdim=True)
        
        return vision_embeds
    
    def forward_text(self, input_ids, attention_mask):
        """Encode text using DistilBERT."""
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = text_outputs.last_hidden_state[:, 0]  # CLS token
        text_embeds = self.text_proj(text_embeds)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        return text_embeds
    
    def forward(self, image_features, input_ids=None, attention_mask=None):
        """Forward pass for contrastive learning."""
        vision_embeds = self.forward_vision(image_features)
        
        if input_ids is not None:
            text_embeds = self.forward_text(input_ids, attention_mask)
            return vision_embeds, text_embeds
        
        return vision_embeds
    
    def contrastive_loss(self, vision_embeds, text_embeds):
        """Compute contrastive loss (CLIP-style)."""
        # Average pool query tokens
        vision_embeds = vision_embeds.mean(dim=1)
        vision_embeds = vision_embeds / vision_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        
        # Cosine similarity
        logit_scale = self.logit_scale.exp()
        logits_per_image = logit_scale * vision_embeds @ text_embeds.t()
        logits_per_text = logits_per_image.t()
        
        # Symmetric loss
        B = vision_embeds.size(0)
        labels = torch.arange(B, device=vision_embeds.device)
        
        loss_i2t = nn.functional.cross_entropy(logits_per_image, labels)
        loss_t2i = nn.functional.cross_entropy(logits_per_text, labels)
        loss = (loss_i2t + loss_t2i) / 2
        
        return loss
    
    def get_grouped_params(self):
        """Get parameters grouped for optimizer (different learning rates)."""
        return {
            "default": [p for n, p in self.named_parameters() 
                       if "cross_attention" in n and "query_embeddings" not in n],
            "cross_blocks": [p for n, p in self.named_parameters() if "cross_attention" in n],
            "query_embeddings": [self.query_embeddings],
        }
    
    def save_pretrained(self, save_directory):
        """Save model weights and config."""
        os.makedirs(save_directory, exist_ok=True)
        
        # Save state dict
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        
        # Save config
        config = {
            "num_query_tokens": self.num_query_tokens,
            "hidden_size": self.hidden_size,
            "num_cross_attention_heads": 12,
            "num_cross_attention_layers": 2,
        }
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, load_directory):
        """Load model from directory."""
        with open(os.path.join(load_directory, "config.json"), "r") as f:
            config = json.load(f)
        
        model = cls(**config)
        state_dict = torch.load(
            os.path.join(load_directory, "pytorch_model.bin"),
            map_location="cpu"
        )
        model.load_state_dict(state_dict)
        return model
