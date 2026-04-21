"""
Unit tests for Q-Former module.
"""

import pytest
import torch

from src.training.q_former import QFormer, CrossAttentionBlock, create_attention_mask


class TestCrossAttentionBlock:
    def test_forward(self):
        block = CrossAttentionBlock(hidden_size=768, num_heads=12)
        queries = torch.randn(2, 32, 768)
        context = torch.randn(2, 197, 768)
        output = block(queries, context)
        assert output.shape == (2, 32, 768)


class TestQFormer:
    def test_init(self):
        model = QFormer(num_query_tokens=32, hidden_size=768)
        assert model.query_embeddings.shape == (1, 32, 768)
    
    def test_forward_vision(self):
        model = QFormer(num_query_tokens=32, hidden_size=768)
        image_features = torch.randn(2, 197, 768)
        vision_embeds = model.forward_vision(image_features)
        assert vision_embeds.shape == (2, 32, 768)
    
    def test_forward_text(self):
        model = QFormer(num_query_tokens=32, hidden_size=768)
        input_ids = torch.randint(0, 1000, (2, 10))
        attention_mask = torch.ones(2, 10)
        text_embeds = model.forward_text(input_ids, attention_mask)
        assert text_embeds.shape == (2, 768)
    
    def test_contrastive_loss(self):
        model = QFormer(num_query_tokens=32, hidden_size=768)
        vision_embeds = torch.randn(2, 32, 768)
        text_embeds = torch.randn(2, 768)
        loss = model.contrastive_loss(vision_embeds, text_embeds)
        assert loss.item() > 0


class TestAttentionMask:
    def test_uni_modal(self):
        mask = create_attention_mask(2, 32, torch.ones(2, 10), "uni_modal")
        assert mask.shape == (2, 1, 42, 42)
    
    def test_multi_modal(self):
        mask = create_attention_mask(2, 32, torch.ones(2, 10), "multi_modal")
        assert mask.shape == (2, 1, 42, 42)
