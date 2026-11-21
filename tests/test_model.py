import torch
import pytest
from nexus_core.model.config import ModelConfig
from nexus_core.model.transformer import NexusGPT

def test_forward_shape_and_loss():
    cfg = ModelConfig(vocab_size=64, max_seq_len=16, d_model=32, n_heads=4, n_layers=2)
    model = NexusGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss = model(x, y)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

def test_rejects_long_sequence():
    cfg = ModelConfig(vocab_size=32, max_seq_len=8, d_model=16, n_heads=2, n_layers=1)
    model = NexusGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 9))
    with pytest.raises(ValueError):
        model(x)
