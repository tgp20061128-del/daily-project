import torch
from notebooks.day44_transformer import (scaled_dot_product_attention, MultiHeadAttention,
    sinusoidal_positional_encoding, MiniGPT, train_and_generate)

def test_attention_weights_sum_to_one():
    Q = K = V = torch.randn(2, 5, 8)
    out, attn = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 5, 8)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 5), atol=1e-5)

def test_causal_mask_blocks_future():
    x = torch.randn(1, 4, 16)
    mha = MultiHeadAttention(16, 4)
    mask = torch.tril(torch.ones(4, 4)).view(1, 1, 4, 4)
    _, attn = mha(x, mask)
    assert attn[0, 0, 0, 1:].abs().max() == 0  # 第一个词看不到后面

def test_positional_encoding_shape_and_uniqueness():
    pe = sinusoidal_positional_encoding(10, 16)
    assert pe.shape == (10, 16)
    assert not torch.allclose(pe[0], pe[1])

def test_minigpt_forward_and_generate():
    m = MiniGPT(vocab=20)
    logits, loss = m(torch.randint(20, (2, 8)), torch.randint(20, (2, 8)))
    assert logits.shape == (2, 8, 20) and loss.item() > 0
    assert m.generate(torch.tensor([[1, 2]]), 5).shape == (1, 7)

def test_training_loss_drops_and_text_coherent():
    _, (l0, l1), out = train_and_generate(steps=400)
    assert l1 < l0 * 0.3
    assert "attention" in out or "word" in out
