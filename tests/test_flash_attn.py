import pytest
import torch

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

from mdlic.ops.flash_attn import TritonAttention


@pytest.mark.parametrize(
    "batch, heads, seq_len, head_dim, causal",
    [
        (2, 4, 1024, 64, True),    # 因果，中等规模
        (2, 4, 1024, 64, False),   # 非因果
        (1, 2, 128, 32, True),     # 小尺寸，快速验证
        (2, 8, 2048, 64, True),    # 较大规模（可能耗时）
        (1, 2, 192, 32, True),     # 非 block 对齐（192 = 64*3，对齐）
        (1, 4, 320, 64, True),     # 非 128 对齐但 64 对齐
        (4, 8, 2048, 64, True),
        (4, 8, 2048, 64, False),
    ],
    ids=["causal_medium", "non_causal", "causal_small", "causal_large",
         "causal_192", "causal_320", "causal_batch4", "non_causal_batch4"]
)
def test_flash_attn(batch, heads, seq_len, head_dim, causal):
    """测试 Flash Attention 前向和反向与标准实现的等价性"""
    shape = (batch, heads, seq_len, head_dim)
    q, k, v = [
        torch.empty(shape, dtype=torch.float16, device="cuda").normal_(0, 0.5).requires_grad_()
        for _ in range(3)
    ]
    scale = head_dim ** -0.5
    grad = torch.randn_like(q)
    scores = (q @ k.transpose(2, 3)) * scale
    if causal:
        mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device).triu(1)
        scores.masked_fill_(mask, float("-inf"))
    reference = torch.softmax(scores.float(), dim=-1).to(q.dtype) @ v
    reference_grads = torch.autograd.grad(reference, (q, k, v), grad)

    actual = TritonAttention.apply(q, k, v, causal, scale).to(q.dtype)
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
    torch.testing.assert_close(actual, reference, atol=1e-2, rtol=0)
    for got, expected in zip(actual_grads, reference_grads):
        torch.testing.assert_close(got, expected, atol=1e-2, rtol=0)
