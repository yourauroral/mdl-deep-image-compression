"""
Fused RMSNorm Triton Kernel 单元测试 — forward + backward 数值精度验证。

对比 Triton fused kernel 与 PyTorch 手动实现的 RMSNorm，
验证前向输出和反向梯度在多种 shape/dtype 下的 allclose。

参考:
  [1] Zhang & Sennrich, "Root Mean Square Layer Normalization,"
      NeurIPS 2019, arXiv:1910.07467.
"""

import pytest
import torch

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

from mdlic.ops.fused_rms_norm import fused_rms_norm


# ── PyTorch 参考实现 ────────────────────────────────────────────
def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    """
    PyTorch RMSNorm 参考实现。
    RMSNorm(x) = w * x / sqrt(mean(x²) + eps)  [1]
    """
    x_fp32 = x.float()
    rms = x_fp32.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (weight.float() * (x_fp32 / rms)).to(x.dtype)


# ── 测试参数 ────────────────────────────────────────────────────
# (M, N) 组合覆盖: 小尺寸、典型模型维度、非 2 的幂
SHAPES = [
    (1, 32),        # 单行，最小 case
    (4, 64),        # 小 batch
    (16, 128),      # d_model=128（CIFAR baseline）
    (64, 256),      # 中等规模
    (8, 384),       # d_ff=384（SwiGLU hidden）
    (32, 512),      # d_model=512
    (2, 100),       # 非 2 的幂
]

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# 容差: fp16/bf16 需要更宽松的容差
TOLERANCES = {
    torch.float32:  {"atol": 1e-5, "rtol": 1e-5},
    torch.float16:  {"atol": 1e-2, "rtol": 1e-2},
    torch.bfloat16: {"atol": 2e-2, "rtol": 2e-2},
}


@pytest.mark.parametrize("M, N", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES,
                         ids=["fp32", "fp16", "bf16"])
class TestFusedRMSNorm:
    """Fused RMSNorm vs PyTorch 参考实现"""

    def test_forward(self, M, N, dtype):
        """前向输出 allclose"""
        torch.manual_seed(42)
        x = torch.randn(M, N, device="cuda", dtype=dtype)
        w = torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1  # 正权重

        out_fused = fused_rms_norm(x, w)
        out_ref = rms_norm_ref(x, w)

        tol = TOLERANCES[dtype]
        torch.testing.assert_close(out_fused, out_ref, **tol)

    def test_backward(self, M, N, dtype):
        torch.manual_seed(42)
        x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        weight = (torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1).requires_grad_()
        inputs = (x, weight)
        actual = torch.autograd.grad(fused_rms_norm(*inputs).sum(), inputs)
        expected = torch.autograd.grad(rms_norm_ref(*inputs).sum(), inputs)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, **TOLERANCES[dtype])

    def test_3d_input(self, M, N, dtype):
        """3D 输入 (B, T, N) — 验证 reshape 逻辑正确"""
        if M < 4:
            pytest.skip("M 太小无法 reshape 为 3D")
        torch.manual_seed(42)
        B = 2
        T = M // 2
        x = torch.randn(B, T, N, device="cuda", dtype=dtype)
        w = torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1

        out_fused = fused_rms_norm(x, w)
        out_ref = rms_norm_ref(x, w)

        tol = TOLERANCES[dtype]
        torch.testing.assert_close(out_fused, out_ref, **tol)
