"""
Fused Add+RMSNorm Triton Kernel 单元测试 — forward + backward 数值精度验证。

对比 Triton fused kernel (y = residual + RMSNorm(sublayer_out))
与 PyTorch 分步实现 (residual + weight * sublayer / RMS(sublayer))。

用于 OLMo 2 post-norm 路径: x = x + RMSNorm(sublayer(x))。

参考:
  [1] Zhang & Sennrich, "Root Mean Square Layer Normalization,"
      NeurIPS 2019, arXiv:1910.07467.
  [2] OLMo 2 Tech Report, arXiv:2501.00656, 2025, Section 3.1.
"""

import pytest
import torch

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

from mdlic.ops.fused_add_rms_norm import fused_add_rms_norm


# ── PyTorch 参考实现 ────────────────────────────────────────────
def add_rms_norm_ref(residual, sublayer_out, weight, eps=1e-10):
    """
    PyTorch 分步参考实现: y = residual + RMSNorm(sublayer_out)

    RMSNorm(s) = w * s / sqrt(mean(s²) + eps)  [1]
    OLMo 2 post-norm: x = x + RMSNorm(sublayer(x))  [2]
    """
    s_fp32 = sublayer_out.float()
    rms = s_fp32.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    normed = (weight.float() * (s_fp32 / rms)).to(sublayer_out.dtype)
    return residual + normed


# ── 测试参数 ────────────────────────────────────────────────────
SHAPES = [
    (1, 32),
    (4, 64),
    (16, 128),     # d_model=128（CIFAR baseline）
    (64, 256),
    (8, 384),      # d_ff=384
    (32, 512),
    (2, 100),      # 非 2 的幂
]

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

TOLERANCES = {
    torch.float32:  {"atol": 1e-5, "rtol": 1e-5},
    torch.float16:  {"atol": 1e-2, "rtol": 1e-2},
    torch.bfloat16: {"atol": 2e-2, "rtol": 2e-2},
}


@pytest.mark.parametrize("M, N", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES,
                         ids=["fp32", "fp16", "bf16"])
class TestFusedAddRMSNorm:
    """Fused Add+RMSNorm vs PyTorch 参考实现"""

    def test_forward(self, M, N, dtype):
        """前向输出 allclose"""
        torch.manual_seed(42)
        residual = torch.randn(M, N, device="cuda", dtype=dtype)
        sublayer = torch.randn(M, N, device="cuda", dtype=dtype)
        w = torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1

        out_fused = fused_add_rms_norm(residual, sublayer, w)
        out_ref = add_rms_norm_ref(residual, sublayer, w)

        tol = TOLERANCES[dtype]
        torch.testing.assert_close(out_fused, out_ref, **tol)

    def test_backward(self, M, N, dtype):
        torch.manual_seed(42)
        residual = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        sublayer = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
        weight = (torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1).requires_grad_()
        inputs = (residual, sublayer, weight)
        actual = torch.autograd.grad(fused_add_rms_norm(*inputs).sum(), inputs)
        expected = torch.autograd.grad(add_rms_norm_ref(*inputs).sum(), inputs)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, **TOLERANCES[dtype])

    def test_3d_input(self, M, N, dtype):
        """3D 输入 (B, T, N)"""
        if M < 4:
            pytest.skip("M 太小无法 reshape 为 3D")
        torch.manual_seed(42)
        B = 2
        T = M // 2
        residual = torch.randn(B, T, N, device="cuda", dtype=dtype)
        sublayer = torch.randn(B, T, N, device="cuda", dtype=dtype)
        w = torch.randn(N, device="cuda", dtype=dtype).abs() + 0.1

        out_fused = fused_add_rms_norm(residual, sublayer, w)
        out_ref = add_rms_norm_ref(residual, sublayer, w)

        tol = TOLERANCES[dtype]
        torch.testing.assert_close(out_fused, out_ref, **tol)


class TestFusedAddRMSNormEdgeCases:
    """边界情况测试"""

    def test_zero_sublayer(self):
        """sublayer 全零时，y = residual + 0 = residual"""
        torch.manual_seed(42)
        M, N = 8, 128
        residual = torch.randn(M, N, device="cuda")
        sublayer = torch.zeros(M, N, device="cuda")
        w = torch.ones(N, device="cuda")

        out = fused_add_rms_norm(residual, sublayer, w)
        # sublayer 全零: RMS(0) = sqrt(eps) → RMSNorm(0) ≈ 0
        # 所以 y ≈ residual
        torch.testing.assert_close(out, residual, atol=1e-3, rtol=1e-3)

    def test_residual_passthrough(self):
        """验证 d_residual = dy（梯度直接传递）"""
        M, N = 4, 64
        r = torch.randn(M, N, device="cuda", requires_grad=True)
        s = torch.randn(M, N, device="cuda", requires_grad=True)
        w = torch.ones(N, device="cuda", requires_grad=True)

        out = fused_add_rms_norm(r, s, w)
        # dy = ones
        out.sum().backward()

        # d_residual 应该全为 1（因为 dy = ones 且 d_residual = dy）
        expected_dr = torch.ones_like(r)
        torch.testing.assert_close(r.grad, expected_dr, atol=1e-5, rtol=1e-5)
