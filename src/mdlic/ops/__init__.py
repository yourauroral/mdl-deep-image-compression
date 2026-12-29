"""Optional kernels. Each missing implementation falls back independently."""

try:
    from .flash_attn import BLOCK_MACRO as ATTENTION_ALIGNMENT, triton_attention
except ImportError:
    ATTENTION_ALIGNMENT = 1
    triton_attention = None

try:
    from .fused_ce_zloss import fused_cross_entropy_zloss
except ImportError:
    fused_cross_entropy_zloss = None

try:
    from .fused_rms_norm import FusedRMSNorm, fused_rms_norm
except ImportError:
    FusedRMSNorm = None
    fused_rms_norm = None

try:
    from .fused_swiglu import fused_swiglu
except ImportError:
    fused_swiglu = None

try:
    from .fused_rope import fused_apply_rotary_emb
except ImportError:
    fused_apply_rotary_emb = None

try:
    from .fused_add_rms_norm import fused_add_rms_norm
except ImportError:
    fused_add_rms_norm = None

try:
    from .fused_attn_rope import fused_attn_rope, rope_then_flash_attn
except ImportError:
    fused_attn_rope = None
    rope_then_flash_attn = None

# fused_linear_ce 是反面案例（V=256 下 roofline 证伪），不在训练栈使用，
# 仅供 scripts/profile_kernels.py 与论文 §3.2 复现使用。详见 fused_linear_ce.py 顶部说明。
try:
    from .fused_linear_ce import fused_linear_cross_entropy
except ImportError:
    fused_linear_cross_entropy = None
