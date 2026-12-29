"""pytest 全局配置。

WSL 等纯 CPU 环境没有 triton，但 fused kernel 测试文件顶层
`import triton` 会让 pytest collect 阶段直接 ImportError，整个 pytest 退出
非零。collect_ignore_glob 在 collect 之前判定是否跳过文件，比写在每个
测试文件里的 try-import 守卫更干净。
"""

from fnmatch import fnmatch
from pathlib import Path
import sys

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

KERNEL_TESTS = ["test_flash_attn.py", "test_fused_*.py"]
try:
    import triton  # noqa: F401
except ImportError:
    collect_ignore_glob = KERNEL_TESTS


SLOW_TEST_FILES = {
    "test_flash_attn.py",
    "test_fused_attn_rope.py",
    "test_fused_linear_ce.py",
}


def pytest_collection_modifyitems(config, items):
    """Attach coarse resource markers for quick local / AutoDL selections."""
    for item in items:
        filename = item.path.name
        if any(fnmatch(filename, pattern) for pattern in KERNEL_TESTS):
            item.add_marker("cuda")
            if not torch.cuda.is_available():
                item.add_marker(pytest.mark.skip(reason="Triton kernel requires CUDA"))
        elif item.get_closest_marker("cuda") is None:
            item.add_marker("cpu")
        if filename in SLOW_TEST_FILES:
            item.add_marker("slow")
