#!/usr/bin/env python3
"""
评测脚本 — 加载训练好的 checkpoint，计算 CIFAR test set bits/dim (bpd)，
并与传统方法（PNG/WebP）和学术 baseline 对比。

术语: 本仓库主指标为 **bpd (bits per dimension/sub-pixel)**，与 iGPT /
PixelCNN++ / Sparse Transformer 等基线原文口径一致；
真正的 bits-per-pixel = bpd × C（彩色图 C=3）。

功能:
  1. 单模型评测: --checkpoint best.pth
  2. SWA checkpoint 对比: --swa (同时评测 best.pth 和 swa.pth)
  3. 传统方法对比: --traditional (PNG/WebP lossless bpd)
  4. TTA hflip: --tta_hflip（诊断分数；当前 codec 未实现该协议）

输出 Markdown 格式的对比表格，可直接粘贴到论文中。

Usage:
    # 单模型评测（主表协议：单 checkpoint、无 TTA）
    python scripts/evaluate.py --config configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml \
        --checkpoint experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/best.pth \
        --per_image_stats

    # SWA vs best 对比 (v2 配置启用了 SWA last 31 ckpts, start ep170)
    python scripts/evaluate.py --config configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml \
        --checkpoint experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/best.pth --swa

参考:
  [1] Shannon, "A Mathematical Theory of Communication," 1948.
      bits/dim = -log₂ p(x) = CE / ln(2)
  [2] Salimans et al., "PixelCNN++," ICLR 2017 — CIFAR-10: 2.92 bits/dim
  [3] Parmar et al., "Image Transformer," ICML 2018 — CIFAR-10: 2.90 bits/dim
  [4] Chen et al., "PixelSNAIL," ICML 2018 — CIFAR-10: 2.85 bits/dim
"""

import os
import sys
import json
import argparse
import math
import torch
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
from contextlib import nullcontext

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from torch.amp import autocast
from torch.utils.data import DataLoader, Subset
from mdlic.eval_metrics import per_image_rate_components, tokenize_targets
from mdlic.data.evaluation import evaluation_dataset_record, load_evaluation_dataset
from mdlic.codec.probability import (
    codec_teacher_forced_score_metadata,
    diagnostic_score_metadata,
)
from mdlic.codec.container import make_codec_identity, runtime_fingerprint
from mdlic.codec.verification import load_verified_roundtrip
from mdlic.provenance import git_metadata, runtime_metadata, sha256_file
from mdlic.rate import dual_stream_bpd, ideal_stream_bits, single_stream_bpd
from mdlic.model_factory import load_inference_model
from mdlic.traditional_codecs import codec_metadata, encode_rgb_array, get_codec_spec
from mdlic.utils import load_config, resolve_amp_dtype


# ── 多卡评测（DDP）──
# 评测是纯 forward（无梯度、无参数同步），不需要 DDP wrap model。做法：
#   1. torchrun 拉起 N 个进程，每进程 _init_distributed() 初始化 gloo 进程组 + 绑定一张卡
#   2. _shard_dataset() 用 stride 切片把 val 集分成 N 份不相交子集（并集 = 全集，无 padding）
#   3. 每 rank 独立 build+load ckpt 到自己的卡、只跑自己那份
#   4. evaluate_* 末尾 all-reduce(SUM) 加权累加量 → 全局 bpd_mean
# 精度说明：mean/std 都从逐图 bpd 的一阶、二阶矩聚合，batch size 与 DDP 分片
# 不改变统计定义；不同浮点求和顺序只可能造成末位舍入差异。--per_image_stats
# 进一步 gather 逐图记录，并可计算固定 seed 的 bootstrap CI。
# 单卡运行（不经 torchrun）时所有 helper 退化为 no-op，行为与改造前完全相同。

def _init_distributed():
    """从 torchrun 环境变量初始化分布式。返回 (rank, world_size, local_rank, is_dist)。

    未经 torchrun 启动（无 RANK/WORLD_SIZE 环境变量）时返回单卡占位，不初始化进程组。

    后端固定用 **gloo**（CPU/TCP socket）：评测 forward 是各 rank 独立的（无 GPU-GPU
    通信），只在末尾归约 6 个标量 + gather per-image 列表。AutoDL 等容器里 NCCL 的
    GPU P2P/SHM 常不通，会让哪怕 6-float 的 all_reduce 卡死超时（实测 ALLREDUCE
    NumelIn=6 hang 600s）；gloo 走 socket、在单机多卡容器里稳定，且标量通信无性能损失。
    模型仍各自跑在 cuda:local_rank 上（PG 后端只管集合通信、不决定张量所在设备）。
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        dist.init_process_group(backend="gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def _is_dist():
    return dist.is_available() and dist.is_initialized()


def _shard_dataset(dataset):
    """分布式时按 stride 把 dataset 切成 world_size 份不相交子集，返回本 rank 那份。

    indices = range(rank, N, world_size)：各 rank 子集不相交、并集 = 全集、无重复 padding，
    因此 all-reduce(SUM) 后 n_total == 原始 N，bpd_mean 与单卡一致（到打印精度）。
    bpd_std 由逐图一阶/二阶矩聚合；不同分片只可能因浮点求和顺序产生末位差异。
    单卡时原样返回。
    """
    if not _is_dist():
        return dataset
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    indices = list(range(rank, len(dataset), world_size))
    return Subset(dataset, indices)


def _ordered_sample_ids(loader) -> list[int]:
    """Return dataset indices in the deterministic order consumed by loader."""
    dataset = loader.dataset
    if isinstance(dataset, Subset):
        return [int(i) for i in dataset.indices]
    return list(range(len(dataset)))


def _progress(loader, desc):
    """tqdm 进度条，只在 rank0（或单卡）显示；其余 rank 原样返回 loader 不打印。

    分布式时各 rank 跑等量 batch（stride 切分 + 同 batch_size），rank0 的进度条
    即代表整体进度。total 用本 rank 的 batch 数（len(loader)）。
    """
    if _is_dist() and dist.get_rank() != 0:
        return loader
    try:
        from tqdm import tqdm
    except ImportError:
        return loader
    return tqdm(loader, desc=desc, total=len(loader), dynamic_ncols=True)


def _dist_reduce_sum(values: dict) -> dict:
    """对一组标量做跨 rank all-reduce(SUM)。单卡时原样返回。

    用于把各 rank 的加权累加量（bpd_weighted_sum / n_total / ce_*_sum 等）汇总成全局量，
    再在 caller 里除以全局 n_total 得到与单卡一致的均值/方差。

    后端是 gloo，all_reduce 张量必须在 **CPU**（gloo 不走 GPU）；标量量小，CPU 归约无开销。
    """
    if not _is_dist():
        return values
    keys = list(values.keys())
    t = torch.tensor([values[k] for k in keys], dtype=torch.float64)  # CPU tensor for gloo
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return {k: t[i].item() for i, k in enumerate(keys)}


def _mean_and_sample_std(total: float, square_total: float, count: int):
    if count <= 0:
        raise ValueError("cannot summarize an empty evaluation set")
    mean = total / count
    if count == 1:
        return mean, 0.0
    centered_sum = max(square_total - count * mean * mean, 0.0)
    return mean, math.sqrt(centered_sum / (count - 1))


# ── 学术 Baseline（直接引用论文数字）──
# 注意: PixelCNN++ / PixelSNAIL 使用 discretized logistic mixture likelihood，
# 本文使用 categorical CE（vocab=256）。两者都是 bits/dim，物理含义一致。
# Ref: [2][3][4]
ACADEMIC_BASELINES = {
    "cifar10": [
        ("PixelCNN++ [Salimans 2017]", 2.92),
        ("Image Transformer [Parmar 2018]", 2.90),
        ("PixelSNAIL [Chen 2018]", 2.85),
    ],
}


@torch.no_grad()
def _evaluate_batches(loader, device, score_batch, *, desc, collect_per_image, extras):
    """Aggregate per-image moments and optional records across disjoint rank shards."""
    batch_means = []
    records = []
    sample_ids = _ordered_sample_ids(loader) if collect_per_image else None
    totals = dict(wsum=0.0, sqsum=0.0, n=0, ce_c=0.0, ce_f=0.0, alpha=0.0)
    has_coarse = False

    for batch in _progress(loader, desc):
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        components, alpha = score_batch(x.to(device))
        bpd = components["bpd"]
        batch_means.append(bpd.mean().item())
        totals["wsum"] += bpd.double().sum().item()
        totals["sqsum"] += bpd.double().square().sum().item()
        if "ce_coarse" in components:
            has_coarse = True
            totals["ce_c"] += components["ce_coarse"].double().sum().item()
            totals["ce_f"] += components["ce_fine"].double().sum().item()
            totals["alpha"] += alpha * len(x)
        if collect_per_image:
            start = totals["n"]
            records.extend(
                {"sample_id": sample_id, "ideal_model_bpd": value}
                for sample_id, value in zip(sample_ids[start:start + len(x)], bpd.tolist())
            )
        totals["n"] += len(x)

    agg = _dist_reduce_sum(totals)
    count = int(agg["n"])
    mean, std = _mean_and_sample_std(agg["wsum"], agg["sqsum"], count)
    if has_coarse:
        extras.update(ce_coarse=agg["ce_c"] / count, ce_fine=agg["ce_f"] / count,
                      ctx_alpha=agg["alpha"] / count)
    if collect_per_image:
        if _is_dist():
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, records)
            records = [row for part in gathered for row in part]
            records.sort(key=lambda row: row["sample_id"])
        extras["per_image_records"] = records
        extras["per_image_bpd"] = [row["ideal_model_bpd"] for row in records]
    return mean, std, batch_means, extras


def evaluate_model(model, loader, device, amp_dtype=None, tta_hflip: bool = False,
                   collect_per_image: bool = False, codec_numerics: bool = False):
    """Return mean bpd, per-image sample std, batch means and optional diagnostics."""
    if codec_numerics and amp_dtype is not None:
        raise ValueError("codec_numerics requires autocast to be disabled")
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"

    def score_batch(x):
        with autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext():
            out = model(x)
            components = per_image_rate_components(model, x, out, codec_numerics=codec_numerics)
            alpha = out.get("ctx_alpha")
            if tta_hflip:
                flipped = x.flip(-1)
                other = per_image_rate_components(
                    model, flipped, model(flipped), codec_numerics=codec_numerics,
                )
                components = {k: (v + other[k]) * 0.5 for k, v in components.items()}
        return components, alpha.item() if alpha is not None else 0.0

    numerics = (codec_teacher_forced_score_metadata() if codec_numerics
                else diagnostic_score_metadata(amp_dtype))
    return _evaluate_batches(
        loader, device, score_batch, desc="eval", collect_per_image=collect_per_image,
        extras={"score_numerics": numerics},
    )


def _ensemble_log_probs(log_probs_stack: list[torch.Tensor]) -> torch.Tensor:
    """Log-probs for p_ens(y|x) = mean_k p_k(y|x), computed stably."""
    if not log_probs_stack:
        raise ValueError("log_probs_stack must contain at least one tensor")
    stacked = torch.stack(log_probs_stack, dim=0)
    return torch.logsumexp(stacked, dim=0) - math.log(stacked.size(0))


def _mixture_nll(log_probs, images):
    targets = tokenize_targets(images)
    mixture = _ensemble_log_probs(log_probs)
    return -mixture.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean(dim=1)


def evaluate_ensemble(models, loader, device, amp_dtype=None,
                      tta_hflip: bool = False, collect_per_image: bool = False):
    """Mix token probabilities per stream. Horizontal flip is diagnostic only."""
    for model in models:
        model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"

    def forward(x_in):
        """Return per-image coarse/fine NLL under the probability mixture."""
        fine_log_probs = []
        coarse_log_probs = []
        alpha_local = []
        for m in models:
            amp_ctx = autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with amp_ctx:
                out = m(x_in)
            if out.get("logits") is None:
                raise RuntimeError(
                    "ensemble 评测要求 forward 返回 logits（softmax 路径）"
                )
            fine_log_probs.append(F.log_softmax(out["logits"].float(), dim=-1))
            if "ce_loss_coarse" in out and out["ce_loss_coarse"] is not None:
                if out.get("logits_coarse") is None:
                    raise RuntimeError(
                        "CC-iGPT ensemble 需要 logits_coarse 才能对 coarse 概率做 mixture"
                    )
                coarse_log_probs.append(
                    F.log_softmax(out["logits_coarse"].float(), dim=-1)
                )
                if "ctx_alpha" in out and out["ctx_alpha"] is not None:
                    alpha_local.append(out["ctx_alpha"].item())

        ce_f_img = _mixture_nll(fine_log_probs, x_in)
        ce_c_img = None
        if coarse_log_probs:
            x_c = models[0]._coarse_input(x_in.clamp(0, 1).float())
            ce_c_img = _mixture_nll(coarse_log_probs, x_c)
        alpha = sum(alpha_local) / len(alpha_local) if alpha_local else 0.0
        return ce_c_img, ce_f_img, alpha

    def score_batch(x):
        ce_c, ce_f, alpha = forward(x)
        # Preserve the diagnostic protocol: average NLL before conversion to bpd.
        if tta_hflip:
            other_c, other_f, _ = forward(x.flip(-1))
            ce_f = (ce_f + other_f) * 0.5
            if ce_c is not None:
                if other_c is None:
                    raise RuntimeError("hflip forward omitted coarse logits for a CC-iGPT ensemble")
                ce_c = (ce_c + other_c) * 0.5
        if ce_c is None:
            return {"bpd": single_stream_bpd(ce_f, models[0].seq_len)}, alpha
        bpd = dual_stream_bpd(ce_c, models[0].coarse.seq_len, ce_f, models[0].fine.seq_len)
        return {"bpd": bpd, "ce_coarse": ce_c, "ce_fine": ce_f}, alpha

    return _evaluate_batches(
        loader, device, score_batch, desc="ensemble", collect_per_image=collect_per_image,
        extras={"K": len(models), "score_numerics": diagnostic_score_metadata(amp_dtype)},
    )


def _summarize_per_image_bpd(values, bootstrap_samples: int = 1000,
                             seed: int = 0) -> dict:
    """Summarize per-image bpd and optionally estimate a bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("per-image bpd 列表为空")

    ddof = 1 if arr.size > 1 else 0
    std = float(arr.std(ddof=ddof))
    summary = {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": std,
        "stderr": std / math.sqrt(arr.size),
    }
    if arr.size > 1 and bootstrap_samples > 0:
        rng = np.random.default_rng(seed)
        means = np.empty(int(bootstrap_samples), dtype=np.float64)
        for i in range(int(bootstrap_samples)):
            idx = rng.integers(0, arr.size, size=arr.size)
            means[i] = arr[idx].mean()
        lo, hi = np.percentile(means, [2.5, 97.5])
        summary["ci95_bootstrap"] = [float(lo), float(hi)]
        summary["bootstrap_samples"] = int(bootstrap_samples)
    return summary


def _write_per_image_json(path: str, values, summary: dict, records=None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "schema_version": 2,
        "summary": summary,
        "per_image_bpd": [round(float(v), 6) for v in values],
    }
    if records is not None:
        payload["records"] = records
    with open(path, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[per_image_json] wrote {len(values)} rows → {path}")


def _codec_roundtrip_attachment(
    path: str | None,
    *,
    config: dict,
    config_sha256: str,
    checkpoints: list[dict],
    codec_protocol_supported: bool,
    dataset_fingerprint_sha256: str,
    device,
) -> dict:
    """Validate optional sequential evidence without overstating its coverage."""
    if path is None:
        return {
            "status": "not_run",
            "actual_arithmetic_coding_run": False,
            "image_count": 0,
            "reason": (
                "teacher-forced evaluation does not execute the sequential codec; "
                "attach --codec_verification_json to record subset roundtrip evidence"
            ),
        }
    if not codec_protocol_supported or len(checkpoints) != 1:
        raise ValueError(
            "codec verification can only attach to a supported single-checkpoint protocol"
        )
    checkpoint_sha256 = checkpoints[0]["sha256"]
    model_type = config["model"].get("type", "igpt")
    identity = make_codec_identity(
        model_type=model_type,
        model_config=config["model"],
        checkpoint_sha256=checkpoint_sha256,
        runtime=runtime_fingerprint(device),
    )
    return load_verified_roundtrip(
        path,
        expected_config_sha256=config_sha256,
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_model_type=model_type,
        expected_codec_identity=identity,
        expected_dataset_fingerprint_sha256=dataset_fingerprint_sha256,
    )


def _write_result_manifest(
    path: str,
    *,
    args,
    config: dict,
    dataset_name: str,
    dataset_size: int,
    dataset_metadata: dict,
    models,
    checkpoint_paths,
    bpd_mean: float,
    bpd_std: float,
    summary: dict,
    extras: dict,
    device,
    traditional_codecs: dict | None = None,
) -> None:
    """Write a reproducible evaluation record for a single or ensemble run."""
    if dataset_metadata.get("name") != dataset_name:
        raise ValueError("dataset metadata name does not match the evaluated dataset")
    if dataset_metadata.get("size") != dataset_size:
        raise ValueError("dataset metadata size does not match the evaluated dataset")
    if not all(math.isfinite(float(value)) for value in (bpd_mean, bpd_std)):
        raise ValueError("result manifest rates must be finite")
    if not isinstance(summary, dict):
        raise ValueError("result manifest summary must be a mapping")
    model_list = list(models)
    checkpoint_paths = list(checkpoint_paths)
    if not model_list:
        raise ValueError("result manifest requires at least one model")
    members = len(model_list)
    if len(checkpoint_paths) != members:
        raise ValueError(
            "result manifest requires exactly one checkpoint path per model member"
        )
    params_per_member = sum(p.numel() for p in model_list[0].parameters())
    protocol = "single_model_nll" if members == 1 else "ensemble_probability_mixture"
    if args.tta_hflip:
        protocol += "_with_hflip_diagnostic"

    config_abs = os.path.abspath(args.config)
    config_sha256 = sha256_file(config_abs)
    checkpoints = [
        {
            "path": os.path.abspath(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
        }
        for checkpoint_path in checkpoint_paths
    ]
    metric_components = {
        key: extras[key]
        for key in ("ce_coarse", "ce_fine", "ctx_alpha")
        if key in extras
    }
    score_numerics = extras.get("score_numerics", {"name": "unspecified"})
    probability_numerics_match = (
        score_numerics.get("name")
        == codec_teacher_forced_score_metadata()["name"]
    )
    codec_supported, codec_reason = _current_codec_protocol_support(
        members=members,
        tta_hflip=args.tta_hflip,
        probability_numerics_match=probability_numerics_match,
    )
    is_formal = bool(getattr(args, "formal", False))
    if is_formal:
        if members != 1 or not codec_supported:
            raise ValueError(
                "formal result manifest requires one codec-supported model"
            )
        records = extras.get("per_image_records")
        if not isinstance(records, list) or len(records) != dataset_size:
            raise ValueError(
                "formal result manifest requires one per-image record per dataset sample"
            )
        if any(not isinstance(record, dict) for record in records):
            raise ValueError("formal per-image records must be mappings")
        sample_ids = [record.get("sample_id") for record in records]
        if sample_ids != list(range(dataset_size)):
            raise ValueError(
                "formal result manifest requires ordered, complete sample_id coverage"
            )
        if any(
            isinstance(record.get("ideal_model_bpd"), bool)
            or not isinstance(record.get("ideal_model_bpd"), (int, float))
            or not math.isfinite(float(record["ideal_model_bpd"]))
            for record in records
        ):
            raise ValueError("formal per-image bpd values must be finite numbers")
        if summary.get("n") != dataset_size:
            raise ValueError(
                "formal per-image summary count does not match dataset size"
            )
    roundtrip = _codec_roundtrip_attachment(
        getattr(args, "codec_verification_json", None),
        config=config,
        config_sha256=config_sha256,
        checkpoints=checkpoints,
        codec_protocol_supported=codec_supported,
        dataset_fingerprint_sha256=dataset_metadata["fingerprint_sha256"],
        device=device,
    )
    payload = {
        "schema_version": 5,
        "protocol": protocol,
        "reporting_tier": (
            "formal_single_model_teacher_forced"
            if is_formal
            else "diagnostic"
        ),
        "codec_protocol_support": {
            "supported": codec_supported,
            "reason": codec_reason,
            "teacher_forced_probability_numerics_match": probability_numerics_match,
        },
        "sequential_roundtrip": roundtrip,
        "command": [sys.executable, *sys.argv],
        "evaluation_execution": {
            "distributed": _is_dist(),
            "world_size": dist.get_world_size() if _is_dist() else 1,
            "collective_backend": str(dist.get_backend()) if _is_dist() else None,
            "dataset_sharding": (
                "stride-no-padding" if _is_dist() else "full-dataset"
            ),
            "batch_size_per_rank": getattr(args, "batch_size", None),
            "dataloader_workers_per_rank": 2,
        },
        "git": git_metadata(),
        "config": {
            "path": config_abs,
            "sha256": config_sha256,
            "model_type": config["model"].get("type", "igpt"),
        },
        "checkpoints": checkpoints,
        "model": {
            "parameters_per_member": params_per_member,
            "members": members,
            "stored_parameters": params_per_member * members,
            "forward_passes_per_image": members * (2 if args.tta_hflip else 1),
        },
        "dataset": dataset_metadata,
        "rate_accounting": {
            "metric": "teacher_forced_ideal_model_bpd",
            "ce_predictions_per_stream": "num_tokens_minus_one",
            "first_token_prior": "uniform_256",
            "first_token_bits_per_stream": 8,
            "includes_container_header": False,
            "actual_arithmetic_coding_run": False,
        },
        "score_numerics": score_numerics,
        "result": {
            "mean": bpd_mean,
            "std_per_image": bpd_std,
            "per_image_summary": summary,
            **metric_components,
        },
        "runtime": runtime_metadata(device),
        "per_image": extras.get("per_image_records", []),
    }
    if traditional_codecs:
        payload["traditional_codecs"] = traditional_codecs

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    os.replace(tmp_path, path)
    print(f"[result_json] wrote manifest → {path}")


def _current_codec_protocol_support(
    *,
    members: int,
    tta_hflip: bool,
    probability_numerics_match: bool = True,
) -> tuple[bool, str]:
    """Describe whether the current codec implements the evaluation protocol.

    This does not claim that the teacher-forced score was produced by the
    sequential codec; that evidence is recorded separately.
    """
    if members < 1:
        raise ValueError("members must be >= 1")
    if tta_hflip:
        return False, "hflip TTA has no corresponding current bitstream protocol"
    if members != 1:
        return False, "the current codec accepts exactly one checkpoint"
    if not probability_numerics_match:
        return False, "score does not use the codec's fp32-logits/fp64-softmax numerics"
    return True, "current codec implements single-checkpoint raster AR without TTA"


def compute_traditional_bpd(dataset, method="png", *, return_details=False):
    """
    计算传统无损压缩方法在数据集上的 bits/dim (bpd)。

    将每张图片编码为内存中的 PNG/WebP 字节流，
    bpd = 压缩后字节 × 8 / 子像素总数 (= H × W × C)。

    PNG 显式使用 ``optimize=True``，WebP 显式使用 ``lossless=True``。
    Pillow 和底层 zlib/libwebp 版本会进入 details/manifest。若除以 H·W，
    得到的是真 bits-per-pixel（bpd × 3），不是本项目使用的 bits/dim。

    参数:
      dataset: torchvision dataset（返回 (tensor, label)）
      method: "png" 或 "webp"

    返回:
      bpd_mean: float
      bpd_std:  float
    """
    spec = get_codec_spec(method)
    if len(dataset) == 0:
        raise ValueError("cannot evaluate a traditional codec on an empty dataset")
    bpd_list = []
    compressed_bytes_total = 0
    for i in _progress(range(len(dataset)), f"traditional/{spec.method}"):
        img_tensor, _ = dataset[i]
        # tensor (C, H, W) [0,1] → PIL Image
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).round() \
            .clip(0, 255).astype(np.uint8)
        compressed_bytes = len(encode_rgb_array(img_np, spec.method))
        compressed_bytes_total += compressed_bytes

        # bpd = 压缩字节 × 8 / 总子像素数 (H·W·C)
        C, H, W = img_tensor.shape
        total_dims = H * W * C
        bpd = (compressed_bytes * 8) / total_dims
        bpd_list.append(bpd)

    values = np.asarray(bpd_list, dtype=np.float64)
    details = {
        **codec_metadata(spec.method),
        "dataset_size": len(dataset),
        "mean_bpd": float(values.mean()),
        "std_per_image": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "compressed_bytes_total": compressed_bytes_total,
        "denominator": "H*W*C per image",
    }
    if return_details:
        return details
    return details["mean_bpd"], details["std_per_image"]


def print_results_table(dataset_name, model_bpd, model_std,
                         traditional_results=None,
                         model_label="iGPT (Ours)"):
    """
    打印 Markdown 格式的结果表格。

    参数:
      dataset_name: str — "cifar10" / "cifar100"
      model_bpd: float — 本文模型 bits/dim
      model_std: float — bits/dim 标准差
      traditional_results: dict[str, (float, float)] — 传统方法 {name: (bpd, std)}
    """
    print(f"\n{'='*60}")
    print(f"  评测结果 — {dataset_name.upper()}")
    print(f"{'='*60}\n")

    print("| 方法 | bits/dim ↓ | 备注 |")
    print("|------|-----------|------|")

    # 传统方法
    if traditional_results:
        for name, (bpd, std) in traditional_results.items():
            print(f"| {name} | {bpd:.2f} ± {std:.2f} | 无损压缩 |")

    # 学术 baseline
    for name, bpd in ACADEMIC_BASELINES.get(dataset_name, []):
        print(f"| {name} | {bpd:.2f} | 论文报告值 |")

    # 本文
    print(f"| **{model_label}** | **{model_bpd:.4f} ± {model_std:.4f}** | **本文** |")
    print()


def _evaluation_loader(config, batch_size):
    dataset, name = load_evaluation_dataset(config)
    loader = DataLoader(_shard_dataset(dataset), batch_size=batch_size, shuffle=False,
                        num_workers=2, pin_memory=True)
    print(f"Dataset: {name} test ({len(dataset)} images)")
    return dataset, name, loader


def cmd_evaluate(args, config, device):
    """Run one checkpoint or a diagnostic mixture and write the same report format."""
    paths = [args.checkpoint]
    if args.ensemble:
        paths = [p.strip() for p in args.ensemble.split(",") if p.strip()]
        if len(paths) < 2:
            raise ValueError(f"--ensemble 至少需要 2 个 ckpt，got {len(paths)}")

    test_dataset, dataset_name, test_loader = _evaluation_loader(config, args.batch_size)
    mcfg = config["model"]
    model_type = mcfg.get("type", "igpt")
    models = []
    for path in paths:
        model, epoch = load_inference_model(mcfg, path, device, weights_only=False)
        print(f"Loaded {os.path.basename(path)}: epoch {epoch} (model_type={model_type})")
        models.append(model)

    # Only single-checkpoint, no-TTA runs use codec-aligned fp32/fp64 probabilities.
    codec_numerics = not args.ensemble and not args.tta_hflip
    if codec_numerics:
        amp_dtype = None
        precision = "fp32 logits + fp64 softmax (teacher-forced codec numerics)"
    else:
        precision = config["train"].get("amp_dtype", "fp16")
        amp_dtype = resolve_amp_dtype(precision)
    print(f"\n评测中... (AMP: {precision}, TTA hflip: {args.tta_hflip}, K={len(models)})")
    options = dict(
        amp_dtype=amp_dtype, tta_hflip=args.tta_hflip,
        collect_per_image=bool(args.per_image_stats or args.per_image_json or args.result_json),
    )
    if args.ensemble:
        result = evaluate_ensemble(models, test_loader, device, **options)
        label = f"{model_type.upper()} ensemble (K={len(models)}, Ours)"
    else:
        result = evaluate_model(models[0], test_loader, device,
                                codec_numerics=codec_numerics, **options)
        label = f"{model_type.upper()} (Ours)"

    # All ranks already have the gathered records. Bootstrap and write files only once.
    if _is_dist() and dist.get_rank() != 0:
        return
    bpd_mean, bpd_std, _, extras = result
    print(f"{label} bits/dim: {bpd_mean:.4f} ± {bpd_std:.4f}")
    if args.tta_hflip:
        print("  注意：hflip 是诊断 NLL；当前 MDLC codec 未实现对应的可解码协议。")
    summary = {}
    if options["collect_per_image"]:
        per_image = extras["per_image_bpd"]
        summary = _summarize_per_image_bpd(
            per_image,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        ci = summary.get("ci95_bootstrap")
        ci_str = f", 95% bootstrap CI [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""
        print(
            "  per-image: "
            f"mean={summary['mean']:.4f}, std={summary['std']:.4f}, "
            f"stderr={summary['stderr']:.5f}{ci_str}"
        )
        if args.per_image_json:
            _write_per_image_json(
                args.per_image_json, per_image, summary,
                records=extras.get("per_image_records"),
            )
    if "ce_coarse" in extras:
        fine_length = models[0].fine.seq_len
        for stream in ("coarse", "fine"):
            ce = extras[f"ce_{stream}"]
            length = getattr(models[0], stream).seq_len
            share = ideal_stream_bits(ce, length) / fine_length
            print(f"  CE_{stream} = {ce:.4f}  → bpd_share = {share:.4f} ({100*share/bpd_mean:.1f}%)")
        print(f"  ctx_alpha = {extras['ctx_alpha']:.4f}")

    traditional_results = None
    traditional_manifest = None
    if args.traditional and not args.ensemble:
        print("\n计算传统方法 bits/dim...")
        traditional_results, traditional_manifest = {}, {}
        for method in ("png", "webp"):
            try:
                details = compute_traditional_bpd(test_dataset, method=method, return_details=True)
            except Exception as exc:
                if method != "webp":
                    raise
                print(f"  WebP: 跳过 ({exc})")
                continue
            mean, std = details["mean_bpd"], details["std_per_image"]
            traditional_results[details["display_name"]] = (mean, std)
            traditional_manifest[method] = details
            print(f"  {details['display_name']}: {mean:.4f} ± {std:.4f}")

    print_results_table(dataset_name, bpd_mean, bpd_std, traditional_results, model_label=label)
    if args.result_json:
        _write_result_manifest(
            args.result_json,
            args=args,
            config=config,
            dataset_name=dataset_name,
            dataset_size=len(test_dataset),
            dataset_metadata=evaluation_dataset_record(
                test_dataset, dataset_name, config,
            ),
            models=models,
            checkpoint_paths=paths,
            bpd_mean=bpd_mean,
            bpd_std=bpd_std,
            summary=summary,
            extras=extras,
            device=device,
            traditional_codecs=traditional_manifest,
        )


def cmd_swa(args, config, device):
    """SWA vs best checkpoint 对比评测"""
    _, _, test_loader = _evaluation_loader(config, args.batch_size)
    amp_dtype = resolve_amp_dtype(config["train"].get("amp_dtype", "fp16"))

    # best.pth
    ckpt_dir = os.path.dirname(args.checkpoint)
    best_path = args.checkpoint
    swa_path = os.path.join(ckpt_dir, "swa.pth")

    if not os.path.exists(swa_path):
        print(f"SWA checkpoint 不存在: {swa_path}")
        print("请确保训练时启用了 SWA (train.swa.enabled=true)")
        return

    def evaluate_checkpoint(path):
        model, _ = load_inference_model(config["model"], path, device, weights_only=False)
        mean, std, _, _ = evaluate_model(
            model, test_loader, device, amp_dtype=amp_dtype, tta_hflip=args.tta_hflip,
        )
        print(f"{os.path.basename(path)} bits/dim: {mean:.4f} ± {std:.4f}")
        return mean, std

    bpd_best, std_best = evaluate_checkpoint(best_path)
    bpd_swa, std_swa = evaluate_checkpoint(swa_path)
    delta = bpd_swa - bpd_best
    print(f"\nΔ(bits/dim) (SWA - best): {delta:+.4f}")

    # 打印对比表格
    print(f"\n| Checkpoint | bits/dim ↓ | Δ |")
    print(f"|------------|-----------|---|")
    print(f"| best.pth | {bpd_best:.4f} ± {std_best:.4f} | — |")
    delta_str = f"{delta:+.4f}"
    note = "SWA 更优" if delta < 0 else "best 更优"
    print(f"| swa.pth  | {bpd_swa:.4f} ± {std_swa:.4f} | {delta_str} ({note}) |")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="iGPT 无损压缩评测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单模型主表（无 TTA）
  python scripts/evaluate.py --config configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml \\
      --checkpoint experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/best.pth \
      --per_image_stats

  # SWA 对比 (v2 配置启用了 SWA last 31 ckpts, start ep170)
  python scripts/evaluate.py --config configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml \\
      --checkpoint experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/best.pth --swa

  # 多 ckpt probability-mixture ensemble (best/swa/ema 三档同源平滑组合)
  python scripts/evaluate.py --config configs/ccigpt_cifar10_s_rgb_ronly_v2.yaml \\
      --ensemble experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/best.pth,\\
experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/swa.pth,\\
experiments/ccigpt_cifar10_s_rgb_ronly_v2/checkpoints/ema.pth \\
      --tta_hflip
        """
    )
    parser.add_argument('--config', type=str, required=True,
                        help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型 checkpoint 路径（best.pth）')
    parser.add_argument('--ensemble', type=str, default=None,
                        help='多 ckpt probability-mixture ensemble，逗号分隔 ckpt 路径列表 '
                             '（与 --checkpoint 互斥；至少 2 个 ckpt）')
    parser.add_argument('--traditional', action='store_true',
                        help='同时计算 PNG/WebP 传统方法 bits/dim')
    parser.add_argument('--swa', action='store_true',
                        help='同时评测 SWA checkpoint（swa.pth vs best.pth）')
    parser.add_argument('--tta_hflip', action='store_true',
                        help='诊断性 Test-Time Augmentation；当前 codec 未实现对应协议')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='评测 batch size；默认 data.valid_batch_size 或 train.batch_size')
    parser.add_argument('--per_image_stats', action='store_true',
                        help='额外打印 per-image bpd/std/stderr/CI')
    parser.add_argument('--per_image_json', type=str, default=None,
                        help='导出 per-image bpd JSON；会隐式启用 --per_image_stats。')
    parser.add_argument('--result_json', type=str, default=None,
                        help='导出可复现评测 manifest（隐式收集逐图结果）')
    parser.add_argument('--formal', action='store_true',
                        help='强制单 checkpoint/no-TTA/result manifest 正式 teacher-forced 协议')
    parser.add_argument('--codec_verification_json', type=str, default=None,
                        help='附加 verify_lossless.py 生成的同环境 sequential roundtrip manifest')
    parser.add_argument('--bootstrap_samples', type=int, default=1000,
                        help='per-image 均值 bootstrap CI 抽样次数；设 0 可关闭 CI。')
    parser.add_argument('--bootstrap_seed', type=int, default=0,
                        help='per-image bootstrap 随机种子。')
    args = parser.parse_args()

    if args.ensemble and args.checkpoint:
        parser.error("--ensemble 与 --checkpoint 互斥；ensemble 路径在 --ensemble 内逗号分隔")
    if args.ensemble and args.swa:
        parser.error("--ensemble 与 --swa 互斥；ensemble 已包含多档 ckpt 评测")
    if args.swa and (args.per_image_stats or args.per_image_json or args.result_json):
        parser.error("--swa 对比模式暂不导出逐图结果；请分别评测具体 checkpoint")
    if args.formal:
        if not args.checkpoint or args.ensemble or args.swa or args.tta_hflip:
            parser.error("--formal requires exactly one --checkpoint and forbids ensemble/SWA/TTA")
        if not args.result_json:
            parser.error("--formal requires --result_json")
    if args.codec_verification_json:
        if not args.result_json:
            parser.error("--codec_verification_json requires --result_json")
        if not args.checkpoint or args.ensemble or args.swa or args.tta_hflip:
            parser.error(
                "--codec_verification_json only supports one checkpoint without SWA/TTA"
            )
        if os.path.abspath(args.codec_verification_json) == os.path.abspath(
            args.result_json
        ):
            parser.error(
                "--codec_verification_json and --result_json must be different files"
            )
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap_samples must be >= 0")
    if args.per_image_json and args.result_json and (
        os.path.abspath(args.per_image_json) == os.path.abspath(args.result_json)
    ):
        parser.error("--per_image_json and --result_json must be different files")

    config = load_config(args.config)
    if args.batch_size is None:
        args.batch_size = int(
            config["data"].get(
                "valid_batch_size", config["train"].get("batch_size", 64)
            )
        )
    if args.batch_size < 1:
        parser.error("--batch_size must be >= 1")

    # DDP：torchrun 拉起多进程时初始化 gloo + 绑卡；单卡直接走 cuda:0 / cpu。
    rank, world_size, local_rank, is_dist = _init_distributed()
    if is_dist:
        device = torch.device(f'cuda:{local_rank}')
        # 非 rank0 静默：评测的 collective（all-reduce/all-gather）所有 rank 都参与，
        # 但只 rank0 打印，避免 N 份重复输出。
        if rank != 0:
            sys.stdout = open(os.devnull, 'w')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}" + (f"  [DDP rank {rank}/{world_size}]" if is_dist else ""))

    try:
        if args.swa and args.checkpoint:
            cmd_swa(args, config, device)
        elif args.checkpoint or args.ensemble:
            cmd_evaluate(args, config, device)
        else:
            parser.error("请指定 --checkpoint 或 --ensemble")
    finally:
        if is_dist:
            dist.barrier()
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
