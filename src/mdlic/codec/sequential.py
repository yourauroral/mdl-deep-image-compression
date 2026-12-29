"""Shared sequential autoregressive arithmetic-coding primitives."""

from __future__ import annotations

import math

import torch

from ..model_factory import load_inference_model
from ..provenance import sha256_file
from ..rate import DEFAULT_FIRST_TOKEN_BITS

from .arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    FREQ_TOTAL,
    build_cumfreq,
)
from .container import make_codec_identity, runtime_fingerprint
from .probability import codec_probabilities


UNIFORM_CUM = list(range(0, FREQ_TOTAL + 1, FREQ_TOTAL // 256))


def load_codec_model(model_config, checkpoint, device, *, weights_only=True):
    """Bind a checkpoint to the same codec identity for CLI and demo use."""
    model, _ = load_inference_model(model_config, checkpoint, device, weights_only=weights_only)
    model_type = model_config.get("type", "igpt")
    model._codec_identity = make_codec_identity(
        model_type=model_type,
        model_config=model_config,
        checkpoint_sha256=sha256_file(checkpoint),
        runtime=runtime_fingerprint(device),
    )
    return model, model_type


@torch.no_grad()
def logits_from_tokens(igpt, buffer_tokens, coarse_ctx, pos_index):
    """Return fp32 next-token logits for one position in a padded prefix."""
    hidden, position_ids = igpt._embed_inputs(buffer_tokens, coarse_ctx=coarse_ctx)
    for block in igpt.blocks:
        hidden = block(hidden, position_ids=position_ids)
    logits = igpt.head(hidden[:, pos_index:pos_index + 1, :])
    return logits.float().squeeze(1)


def probabilities_from_logits(logits_row):
    """Convert fp32 logits to the codec's deterministic fp64 probabilities."""
    return codec_probabilities(logits_row).squeeze(0).tolist()


def _predict_next(igpt, buffer, tokens, coarse_ctx, position):
    """Extend the known prefix by one token, keeping the suffix zero-filled."""
    buffer[0, position - 1] = tokens[0, position - 1]
    logits = logits_from_tokens(igpt, buffer, coarse_ctx, position - 1)
    return probabilities_from_logits(logits)


def _encode_steps(igpt, tokens, coarse_ctx, device):
    """Yield progress and return the payload and both ideal-rate totals."""
    token_count = tokens.shape[1]
    encoder = ArithmeticEncoder()
    model_ideal_bits = cdf_ideal_bits = DEFAULT_FIRST_TOKEN_BITS
    encoder.encode(int(tokens[0, 0].item()), UNIFORM_CUM)
    buffer = torch.zeros((1, igpt.seq_len - 1), dtype=torch.long, device=device)
    for position in range(1, token_count):
        probabilities = _predict_next(igpt, buffer, tokens, coarse_ctx, position)
        cumulative = build_cumfreq(probabilities)
        symbol = int(tokens[0, position].item())
        model_ideal_bits -= math.log2(max(probabilities[symbol], 1e-300))
        cdf_ideal_bits -= math.log2(
            (cumulative[symbol + 1] - cumulative[symbol]) / cumulative[-1]
        )
        encoder.encode(symbol, cumulative)
        yield position, token_count - 1
    return encoder.finish(), model_ideal_bits, cdf_ideal_bits


def encode_sequence_iter(igpt, tokens, coarse_ctx, device):
    """Yield encode progress, then return just the arithmetic bit list."""
    bits, _, _ = yield from _encode_steps(igpt, tokens, coarse_ctx, device)
    return bits


def decode_sequence_iter(igpt, bits, token_count, coarse_ctx, device):
    """Yield decode progress, then return the reconstructed token tensor."""
    decoder = ArithmeticDecoder(bits)
    output = torch.zeros((1, token_count), dtype=torch.long, device=device)
    output[0, 0] = decoder.decode(UNIFORM_CUM)
    buffer = torch.zeros((1, igpt.seq_len - 1), dtype=torch.long, device=device)
    for position in range(1, token_count):
        probabilities = _predict_next(igpt, buffer, output, coarse_ctx, position)
        output[0, position] = decoder.decode(build_cumfreq(probabilities))
        yield position, token_count - 1
    return output


def _run_with_progress(generator, label, log_every):
    try:
        while True:
            position, total = next(generator)
            if log_every and position % log_every == 0:
                print(f"    [{label}] {position}/{total}")
    except StopIteration as stop:
        return stop.value


def encode_sequence(igpt, tokens, coarse_ctx, device, tag, log_every):
    """Encode a token sequence and return bits plus two ideal-rate totals."""
    steps = _encode_steps(igpt, tokens, coarse_ctx, device)
    return _run_with_progress(steps, f"{tag} encode", log_every)


def decode_sequence(igpt, bits, token_count, coarse_ctx, device, tag, log_every):
    """Decode a token sequence while printing optional CLI progress."""
    steps = decode_sequence_iter(igpt, bits, token_count, coarse_ctx, device)
    return _run_with_progress(steps, f"{tag} decode", log_every)


def detokenize(tokens, image_size: int, channels: int):
    """Convert one pixel-first token sequence to a CHW uint8 tensor."""
    tensor = tokens.view(1, image_size, image_size, channels)
    return tensor.permute(0, 3, 1, 2).contiguous()[0].to(torch.uint8)
