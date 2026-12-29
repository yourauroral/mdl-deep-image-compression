import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mdlic.codec.probability import (
    codec_probabilities,
    codec_target_nll_per_image,
)
from scripts.verify_lossless import _verify_image
from scripts.evaluate import evaluate_model
from mdlic.codec.sequential import decode_sequence_iter, encode_sequence, encode_sequence_iter
from mdlic.models.cc_igpt import CCIGPT
from mdlic.models.igpt import IGPT


def test_codec_target_nll_matches_fp64_softmax_in_token_chunks():
    torch.manual_seed(4)
    logits = torch.randn(2, 5, 7, dtype=torch.float32)
    targets = torch.randint(0, 7, (2, 5))

    actual = codec_target_nll_per_image(
        logits, targets, token_chunk_size=2,
    )
    probabilities = codec_probabilities(logits)
    expected = -torch.log(
        probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ).mean(dim=1)

    assert actual.dtype == torch.float64
    assert torch.allclose(actual, expected, rtol=0.0, atol=1e-15)


def test_codec_probability_helper_rejects_non_fp32_logits():
    with pytest.raises(ValueError, match="float32 logits"):
        codec_probabilities(torch.zeros(1, 4, dtype=torch.float64))


def _tiny_igpt():
    return IGPT(
        image_size=2,
        in_channels=1,
        vocab_size=256,
        d_model=8,
        N=1,
        h=1,
        d_ff=16,
        dropout=0.0,
    ).eval()


def test_codec_aligned_evaluator_matches_tiny_sequential_codec_nll():
    torch.manual_seed(8)
    model = _tiny_igpt()
    image = torch.rand(1, 1, 2, 2)
    loader = DataLoader(
        TensorDataset(image, torch.zeros(1, dtype=torch.long)),
        batch_size=1,
    )

    mean, _, _, extras = evaluate_model(
        model,
        loader,
        torch.device("cpu"),
        codec_numerics=True,
    )
    codec_result = _verify_image(
        model, "igpt", image, torch.device("cpu"), log_every=0,
    )

    assert mean == pytest.approx(codec_result["ideal_bpd"], abs=1e-6)
    assert extras["score_numerics"]["logits_dtype"] == "float32"
    assert extras["score_numerics"]["softmax_dtype"] == "float64"


def test_tiny_single_stream_codec_reports_all_rate_conventions():
    torch.manual_seed(12)
    model = _tiny_igpt()
    x = torch.rand(1, 1, 2, 2)

    result = _verify_image(
        model, "igpt", x, torch.device("cpu"), log_every=0,
    )

    assert result["pixel_exact"] is True
    assert result["ref_bpd"] == pytest.approx(result["ideal_bpd"], abs=1e-5)
    assert result["payload_bpd"] == result["achieved_bpd"]
    assert result["packed_payload_bpd"] >= result["payload_bpd"]
    assert result["file_bpd"] > result["packed_payload_bpd"]
    assert result["container_version"] == 2
    assert result["integrity_verified"] is True
    assert result["decoded_rgb_checksum_verified"] is True
    assert result["container_bytes"] > 64
    assert abs(result["coder_overhead_bpd"] * result["N_f"]) < 4.0


def test_streaming_and_cli_payloads_match():
    model = _tiny_igpt()
    tokens = torch.tensor([[0, 25, 128, 255]])
    bits, _, _ = encode_sequence(model, tokens, None, "cpu", "igpt", 0)

    def consume(steps):
        assert [next(steps) for _ in range(3)] == [(1, 3), (2, 3), (3, 3)]
        with pytest.raises(StopIteration) as stop:
            next(steps)
        return stop.value.value

    assert consume(encode_sequence_iter(model, tokens, None, "cpu")) == bits
    decoded = consume(decode_sequence_iter(model, bits, 4, None, "cpu"))
    assert torch.equal(decoded, tokens)


def test_ccigpt_file_roundtrip_with_decoded_coarse_context(tmp_path):
    torch.manual_seed(4)
    model = CCIGPT(
        image_size=4, in_channels=3, coarse_in_channels=1, pool_factor=2, vocab_size=256,
        fine_d_model=8, fine_N=1, fine_h=1, fine_d_ff=16,
        coarse_d_model=8, coarse_N=1, coarse_h=1, coarse_d_ff=16, dropout=0.0,
    ).eval()
    path = tmp_path / "image.bin"
    result = _verify_image(
        model, "ccigpt", torch.rand(1, 3, 4, 4), torch.device("cpu"), 0, str(path),
    )
    assert result["pixel_exact"] and result["file_roundtrip_ok"]
    assert result["total_bits"] == result["coarse_bits"] + result["fine_bits"]
    assert result["container_bytes"] == path.stat().st_size
