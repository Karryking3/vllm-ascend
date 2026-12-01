# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention, quantize_qsa_mxfp4, quantize_qsa_mxfp4_value
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 MXFP4 GBSA"
)


def _decode(packed):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    return levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)


@pytest.mark.parametrize("dim", [192, 256])
def test_c4_cache_and_union_history(dim):
    # Each case covers all midpoints (ties away from zero), saturation, alternating
    # channel scales, and a non-contiguous projection view.
    midpoint = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -8.0])
    codes = torch.tensor([0xA1, 0xC3, 0xE5, 0xF7], dtype=torch.uint8)
    exponents = (torch.arange(dim) % 3 + 126).to(torch.uint8)
    scales = torch.exp2(exponents.float() - 127)
    values = (midpoint.repeat(dim // 8) * scales).bfloat16()
    source = torch.stack([values, -values], dim=-1).unsqueeze(0).unsqueeze(0).npu()
    value = quantize_qsa_mxfp4_value(source[..., 0], scales.reciprocal().npu())
    torch.testing.assert_close(value.cpu().flatten(), codes.repeat(dim // 8), rtol=0, atol=0)

    generator = torch.Generator().manual_seed(75)
    k = torch.randn(2, 128, 1, dim, dtype=torch.bfloat16, generator=generator)
    # Check the higher FA3 exponent and exact midpoints at several scales.
    powers = torch.exp2(torch.arange(-16, 17)).unsqueeze(1)
    k[1, : len(powers), 0, :32] = 0
    k[1, : len(powers), 0, :4] = powers * torch.tensor([1.875, 0.125, -0.625, 1.25])
    packed_k, ks = quantize_qsa_mxfp4(k.npu())
    ks_bytes = ks.view(torch.uint8).flatten(-2)
    packed_v = value.expand(2, 128, 1, -1).contiguous()
    v_scales = exponents.repeat_interleave(2).expand(2, 2, 1, dim * 2).contiguous().npu()
    fresh_k = torch.full((1, 1, dim), 0.625, dtype=torch.bfloat16)
    fresh_v = -fresh_k
    out_k, out_v = materialize_prepared_pages(
        (packed_k, packed_v, ks_bytes, v_scales),
        (fresh_k.npu(), fresh_v.npu()),
        torch.tensor([1], device="npu"),
        torch.tensor([3], device="npu"),
    )
    amax = k.abs().unflatten(-1, (-1, 32)).amax(-1)
    expected_exp = ((amax / 0.875 + 9.6e-7).log2().floor() - 2).float()
    torch.testing.assert_close(ks_bytes.cpu(), (expected_exp + 127).to(torch.uint8), rtol=0, atol=0)
    key_scales = expected_exp[1].exp2().repeat_interleave(32, dim=-1)
    # Larger magnitudes come first for midpoint ties in argmin.
    levels = torch.tensor([6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0])
    normalized = k[1].float() / key_scales
    indices = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(-1)
    quantized = levels[indices] * normalized.sign()
    torch.testing.assert_close(_decode(packed_k[1].cpu()), quantized, rtol=0, atol=0)
    expected_k = (quantized * key_scales).bfloat16()
    expected_v = (_decode(value.cpu()) * scales).bfloat16().expand(128, 1, dim).clone()
    expected_k[3], expected_v[3] = fresh_k[0], fresh_v[0]
    torch.testing.assert_close(out_k[0].cpu(), expected_k, rtol=0, atol=0)
    torch.testing.assert_close(out_v[0].cpu(), expected_v, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [192, 256])
def test_c4_decode_gbsa(dim):
    # Constant V over the selected four tokens makes the output independent of
    # TopK order. GBSA also quantizes softmax probabilities to E2M1 internally.
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    q, qs = quantize_qsa_mxfp4(torch.ones(1, 12, dim, device="npu", dtype=torch.bfloat16))
    k, ks = quantize_qsa_mxfp4(torch.ones(1, 128, 1, dim, device="npu", dtype=torch.bfloat16))
    target = torch.tensor([-2, 1], dtype=torch.bfloat16).repeat(dim // 2)
    values = target.reshape(1, 1, dim).npu()
    v = quantize_qsa_mxfp4_value(values, torch.ones(dim, device="npu")).expand_as(k).contiguous()
    vs = torch.full((1, 2, 1, dim, 2), 127, dtype=torch.uint8, device="npu").view(torch.float8_e8m0fnu)
    out = torch.empty(1, 12, dim, dtype=torch.bfloat16, device="npu")
    qsa_gbsa_attention(
        q,
        k,
        v,
        torch.tensor([[0, -1, -1, -1]], dtype=torch.int32, device="npu"),
        torch.tensor([[0]], dtype=torch.int32, device="npu"),
        torch.tensor([0], device="npu"),
        torch.tensor([3], device="npu"),
        torch.tensor([4], device="npu"),
        out,
        q_scale=qs,
        k_scale=ks,
        v_scale=vs,
    )
    torch.testing.assert_close(out.cpu(), target.expand(1, 12, dim), rtol=0.18, atol=0)
