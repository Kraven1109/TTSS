#!/usr/bin/env python3
"""
Test script for SpargeAttn - from https://github.com/woct0rdho/SpargeAttn
Tests if spas_sage_attn is properly installed and working.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from spas_sage_attn import spas_sage_attn_meansim
except ImportError:
    from spas_sage_attn import spas_sage2_attn_meansim_cuda as spas_sage_attn_meansim


def get_rtol_atol(actual, expect):
    actual = actual.float()
    expect = expect.float()
    diff = (actual - expect).abs()
    eps = torch.tensor(
        torch.finfo(actual.dtype).eps, device=actual.device, dtype=actual.dtype
    )
    rdiff = diff / torch.maximum(torch.maximum(actual.abs(), expect.abs()), eps)
    return (
        f"mean_rtol={rdiff.mean().item():.3g} "
        f"max_rtol={rdiff.max().item():.3g} "
        f"mean_atol={diff.mean().item():.3g} "
        f"max_atol={diff.max().item():.3g}"
    )


def main():
    batch_size = 4
    head_num = 32
    seq_len = 128
    head_dim = 128
    dtype = torch.float16

    q = torch.randn(batch_size, head_num, seq_len, head_dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    print("="*80)
    print("SpargeAttn Test")
    print("="*80)
    print(f"Input shape: {tuple(q.shape)}, device: {q.device}, dtype: {q.dtype}")

    # 'Mathematically correct' implementation
    torch.backends.cuda.enable_math_sdp(True)
    with sdpa_kernel(SDPBackend.MATH):
        out_math = F.scaled_dot_product_attention(q, k, v)

    out_sparge = spas_sage_attn_meansim(q, k, v)

    print(f"\nSparge vs Math: {get_rtol_atol(out_sparge, out_math)}")
    print("\n✅ The above (except max_rtol) should be < 0.05 (on RTX 20xx/30xx) or < 0.1 (on RTX 40xx/50xx)")
    print("="*80)


if __name__ == "__main__":
    main()
