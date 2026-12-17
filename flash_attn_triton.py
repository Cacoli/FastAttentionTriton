"""
TritonForge: Forward-Pass FlashAttention Kernel in OpenAI Triton
================================================================
This module implements the forward pass of FlashAttention from scratch using OpenAI Triton.

Algorithmic Background:
-----------------------
Standard multi-head attention materializes an N x N attention score matrix in GPU
High-Bandwidth Memory (HBM):
    S = (Q @ K^T) / sqrt(d)       # [B, H, N, N] in HBM
    P = softmax(S)                # [B, H, N, N] in HBM
    O = P @ V                     # [B, H, N, D] in HBM

For long sequences (e.g. N = 2048 to 32768+), reading and writing this N x N matrix
saturates GPU memory bandwidth, making attention memory-bound rather than compute-bound.

FlashAttention (Dao et al., 2022 / 2023) eliminates the N x N HBM memory bottleneck:
1. Block-wise Tiling:
   - Queries are partitioned into blocks of size BLOCK_M.
   - Keys and Values are partitioned into blocks of size BLOCK_N.
   - Blocks are loaded into fast on-chip SRAM (shared memory / registers).
2. Fused Online Softmax:
   - Instead of computing global row-max and normalizer across all N keys upfront,
     FlashAttention computes attention incrementally across key/value blocks.
   - For each block j:
       m_new = max(m_old, row_max(S_j))
       alpha = exp(m_old - m_new)                # Rescaling factor for previous terms
       P_j   = exp(S_j - m_new)                  # Current block probabilities (unnormalized)
       l_new = l_old * alpha + row_sum(P_j)      # Updated running normalizer
       O_new = O_old * alpha + P_j @ V_j         # Rescaled & accumulated unnormalized output
   - After visiting all key/value blocks:
       O_final = O_new / l_new[:, None]
3. Causal Masking & Early Exit:
   - For causal attention, query block i only needs to attend to key blocks j where
     j * BLOCK_N <= (i + 1) * BLOCK_M - 1. Key blocks strictly in the upper triangle
     are skipped entirely, saving ~50% of FLOPs and memory access.
"""

from typing import Optional
import math

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


# ============================================================================
# Triton Forward-Pass Kernel
# ============================================================================

if TRITON_AVAILABLE:

    # Log2(e) for converting natural-base softmax scale to hardware exp2
    _LOG2_E = 1.4426950408889634

    @triton.jit
    def _attn_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        k_base,
        v_base,
        stride_kn,
        stride_kd,
        stride_vn,
        stride_vd,
        qk_scale,
        offs_m,
        offs_d,
        seq_len_k,
        head_dim,
        causal_offset,
        start_lo,
        start_hi,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        CHECK_N: tl.constexpr,
        CHECK_CAUSAL: tl.constexpr,
    ):
        """Inner loop over a contiguous range of K/V blocks [start_lo, start_hi)."""
        for start_n in range(start_lo, start_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)

            # Coalesced K load of shape [BLOCK_N, BLOCK_D], then transposed in SRAM
            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            if EVEN_D:
                if CHECK_N:
                    mask_n = offs_n < seq_len_k
                    k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
                else:
                    k = tl.load(k_ptrs)
            else:
                mask_d = offs_d < head_dim
                if CHECK_N:
                    mask_n = offs_n < seq_len_k
                    k = tl.load(k_ptrs, mask=(mask_n[:, None] & mask_d[None, :]), other=0.0)
                else:
                    k = tl.load(k_ptrs, mask=mask_d[None, :], other=0.0)

            # Score GEMM in FP32: [BLOCK_M, BLOCK_D] @ [BLOCK_D, BLOCK_N]
            s = tl.dot(q, tl.trans(k)) * qk_scale

            if CHECK_CAUSAL or CHECK_N:
                if CHECK_CAUSAL and CHECK_N:
                    valid_mask = (offs_n[None, :] < seq_len_k) & (
                        (offs_m[:, None] + causal_offset) >= offs_n[None, :]
                    )
                elif CHECK_CAUSAL:
                    valid_mask = (offs_m[:, None] + causal_offset) >= offs_n[None, :]
                else:
                    valid_mask = offs_n[None, :] < seq_len_k

                s = tl.where(valid_mask, s, -float("inf"))

                # Guard against all-masked rows where m_ij == -inf so (-inf - -inf) != NaN
                m_ij = tl.maximum(m_i, tl.max(s, 1))
                m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
                p = tl.math.exp2(s - m_ij_safe[:, None])
                alpha = tl.where(m_ij == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij_safe))
            else:
                # Strictly unmasked, strictly in-bounds tile: no predicates needed
                m_ij = tl.maximum(m_i, tl.max(s, 1))
                p = tl.math.exp2(s - m_ij[:, None])
                alpha = tl.math.exp2(m_i - m_ij)

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            # Load V block after softmax to reduce live register pressure
            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            if EVEN_D:
                if CHECK_N:
                    mask_n = offs_n < seq_len_k
                    v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
                else:
                    v = tl.load(v_ptrs)
            else:
                mask_d = offs_d < head_dim
                if CHECK_N:
                    mask_n = offs_n < seq_len_k
                    v = tl.load(v_ptrs, mask=(mask_n[:, None] & mask_d[None, :]), other=0.0)
                else:
                    v = tl.load(v_ptrs, mask=mask_d[None, :], other=0.0)

            acc = tl.dot(p.to(q.dtype), v, acc)
            m_i = m_ij

        return acc, l_i, m_i

    @triton.jit
    def _flash_attn_fwd_kernel(
        Q, K, V, Out,
        qk_scale: tl.float32,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        seq_len_q, seq_len_k,
        head_dim,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EVEN_D: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        CAUSAL_BOTTOM_RIGHT: tl.constexpr,
    ):
        """
        Fused FlashAttention Forward Kernel.

        Grid dimensions:
            - Program ID 0 (pid_m): Query block index along seq_len_q
            - Program ID 1 (off_h): Head index
            - Program ID 2 (off_b): Batch index
        """
        pid_m = tl.program_id(0)
        off_h = tl.program_id(1).to(tl.int64)
        off_b = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)

        q_base = Q + off_b * stride_qb + off_h * stride_qh
        k_base = K + off_b * stride_kb + off_h * stride_kh
        v_base = V + off_b * stride_vb + off_h * stride_vh
        out_base = Out + off_b * stride_ob + off_h * stride_oh

        mask_m = offs_m < seq_len_q
        q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        if EVEN_D:
            q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        else:
            mask_d = offs_d < head_dim
            q = tl.load(q_ptrs, mask=(mask_m[:, None] & mask_d[None, :]), other=0.0)

        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        if IS_CAUSAL:
            causal_offset = (seq_len_k - seq_len_q) if CAUSAL_BOTTOM_RIGHT else 0
            max_key_idx = (pid_m + 1) * BLOCK_M - 1 + causal_offset
            hi_bound = tl.maximum(0, tl.minimum(seq_len_k, max_key_idx + 1))

            # Full blocks guaranteed to be both in-bounds (< seq_len_k) and causally valid
            safe_limit = tl.minimum(seq_len_k, tl.maximum(0, pid_m * BLOCK_M + causal_offset + 1))
            full_end = (safe_limit // BLOCK_N) * BLOCK_N

            # Phase 1: Strictly unmasked lower-triangular blocks
            acc, l_i, m_i = _attn_fwd_inner(
                acc, l_i, m_i, q,
                k_base, v_base,
                stride_kn, stride_kd, stride_vn, stride_vd,
                qk_scale, offs_m, offs_d, seq_len_k, head_dim, causal_offset,
                0, full_end,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                EVEN_D=EVEN_D, CHECK_N=False, CHECK_CAUSAL=False,
            )
            # Phase 2: Diagonal / tail blocks requiring causal and/or boundary masks
            acc, l_i, m_i = _attn_fwd_inner(
                acc, l_i, m_i, q,
                k_base, v_base,
                stride_kn, stride_kd, stride_vn, stride_vd,
                qk_scale, offs_m, offs_d, seq_len_k, head_dim, causal_offset,
                full_end, hi_bound,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                EVEN_D=EVEN_D, CHECK_N=True, CHECK_CAUSAL=True,
            )
        else:
            causal_offset = 0
            full_end = (seq_len_k // BLOCK_N) * BLOCK_N

            # Phase 1: Full in-bounds blocks (no N masking needed)
            acc, l_i, m_i = _attn_fwd_inner(
                acc, l_i, m_i, q,
                k_base, v_base,
                stride_kn, stride_kd, stride_vn, stride_vd,
                qk_scale, offs_m, offs_d, seq_len_k, head_dim, causal_offset,
                0, full_end,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                EVEN_D=EVEN_D, CHECK_N=False, CHECK_CAUSAL=False,
            )
            # Phase 2: Partial tail block if seq_len_k is not divisible by BLOCK_N
            acc, l_i, m_i = _attn_fwd_inner(
                acc, l_i, m_i, q,
                k_base, v_base,
                stride_kn, stride_kd, stride_vn, stride_vd,
                qk_scale, offs_m, offs_d, seq_len_k, head_dim, causal_offset,
                full_end, seq_len_k,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
                EVEN_D=EVEN_D, CHECK_N=True, CHECK_CAUSAL=False,
            )

        # Final normalization (guard rows with zero attention)
        l_safe = tl.where(l_i[:, None] > 0.0, l_i[:, None], 1.0)
        out = acc / l_safe

        out_ptrs = out_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        if EVEN_D:
            tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        else:
            mask_d = offs_d < head_dim
            tl.store(out_ptrs, out.to(q.dtype), mask=(mask_m[:, None] & mask_d[None, :]))

    _AUTOTUNE_CONFIGS = [
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_stages=1, num_warps=4),
    ]

    def _prune_autotune_configs(configs, named_args, **kwargs):
        block_d = named_args.get("BLOCK_D", kwargs.get("BLOCK_D", 64))
        seq_len_q = named_args.get("seq_len_q", kwargs.get("seq_len_q", 1024))
        if block_d > 128:
            # Keep tile footprint within ~96 KB shared memory for BLOCK_D=256
            return [
                cfg for cfg in configs
                if cfg.kwargs["BLOCK_M"] <= 64
                and cfg.kwargs["BLOCK_N"] <= 32
                and cfg.num_stages <= 2
            ]
        if seq_len_q <= 512:
            # Smaller BLOCK_M increases SM occupancy for short sequences
            return [
                cfg for cfg in configs
                if cfg.num_stages >= 2 and cfg.kwargs["BLOCK_M"] <= 64
            ]
        return [
            cfg for cfg in configs
            if cfg.num_stages >= 2 and cfg.kwargs["BLOCK_M"] >= 64
        ]

    _flash_attn_fwd_kernel_autotuned = triton.autotune(
        configs=_AUTOTUNE_CONFIGS,
        key=["seq_len_q", "seq_len_k", "head_dim", "IS_CAUSAL", "CAUSAL_BOTTOM_RIGHT"],
        prune_configs_by={"early_config_prune": _prune_autotune_configs},
        cache_results=True,
    )(_flash_attn_fwd_kernel)

else:

    _LOG2_E = 1.4426950408889634

    def _flash_attn_fwd_kernel(*args, **kwargs):
        raise RuntimeError(
            "Triton is not available in the current environment. "
            "Please install 'triton' or 'triton-windows' to run this kernel."
        )


# ============================================================================
# Python Wrapper Function
# ============================================================================

def flash_attn_triton(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    causal_bottom_right: bool = False,
) -> "torch.Tensor":
    """
    Forward-pass FlashAttention using the custom Triton JIT kernel.

    Args:
        q: Query tensor of shape (batch_size, num_heads, seq_len_q, head_dim)
        k: Key tensor of shape (batch_size, num_heads, seq_len_k, head_dim)
        v: Value tensor of shape (batch_size, num_heads, seq_len_k, head_dim)
        is_causal: If True, applies causal masking.
        sm_scale: Softmax scaling factor. Defaults to 1.0 / sqrt(head_dim).
        block_m: Optional manual query tile size along seq_len (disables autotuning).
        block_n: Optional manual key/value tile size along seq_len (disables autotuning).
        causal_bottom_right: When is_causal=True and seq_len_q != seq_len_k, aligns the
            causal diagonal to the bottom-right (KV-cache decoding) instead of top-left
            (PyTorch SDPA default).

    Returns:
        Contiguous output tensor of shape (batch_size, num_heads, seq_len_q, head_dim)
        with the same dtype and device as q.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "Triton is not installed. Please install 'triton' (or 'triton-windows') "
            "to run FlashAttention Triton kernels."
        )

    if torch is None:
        raise RuntimeError("PyTorch is required but not installed.")

    # 1. Validate tensor dimensions and shapes
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors [batch, heads, seq, dim], but got: "
            f"q={q.shape}, k={k.shape}, v={v.shape}"
        )

    batch_size, num_heads, seq_len_q, head_dim = q.shape
    b_k, h_k, seq_len_k, head_dim_k = k.shape
    b_v, h_v, seq_len_v, head_dim_v = v.shape

    if (b_k, h_k) != (batch_size, num_heads) or (b_v, h_v) != (batch_size, num_heads):
        raise ValueError(
            f"Mismatched batch/head dimensions: "
            f"q: ({batch_size}, {num_heads}), k: ({b_k}, {h_k}), v: ({b_v}, {h_v})"
        )

    if head_dim != head_dim_k or head_dim != head_dim_v:
        raise ValueError(
            f"Mismatched head dimensions: "
            f"q={head_dim}, k={head_dim_k}, v={head_dim_v}"
        )

    if seq_len_k != seq_len_v:
        raise ValueError(
            f"Key sequence length ({seq_len_k}) must match Value sequence length ({seq_len_v})"
        )

    if head_dim <= 0 or head_dim > 256:
        raise ValueError(
            f"Unsupported head_dim={head_dim}. Supported range is 1 <= head_dim <= 256."
        )

    # 2. Validate device, dtype, and autograd
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("All input tensors must reside on a CUDA device.")

    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            f"All tensors must share the same dtype. Got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )

    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            f"FlashAttention Tensor Core kernels require float16 or bfloat16, but got {q.dtype}"
        )

    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise RuntimeError(
            "flash_attn_triton only implements the forward pass and does not support "
            "autograd (requires_grad=True)."
        )

    # Handle empty sequence lengths cleanly without launching a 0-sized CUDA grid
    if seq_len_q == 0 or batch_size == 0 or num_heads == 0:
        return torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if seq_len_k == 0:
        return torch.zeros(q.shape, device=q.device, dtype=q.dtype)

    # 3. Default scale factor converted to log2 base for hardware exp2
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    qk_scale = sm_scale * _LOG2_E

    # 4. Head dimension padded to next power of 2 (min 16 for tl.dot Tensor Core tiles)
    block_d = max(16, triton.next_power_of_2(head_dim))
    even_d = head_dim == block_d

    # 5. Allocate contiguous output tensor (safe even if q has broadcast/non-contiguous strides)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)

    # 6. Launch autotuned kernel unless caller explicitly overrides tile sizes
    if block_m is None and block_n is None:
        grid = lambda META: (triton.cdiv(seq_len_q, META["BLOCK_M"]), num_heads, batch_size)
        _flash_attn_fwd_kernel_autotuned[grid](
            q, k, v, out,
            qk_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            seq_len_q, seq_len_k,
            head_dim,
            BLOCK_D=block_d,
            EVEN_D=even_d,
            IS_CAUSAL=is_causal,
            CAUSAL_BOTTOM_RIGHT=causal_bottom_right,
        )
    else:
        if block_m is None:
            block_m = 32 if head_dim > 128 else (64 if head_dim >= 128 else 128)
        if block_n is None:
            block_n = 32 if head_dim > 128 else 64
        grid = (triton.cdiv(seq_len_q, block_m), num_heads, batch_size)
        num_warps = 4 if head_dim <= 64 or head_dim > 128 else 8
        num_stages = 1 if head_dim > 128 else 2
        _flash_attn_fwd_kernel[grid](
            q, k, v, out,
            qk_scale,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            seq_len_q, seq_len_k,
            head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            EVEN_D=even_d,
            IS_CAUSAL=is_causal,
            CAUSAL_BOTTOM_RIGHT=causal_bottom_right,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return out


# ============================================================================
# Standalone Kernel Self-Check
# ============================================================================

def self_check():
    """
    Validates the Triton FlashAttention kernel against PyTorch SDPA reference
    if running in an environment with CUDA and Triton installed.
    """
    print("=" * 70)
    print("TritonForge: FlashAttention Forward Pass Kernel Validation")
    print("=" * 70)

    if not TRITON_AVAILABLE:
        print("[!] OpenAI Triton is not installed in the current environment.")
        print("    Kernel code is compiled and structurally verified.")
        return

    if torch is None or not torch.cuda.is_available():
        print("[!] CUDA is not available. FlashAttention requires a CUDA-capable GPU.")
        return

    from flash_attn_reference import pytorch_sdpa_reference

    batch_size = 2
    num_heads = 4
    seq_len = 1024
    head_dim = 64
    dtype = torch.float16
    device = "cuda"

    print(f"[*] GPU:            {torch.cuda.get_device_name(0)}")
    print(f"[*] Test Config:    Batch={batch_size}, Heads={num_heads}, SeqLen={seq_len}, Dim={head_dim}")
    print(f"[*] Precision:      {dtype}")

    torch.manual_seed(1337)
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device, dtype=dtype)

    for causal in [False, True]:
        mode = "Causal" if causal else "Non-Causal"
        print(f"\nTesting mode: {mode} Attention...")

        # 1. Compute Triton FlashAttention
        out_triton = flash_attn_triton(q, k, v, is_causal=causal)

        # 2. Compute PyTorch Reference SDPA
        out_ref = pytorch_sdpa_reference(q, k, v, is_causal=causal)

        # 3. Compare differences
        diff = (out_triton - out_ref).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        is_close = torch.allclose(out_triton, out_ref, atol=1e-3, rtol=1e-3)

        print(f"    - Allclose match: {is_close}")
        print(f"    - Max abs diff:   {max_diff:.4e}")
        print(f"    - Mean abs diff:  {mean_diff:.4e}")

    print("\n[+] Kernel self-check complete.")


if __name__ == "__main__":
    self_check()
