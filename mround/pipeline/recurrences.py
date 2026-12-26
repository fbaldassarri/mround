# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""A differentiable gated delta rule, for the blocks that run one as a kernel.

Qwen3.5's linear attention layers keep a state that every token updates by the
gated delta rule, and ``mlx-lm`` runs that rule as a Metal kernel of its own.
MLX cannot differentiate such a kernel: A1's Qwen3.5 cell stopped at its first
step with ``[Primitive::vjp] Not implemented for CustomKernel`` (MEMORY.md
D-077). ``mlx-lm``'s own fallback, used in training mode and off the GPU, loops
over the tokens one at a time, and a backward through it keeps every step's
state: at 2,048 tokens and a batch of eight, about 80 GB for one layer.

While MRound tunes, so differentiates through the blocks, the rule runs here
instead, in its chunked form: the tokens in chunks of :data:`CHUNK`, each chunk
solved from the state at its start, and the state carried from chunk to chunk,
32 times at 2,048 tokens where the loop carries it 2,048 times. It is the same
arithmetic rearranged, checked against ``mlx-lm``'s own loop in its outputs, its
final state and its gradients, to float32 rounding, in
tests/unit/test_recurrences.py.

The rule, for each head, with the state ``S`` mapping keys to values::

    S_t = g_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T,    y_t = S_t q_t

Within a chunk, write ``G_ij`` for the decay from token ``j`` to token ``i``,
the product of ``g`` over ``j < m <= i``, and ``u_t`` for the correction token
``t`` writes into the state, ``b_t (v_t - g_t S_{t-1} k_t)``. Unrolling the
state from ``S_0``, the one before the chunk, makes the corrections the solution
of one triangular system, and the outputs and the next state products of it::

    (I + A) U = diag(b) V - diag(b G_0) K S_0^T,    A_ij = b_i G_ij k_i . k_j  (i > j)
    Y = diag(G_0) Q S_0^T + (G * Q K^T, lower triangle) U
    S_C = G_C0 S_0 + U^T diag(G_Cj) K

where ``G_0`` holds each token's decay from the chunk's start. Everything but
``S_0`` is known for every chunk at once, so the triangular systems of all the
chunks are inverted in one call, LAPACK's, on the CPU stream, exact to float32
and stable, with its gradient written out since MLX has none; only the state
waits for the chunk before. A series in ``-A`` would invert the system with
matrix products alone, and is exact in exact arithmetic, but its terms grow
combinatorially when ``A`` is close to ones below the diagonal: on Qwen3.5's own
activations it turned the outputs into not a number by the fourth chunk.

Only the form ``mlx-lm`` uses for Qwen3.5 is replaced: one decay per head and no
mask, which is what a calibration batch hands every linear attention block. A
call with a mask or with a decay per key dimension goes to ``mlx-lm``'s own
loop, which differentiates, at its cost. Nothing here runs outside a tuning or
a scoring backward: :func:`differentiable_recurrences` puts the chunked form in
the model's own modules while MRound holds them and takes it out on every path,
so the checkpoint's inference runs the kernel as ``mlx-lm`` ships it.
"""

from __future__ import annotations

import contextlib
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    import mlx.core as mx
    from mlx import nn

__all__ = ["CHUNK", "differentiable_recurrences", "gated_delta_chunked"]

# Tokens per chunk. The inverse takes one factor per doubling up to it, so a
# shorter chunk takes fewer matrix products per chunk and more chunks; 64 is the
# length the published chunked kernels of this rule use.
CHUNK: int = 64


def gated_delta_chunked(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_g: mx.array,
    beta: mx.array,
    state: mx.array,
    *,
    chunk: int = CHUNK,
) -> tuple[mx.array, mx.array]:
    """The gated delta rule over a whole sequence, a chunk at a time.

    Shapes are ``mlx-lm``'s: ``q`` and ``k`` ``[B, T, Hk, Dk]``, ``v``
    ``[B, T, Hv, Dv]``, ``log_g`` and ``beta`` ``[B, T, Hv]``, ``state``
    ``[B, Hv, Dv, Dk]``, with ``Hv`` a multiple of ``Hk``. The decay comes as
    its logarithm, which is what the model computes before exponentiating it
    and what the chunk's products of decays are sums of, so that a decay that
    underflows to zero cannot become a logarithm of zero.

    Everything inside a chunk but the state it starts from is computed for
    every chunk at once; only the state is carried from one to the next. The
    sequence is padded at its end to whole chunks with tokens that write
    nothing and decay nothing, and their outputs are dropped.

    Returns:
        The outputs ``[B, T, Hv, Dv]`` in ``q``'s dtype, and the state after the
        last token in float32, as ``mlx-lm`` returns them.
    """
    import mlx.core as mx  # noqa: PLC0415

    batch, length, key_heads, _ = q.shape
    value_heads, value_dims = v.shape[-2:]
    if value_heads > key_heads:
        q = mx.repeat(q, value_heads // key_heads, -2)
        k = mx.repeat(k, value_heads // key_heads, -2)
    dtype = q.dtype
    pad = (-length) % chunk

    def chunked(x: mx.array) -> mx.array:
        """``[B, T, H, ...]`` as ``[B, H, chunks, chunk, ...]``, float32, padded."""
        x = x.astype(mx.float32)
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2))
        x = mx.moveaxis(x, 2, 1)
        return x.reshape(*x.shape[:2], -1, chunk, *x.shape[3:])

    queries, keys, values = chunked(q), chunked(k), chunked(v)
    rates, decays = chunked(beta), chunked(log_g)

    # Each token's decay from its chunk's start, as a logarithm; the decay
    # between two tokens is a difference of two of these, taken only where it
    # is one, on and below the diagonal, so that exp never sees a positive one.
    decayed = mx.cumsum(decays, axis=-1)
    rows, columns = mx.arange(chunk)[:, None], mx.arange(chunk)[None, :]
    within, below = rows >= columns, rows > columns
    pairs = decayed[..., :, None] - decayed[..., None, :]
    between = mx.where(within, mx.exp(mx.where(within, pairs, 0.0)), 0.0)
    from_start = mx.exp(decayed)

    system = mx.where(below, rates[..., :, None] * between * (keys @ keys.swapaxes(-1, -2)), 0.0)
    inverse = _triangular_inverse(mx.eye(chunk) + system)
    # The corrections are these two, less the second applied to the state the
    # chunk starts from, which is the one thing that waits for the chunk before.
    from_values = inverse @ (rates[..., None] * values)
    from_state = inverse @ ((rates * from_start)[..., None] * keys)
    attention = mx.where(within, between * (queries @ keys.swapaxes(-1, -2)), 0.0)
    carried = mx.exp(decayed[..., -1:] - decayed)[..., None]
    whole = mx.exp(decayed[..., -1])[..., None, None]

    current = state.astype(mx.float32)
    outputs = []
    for index in range(queries.shape[2]):
        prior = current.swapaxes(-1, -2)
        corrections = from_values[:, :, index] - from_state[:, :, index] @ prior
        outputs.append(
            from_start[:, :, index, :, None] * (queries[:, :, index] @ prior)
            + attention[:, :, index] @ corrections
        )
        current = (
            whole[:, :, index] * current
            + (corrections * carried[:, :, index]).swapaxes(-1, -2) @ keys[:, :, index]
        )

    produced = mx.stack(outputs, axis=2).reshape(batch, value_heads, -1, value_dims)
    return mx.moveaxis(produced[:, :, :length], 1, 2).astype(dtype), current


def _triangular_inverse_type() -> Any:
    """The inverse of a lower triangular matrix, with the gradient MLX lacks.

    The forward is LAPACK's on the CPU stream, exact to float32 and stable
    whatever the matrix; MLX has no gradient for it (``[Primitive::vjp] Not
    implemented for Inverse``), so the gradient is written out: for
    ``T = M^-1``, ``dL/dM = -T^T (dL/dT) T^T``. A series in the strictly lower
    part, the other way to an exact inverse, is unstable: on Qwen3.5's own
    activations its terms grew past float32 and the outputs were not a number
    by the fourth chunk of 64 (MEMORY.md D-077).
    """
    import mlx.core as mx  # noqa: PLC0415

    def forward(matrix: mx.array) -> mx.array:
        return mx.linalg.tri_inv(matrix, upper=False, stream=mx.cpu)

    def gradient(_: Any, cotangent: mx.array, output: mx.array) -> tuple[mx.array]:
        transposed = output.swapaxes(-1, -2)
        return (-(transposed @ cotangent @ transposed),)

    inverse = mx.custom_function(forward)
    inverse.vjp(gradient)
    return inverse


_INVERSE: Any = None


def _triangular_inverse(matrix: mx.array) -> mx.array:
    """See :func:`_triangular_inverse_type`; built on first use, as MLX is imported."""
    global _INVERSE  # noqa: PLW0603
    if _INVERSE is None:
        _INVERSE = _triangular_inverse_type()
    result: mx.array = _INVERSE(matrix)
    return result


def _chunked_update(original: Any) -> Any:
    """``gated_delta_update``'s signature, chunked where :func:`gated_delta_chunked` applies."""

    def update(
        q: mx.array,
        k: mx.array,
        v: mx.array,
        a: mx.array,
        b: mx.array,
        A_log: mx.array,  # noqa: N803, the model's own name for it
        dt_bias: mx.array,
        state: mx.array | None = None,
        mask: mx.array | None = None,
        use_kernel: bool = True,  # noqa: ARG001, the kernel is what is replaced
    ) -> tuple[mx.array, mx.array]:
        import mlx.core as mx  # noqa: PLC0415
        from mlx import nn as nn_  # noqa: PLC0415

        # The decay the model computes, exp(-exp(A_log) softplus(a + dt_bias)),
        # kept as its logarithm.
        log_g = -mx.exp(A_log.astype(mx.float32)) * nn_.softplus(a + dt_bias)
        if mask is not None or log_g.ndim != 3:  # noqa: PLR2004
            fallback: tuple[mx.array, mx.array] = original(
                q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=False
            )
            return fallback
        if state is None:
            batch, _, _, key_dims = q.shape
            value_heads, value_dims = v.shape[-2:]
            state = mx.zeros((batch, value_heads, value_dims, key_dims), dtype=mx.float32)
        return gated_delta_chunked(q, k, v, log_g, mx.sigmoid(b), state)

    return update


@contextlib.contextmanager
def differentiable_recurrences(model: nn.Module) -> Iterator[list[str]]:
    """Run every gated delta rule of ``model`` chunked while inside.

    The modules that define ``model``'s layers are found from the layers
    themselves, so a model that uses the rule from another model's module, as
    Qwen3.5's mixture of experts uses Qwen3.5's, is covered, and a model that
    does not use it is left alone. A module is replaced only where it calls
    ``mlx-lm``'s own ``gated_delta_update``; it is put back on every path.

    Yields:
        The names of the modules whose rule runs chunked, empty for a model
        with no such layer or an ``mlx-lm`` without the rule.
    """
    try:
        from mlx_lm.models import gated_delta  # noqa: PLC0415
    except ImportError:
        yield []
        return
    original = gated_delta.gated_delta_update
    homes = {type(module).__module__ for _, module in model.named_modules()}
    patched = [
        sys.modules[name]
        for name in sorted(homes)
        if name in sys.modules
        and getattr(sys.modules[name], "gated_delta_update", None) is original
    ]
    chunked = _chunked_update(original)
    for home in patched:
        home.gated_delta_update = chunked  # type: ignore[attr-defined]
    try:
        yield [home.__name__ for home in patched]
    finally:
        for home in patched:
            home.gated_delta_update = original  # type: ignore[attr-defined]
