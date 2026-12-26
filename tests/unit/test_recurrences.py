# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""The chunked gated delta rule is ``mlx-lm``'s own, rearranged (MEMORY.md D-077).

A1's Qwen3.5 cell stopped at its first step: ``mlx-lm`` runs the rule as a Metal
kernel, which MLX cannot differentiate. MRound tunes through the chunked form of
:mod:`mround.pipeline.recurrences` instead, and that is only right if it is the
same function: its outputs, the state it hands on and its gradients are held
here to ``mlx-lm``'s loop over the tokens, which is the rule as ``mlx-lm`` writes
it, both on the CPU stream. The chunked form is matrix products, and a Mac's
GPU rounds the inputs of a float32 product to a relative error of 8.5e-4
(DOCUMENTATION.md section 5.1) where the loop's multiplying and summing is exact
to float32 rounding; the arithmetic is what is held here, and how far the GPU's
products move a real model is for ``support_matrix.py --stage recurrence`` to
measure. Then the patch itself: put into the model's own module while MRound
holds it, for the models that use the rule and no others, and taken out on
every path. The block loop runs on the default device, the GPU on a Mac, as a
cell does.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

mx = pytest.importorskip("mlx.core", reason="the rule runs in MLX")
gated_delta = pytest.importorskip("mlx_lm.models.gated_delta", reason="mlx-lm's own rule")

from mround.pipeline import recurrences  # noqa: E402

# Sizes like a Qwen3.5 linear attention layer's, shrunk: twice as many value heads
# as key heads, and a length that is no multiple of either chunk.
BATCH, LENGTH, KEY_HEADS, VALUE_HEADS, KEY_DIMS, VALUE_DIMS = 2, 150, 2, 4, 16, 8


def _inputs(*, decay: tuple[float, float] = (-4.0, 1.0)) -> dict[str, Any]:
    """Queries and keys normalized as the model normalizes them, and the rest random."""
    mx.random.seed(0)
    scale = KEY_DIMS**-0.5
    q = mx.random.normal((BATCH, LENGTH, KEY_HEADS, KEY_DIMS))
    k = mx.random.normal((BATCH, LENGTH, KEY_HEADS, KEY_DIMS))
    return {
        "q": (scale**2) * mx.fast.rms_norm(q, None, 1e-6),
        "k": scale * mx.fast.rms_norm(k, None, 1e-6),
        "v": mx.random.normal((BATCH, LENGTH, VALUE_HEADS, VALUE_DIMS)),
        "a": mx.random.normal((BATCH, LENGTH, VALUE_HEADS)),
        "b": mx.random.normal((BATCH, LENGTH, VALUE_HEADS)),
        "A_log": mx.random.uniform(decay[0], decay[1], (VALUE_HEADS,)),
        "dt_bias": mx.random.normal((VALUE_HEADS,)),
        "state": 0.1 * mx.random.normal((BATCH, VALUE_HEADS, VALUE_DIMS, KEY_DIMS)),
    }


def _gap(one: Any, other: Any) -> float:
    """Largest difference, relative to the largest magnitude."""
    return float(mx.max(mx.abs(one - other)) / mx.maximum(mx.max(mx.abs(one)), 1e-30))


def _theirs(inputs: dict[str, Any]) -> Any:
    return gated_delta.gated_delta_update(**inputs, use_kernel=False)


def _ours(inputs: dict[str, Any]) -> Any:
    return recurrences._chunked_update(gated_delta.gated_delta_update)(**inputs)


@pytest.fixture
def on_the_cpu() -> Iterator[None]:
    """The CPU stream for one test, where a float32 product is exact to float32."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


@pytest.mark.usefixtures("on_the_cpu")
class TestTheRule:
    @pytest.mark.parametrize("chunk", [16, 64, 256])
    def test_outputs_and_state_are_mlx_lm_s(
        self, chunk: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inputs = _inputs()
        real = recurrences.gated_delta_chunked

        def at_chunk(*args: Any, **kwargs: Any) -> Any:
            return real(*args, **kwargs, chunk=chunk)

        monkeypatch.setattr(recurrences, "gated_delta_chunked", at_chunk)
        expected, expected_state = _theirs(inputs)
        produced, state = _ours(inputs)
        assert produced.shape == expected.shape
        assert produced.dtype == expected.dtype
        assert _gap(expected, produced) < 1e-5
        assert _gap(expected_state, state) < 1e-5

    def test_the_gradients_are_mlx_lm_s(self) -> None:
        inputs = _inputs()
        names = ("q", "k", "v", "a", "b", "A_log", "dt_bias", "state")

        def loss(update: Any) -> Any:
            def of(*values: Any) -> Any:
                produced, state = update(dict(zip(names, values, strict=True)))
                return mx.sum(produced * produced) + mx.sum(state * state)

            return of

        argnums = tuple(range(len(names)))
        values = [inputs[name] for name in names]
        expected = mx.grad(loss(_theirs), argnums=argnums)(*values)
        produced = mx.grad(loss(_ours), argnums=argnums)(*values)
        for name, one, other in zip(names, expected, produced, strict=True):
            assert _gap(one, other) < 1e-4, name

    def test_a_decay_that_underflows_stays_finite(self) -> None:
        # exp(A_log) in the thousands: every decay is exp of minus thousands,
        # zero in float32, whose logarithm a chunked form must never take.
        inputs = _inputs(decay=(7.0, 8.0))
        expected, expected_state = _theirs(inputs)
        produced, state = _ours(inputs)
        assert bool(mx.all(mx.isfinite(produced)))
        assert bool(mx.all(mx.isfinite(state)))
        assert _gap(expected, produced) < 1e-5
        assert _gap(expected_state, state) < 1e-5

    def test_keys_that_repeat_with_no_decay_stay_exact(self) -> None:
        # Every key the same, every write whole, nothing decaying: the
        # triangular system's lower part all ones, where a series for its
        # inverse grows past float32 within a chunk of 64 (D-077).
        inputs = _inputs()
        same = inputs["k"][:, :1]
        inputs.update(
            k=mx.broadcast_to(same, inputs["k"].shape),
            b=mx.full(inputs["b"].shape, 12.0),
            A_log=mx.full(inputs["A_log"].shape, -12.0),
        )
        expected, expected_state = _theirs(inputs)
        produced, state = _ours(inputs)
        assert bool(mx.all(mx.isfinite(produced)))
        assert _gap(expected, produced) < 1e-4
        assert _gap(expected_state, state) < 1e-4

    def test_no_state_starts_from_zero(self) -> None:
        inputs = {**_inputs(), "state": None}
        expected, _ = _theirs(inputs)
        produced, _ = _ours(inputs)
        assert _gap(expected, produced) < 1e-5

    def test_a_mask_goes_to_mlx_lm_s_own_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuses(*_: Any, **__: Any) -> None:
            msg = "the chunked form takes no mask"
            raise AssertionError(msg)

        monkeypatch.setattr(recurrences, "gated_delta_chunked", refuses)
        mask = mx.array([[True] * (LENGTH - 5) + [False] * 5] * BATCH)
        inputs = {**_inputs(), "mask": mask}
        expected, _ = _theirs(inputs)
        produced, _ = _ours(inputs)
        assert _gap(expected, produced) == 0.0


def _qwen3_5() -> Any:
    qwen3_5 = pytest.importorskip("mlx_lm.models.qwen3_5", reason="an mlx-lm architecture")
    mx.random.seed(0)
    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 64,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
        "head_dim": 16,
        "tie_word_embeddings": True,
    }
    model = qwen3_5.Model(
        qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text})
    )
    mx.eval(model.parameters())
    return model


def _llama() -> Any:
    llama = pytest.importorskip("mlx_lm.models.llama", reason="an mlx-lm architecture")
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=64,
            num_key_value_heads=1,
        )
    )
    mx.eval(model.parameters())
    return model


@pytest.mark.usefixtures("on_the_cpu")
class TestThePatch:
    def test_a_qwen3_5_model_s_rule_runs_chunked_inside_and_mlx_lm_s_after(self) -> None:
        model = _qwen3_5()
        home = sys.modules["mlx_lm.models.qwen3_5"]
        original = gated_delta.gated_delta_update
        with recurrences.differentiable_recurrences(model) as chunked:
            # Qwen3.5's own module, and Qwen3-Next's, whose layers it borrows.
            assert "mlx_lm.models.qwen3_5" in chunked
            assert home.gated_delta_update is not original
        assert home.gated_delta_update is original
        assert all(sys.modules[name].gated_delta_update is original for name in chunked)

    def test_the_rule_is_put_back_when_the_run_fails(self) -> None:
        model = _qwen3_5()
        home = sys.modules["mlx_lm.models.qwen3_5"]
        msg = "a block failed"
        with (
            pytest.raises(RuntimeError, match=msg),
            recurrences.differentiable_recurrences(model),
        ):
            raise RuntimeError(msg)
        assert home.gated_delta_update is gated_delta.gated_delta_update

    def test_a_model_without_the_rule_is_left_alone(self) -> None:
        with recurrences.differentiable_recurrences(_llama()) as chunked:
            assert chunked == []

    def test_the_model_s_output_is_the_same_either_way(self) -> None:
        model = _qwen3_5()
        mx.random.seed(2)
        tokens = mx.random.randint(0, 64, (2, 70))
        expected = model(tokens)
        with recurrences.differentiable_recurrences(model):
            produced = model(tokens)
        assert _gap(expected, produced) < 1e-5


class TestTheBlockLoop:
    def test_a_qwen3_5_run_tunes_through_the_chunked_rule_and_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.pipeline import runner  # noqa: PLC0415
        from mround.schemes import QuantScheme, Symmetry, TuningConfig  # noqa: PLC0415

        calls: list[int] = []
        real = recurrences.gated_delta_chunked

        def counted(*args: Any, **kwargs: Any) -> Any:
            calls.append(args[0].shape[1])
            return real(*args, **kwargs)

        monkeypatch.setattr(recurrences, "gated_delta_chunked", counted)
        model = _qwen3_5()
        scheme = QuantScheme(bits=4, group_size=32, symmetry=Symmetry.SYMMETRIC)
        tuning = TuningConfig(iters=2, n_samples=4, seq_len=16, batch_size=2)
        mx.random.seed(1)
        batches = [mx.random.randint(0, 64, (2, 16)) for _ in range(2)]
        summary, _ = runner.QuantizationRunner(scheme, tuning).run(model, batches)
        assert "mlx_lm.models.qwen3_5" in summary.chunked_recurrences
        assert calls, "the linear attention blocks were tuned through the chunked rule"
        assert set(calls) == {16}
        assert sys.modules["mlx_lm.models.qwen3_5"].gated_delta_update is (
            gated_delta.gated_delta_update
        )
