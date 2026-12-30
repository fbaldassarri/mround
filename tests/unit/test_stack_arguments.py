# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""Every block is handed its own arguments, recorded in one pass (MEMORY.md D-070).

A1's probe found two of the twenty families handing some blocks another mask
than block zero's (log0385): Qwen3.5's linear attention layers get none and its
full attention layers the causal mask, LFM2's convolution layers none and its
attention layers the causal mask. Gemma 3 does the same with a sliding window
once a sequence is longer than the window. The block loop handed every block
block zero's arguments, which for the full attention layers of the first two
is no mask at all, attention in both directions.

These tests run ``mlx-lm``'s own architectures at a tiny size, so the masks are
the ones those models build: the recording is held to what each block is handed
when captured on its own, the block loop's propagation to what the model hands
the next block, and the refusals to loops the recording cannot stand in for.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest

mx = pytest.importorskip("mlx.core", reason="capture runs MLX models")

from mlx import nn  # noqa: E402

from mround.exceptions import ArchitectureError  # noqa: E402
from mround.pipeline import blocks  # noqa: E402

VOCAB = 64


def _evaluated(model: Any) -> Any:
    mx.eval(model.parameters())
    return model


def _llama() -> Any:
    llama = pytest.importorskip("mlx_lm.models.llama", reason="an mlx-lm architecture")
    mx.random.seed(0)
    return _evaluated(
        llama.Model(
            llama.ModelArgs(
                model_type="llama",
                hidden_size=32,
                num_hidden_layers=3,
                intermediate_size=64,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=VOCAB,
                num_key_value_heads=1,
            )
        )
    )


def _lfm2() -> Any:
    lfm2 = pytest.importorskip("mlx_lm.models.lfm2", reason="an mlx-lm architecture")
    mx.random.seed(0)
    return _evaluated(
        lfm2.Model(
            lfm2.ModelArgs(
                model_type="lfm2",
                vocab_size=VOCAB,
                hidden_size=32,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=1,
                max_position_embeddings=128,
                norm_eps=1e-5,
                conv_bias=False,
                conv_L_cache=3,
                block_dim=32,
                block_ff_dim=64,
                block_multiple_of=16,
                block_ffn_dim_multiplier=1.0,
                block_auto_adjust_ff_dim=False,
                layer_types=["conv", "full_attention", "conv", "full_attention"],
            )
        )
    )


def _gemma3(window: int = 8) -> Any:
    gemma3 = pytest.importorskip("mlx_lm.models.gemma3_text", reason="an mlx-lm architecture")
    mx.random.seed(0)
    return _evaluated(
        gemma3.Model(
            gemma3.ModelArgs(
                model_type="gemma3_text",
                hidden_size=32,
                num_hidden_layers=4,
                intermediate_size=64,
                num_attention_heads=2,
                head_dim=16,
                vocab_size=VOCAB,
                num_key_value_heads=1,
                sliding_window=window,
                sliding_window_pattern=2,
                max_position_embeddings=128,
                query_pre_attn_scalar=16,
            )
        )
    )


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
        "vocab_size": VOCAB,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
        "head_dim": 16,
        "tie_word_embeddings": True,
    }
    return _evaluated(
        qwen3_5.Model(qwen3_5.ModelArgs.from_dict({"model_type": "qwen3_5", "text_config": text}))
    )


def _batches(seq_len: int = 24, count: int = 2) -> list[Any]:
    mx.random.seed(1)
    return [mx.random.randint(0, VOCAB, (2, seq_len)) for _ in range(count)]


def _mask_of(stack: blocks.StackArguments, index: int) -> Any:
    """The mask a block is handed, whether positionally or by keyword."""
    if stack.args[index][0]:
        return stack.args[index][0][0]
    return stack.kwargs[index][0]["mask"]


class TestRecording:
    @pytest.mark.parametrize("build", [_llama, _lfm2, _gemma3, _qwen3_5])
    def test_each_block_s_record_is_what_it_is_handed_when_captured_alone(self, build: Any) -> None:
        model = build()
        stack_blocks = blocks.discover_blocks(model)
        batches = _batches()
        stack = blocks.capture_stack_arguments(model, stack_blocks, batches)
        for block in stack_blocks:
            alone = blocks.capture_block_inputs(model, block, batches, with_outputs=False)
            for batch in range(len(batches)):
                assert blocks.same_argument(
                    mx,
                    (alone.args[batch], alone.kwargs[batch]),
                    (stack.args[block.index][batch], stack.kwargs[block.index][batch]),
                ), (block.name, batch)
            if block.index == 0:
                assert all(
                    blocks.same_argument(mx, a, b)
                    for a, b in zip(alone.inputs, stack.inputs, strict=True)
                )

    def test_a_model_of_one_kind_of_layer_hands_every_block_the_same(self) -> None:
        model = _llama()
        stack = blocks.capture_stack_arguments(model, blocks.discover_blocks(model), _batches())
        assert stack.own() == []

    def test_lfm2_s_attention_layers_get_the_causal_mask_its_convolutions_none(self) -> None:
        model = _lfm2()
        stack = blocks.capture_stack_arguments(model, blocks.discover_blocks(model), _batches())
        assert stack.own() == [1, 3]
        assert [_mask_of(stack, index) for index in range(4)] == [None, "causal", None, "causal"]

    def test_qwen3_5_s_full_attention_layers_get_the_causal_mask_the_rest_none(self) -> None:
        model = _qwen3_5()
        stack = blocks.capture_stack_arguments(model, blocks.discover_blocks(model), _batches())
        assert stack.own() == [1, 3]
        assert [_mask_of(stack, index) for index in range(4)] == [None, "causal", None, "causal"]

    def test_gemma3_s_local_layers_get_a_window_once_a_sequence_is_longer(self) -> None:
        model = _gemma3(window=8)
        stack = blocks.capture_stack_arguments(
            model, blocks.discover_blocks(model), _batches(seq_len=24)
        )
        assert stack.own() == [1, 3]
        local = _mask_of(stack, 0)
        assert isinstance(local, mx.array)
        assert tuple(local.shape) == (24, 24)
        assert _mask_of(stack, 1) == "causal"

    def test_within_the_window_every_layer_gets_the_causal_mask(self) -> None:
        # Why the probe at 256 tokens saw Gemma 3's 512 token window as nothing.
        model = _gemma3(window=32)
        stack = blocks.capture_stack_arguments(
            model, blocks.discover_blocks(model), _batches(seq_len=24)
        )
        assert stack.own() == []

    def test_the_blocks_are_put_back(self) -> None:
        model = _lfm2()
        stack_blocks = blocks.discover_blocks(model)
        before = [block.module for block in stack_blocks]
        blocks.capture_stack_arguments(model, stack_blocks, _batches())
        assert [block.module for block in blocks.discover_blocks(model)] == before


class TestPropagation:
    """What the block loop computes with a block's own arguments, and with block zero's."""

    def test_each_block_s_output_is_what_the_model_hands_the_next(self) -> None:
        model = _qwen3_5()
        stack_blocks = blocks.discover_blocks(model)
        batches = _batches(count=1)
        stack = blocks.capture_stack_arguments(model, stack_blocks, batches)
        for block, following in itertools.pairwise(stack_blocks):
            received = blocks.capture_block_inputs(model, block, batches, with_outputs=False)
            produced = blocks.apply_block(
                block.module,
                blocks.ActivationCache(
                    inputs=received.inputs,
                    outputs=[],
                    args=stack.args[block.index],
                    kwargs=stack.kwargs[block.index],
                ),
            )
            handed = blocks.capture_block_inputs(model, following, batches, with_outputs=False)
            assert bool(mx.array_equal(produced[0], handed.inputs[0])), block.name

    def test_with_block_zero_s_a_full_attention_layer_attends_both_ways(self) -> None:
        # The defect the recording fixes: block zero hands no mask, and a full
        # attention layer run without one sees the tokens after each token.
        model = _qwen3_5()
        stack_blocks = blocks.discover_blocks(model)
        batches = _batches(count=1)
        stack = blocks.capture_stack_arguments(model, stack_blocks, batches)
        full = stack_blocks[1]
        received = blocks.capture_block_inputs(model, full, batches, with_outputs=False)
        handed = blocks.capture_block_inputs(model, stack_blocks[2], batches, with_outputs=False)
        borrowed = blocks.apply_block(
            full.module,
            blocks.ActivationCache(
                inputs=received.inputs, outputs=[], args=stack.args[0], kwargs=stack.kwargs[0]
            ),
        )
        gap = float(mx.abs(borrowed[0].astype(mx.float32) - handed.inputs[0]).max())
        assert gap > 1e-3


class TestTheBlockLoop:
    @pytest.mark.parametrize("build", [_lfm2, _qwen3_5])
    def test_a_run_tunes_every_block_and_names_those_given_their_own(self, build: Any) -> None:
        from mround.pipeline import runner  # noqa: PLC0415
        from mround.schemes import QuantScheme, Symmetry, TuningConfig  # noqa: PLC0415

        model = build()
        names = [block.name for block in blocks.discover_blocks(model)]
        scheme = QuantScheme(bits=4, group_size=32, symmetry=Symmetry.SYMMETRIC)
        tuning = TuningConfig(iters=2, n_samples=4, seq_len=16, batch_size=2)
        summary, _ = runner.QuantizationRunner(scheme, tuning).run(model, _batches(seq_len=16))
        assert len(summary.blocks) == len(names)
        assert summary.own_arguments == (names[1], names[3])


class _Block(nn.Module):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def __call__(self, hidden: Any, mask: Any = None, extra: Any = None) -> Any:  # noqa: ARG002
        return self.proj(hidden)


class _Model(nn.Module):  # type: ignore[misc]
    """A stack of three blocks run by whatever loop a test gives it."""

    def __init__(self, loop: Any) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.layers = [_Block() for _ in range(3)]
        self.loop = loop

    def __call__(self, tokens: Any) -> Any:
        return self.loop(self, self.embed(tokens))


def _plain(model: Any, hidden: Any) -> Any:
    for layer in model.layers:
        hidden = layer(hidden, "causal")
    return hidden


def _scaled(model: Any, hidden: Any) -> Any:
    for layer in model.layers:
        hidden = layer(hidden, "causal") * 2
    return hidden


def _computed(model: Any, hidden: Any) -> Any:
    for layer in model.layers:
        hidden = layer(hidden, "causal", extra=hidden.mean())
    return hidden


def _twice(model: Any, hidden: Any) -> Any:
    for layer in (model.layers[0], model.layers[0], model.layers[1], model.layers[2]):
        hidden = layer(hidden, "causal")
    return hidden


def _pairs(model: Any, hidden: Any) -> Any:
    carried = None
    for layer in model.layers:
        hidden, carried = layer(hidden, carried)
    return hidden


def _toy(loop: Any) -> tuple[Any, list[blocks.BlockRef]]:
    mx.random.seed(0)
    model = _evaluated(_Model(loop))
    return model, blocks.discover_blocks(model)


TOKENS = [mx.zeros((3, 5), dtype=mx.int32)]


class TestRefusals:
    def test_a_plain_loop_is_recorded(self) -> None:
        model, stack_blocks = _toy(_plain)
        stack = blocks.capture_stack_arguments(model, stack_blocks, TOKENS)
        assert stack.own() == []
        assert stack.args[2][0] == ("causal",)

    def test_a_loop_that_changes_the_stream_between_blocks(self) -> None:
        model, stack_blocks = _toy(_scaled)
        with pytest.raises(ArchitectureError, match="changes the stream between its blocks"):
            blocks.capture_stack_arguments(model, stack_blocks, TOKENS)

    def test_an_argument_computed_from_the_hidden_states(self) -> None:
        model, stack_blocks = _toy(_computed)
        with pytest.raises(ArchitectureError, match=r"layers\.1'.* changes with the hidden"):
            blocks.capture_stack_arguments(model, stack_blocks, TOKENS)

    def test_a_block_run_twice(self) -> None:
        model, stack_blocks = _toy(_twice)
        with pytest.raises(ArchitectureError, match=r"in the order \[0, 0, 1, 2\]"):
            blocks.capture_stack_arguments(model, stack_blocks, TOKENS)

    def test_a_loop_that_needs_more_than_a_hidden_state_back(self) -> None:
        model, stack_blocks = _toy(_pairs)
        with pytest.raises(ArchitectureError, match="standing in as a pass through"):
            blocks.capture_stack_arguments(model, stack_blocks, TOKENS)

    def test_the_blocks_are_put_back_after_a_refusal(self) -> None:
        model, stack_blocks = _toy(_computed)
        before = [block.module for block in stack_blocks]
        with pytest.raises(ArchitectureError):
            blocks.capture_stack_arguments(model, stack_blocks, TOKENS)
        assert [block.module for block in blocks.discover_blocks(model)] == before


class TestSameArgument:
    def test_arrays_by_shape_dtype_and_value(self) -> None:
        one = mx.array([[1.0, 2.0]])
        assert blocks.same_argument(mx, one, mx.array([[1.0, 2.0]]))
        assert not blocks.same_argument(mx, one, mx.array([[1.0, 3.0]]))
        assert not blocks.same_argument(mx, one, mx.array([1.0, 2.0]))
        assert not blocks.same_argument(mx, one, one.astype(mx.float16))
        assert not blocks.same_argument(mx, one, "causal")

    def test_not_a_number_agrees_with_itself(self) -> None:
        assert blocks.same_argument(mx, mx.array([float("nan")]), mx.array([float("nan")]))

    def test_containers_by_member_and_plain_values_by_equality(self) -> None:
        assert blocks.same_argument(mx, ("causal", None), ("causal", None))
        assert not blocks.same_argument(mx, ("causal", None), ["causal", None])
        assert blocks.same_argument(mx, {"mask": None}, {"mask": None})
        assert not blocks.same_argument(mx, {"mask": None}, {"mask": "causal"})
        assert not blocks.same_argument(mx, 1, 1.0)

    def test_other_objects_only_to_themselves(self) -> None:
        thing = object()
        assert blocks.same_argument(mx, thing, thing)
        assert not blocks.same_argument(mx, object(), object())


class TestArraysIn:
    """The arrays inside a captured argument, which the micro batch check reads.

    The walk is MLX's ``tree_flatten`` since 2026-12-11 (MEMORY.md D-087), and
    these hold it to what the walk it replaced did: every array in a list, a
    tuple or a dictionary, at any depth, in order, and nothing else.
    """

    def test_a_bare_array_is_the_only_array(self) -> None:
        one = mx.array([1.0])
        found = list(blocks._arrays_in(mx, one))
        assert len(found) == 1
        assert found[0] is one

    def test_nested_containers_are_walked_in_order(self) -> None:
        a, b, c, d, e = (mx.array([float(i)]) for i in range(5))
        value = (a, [None, b, {"mask": c, "rest": (d,)}], {"cache": e})
        found = list(blocks._arrays_in(mx, value))
        assert len(found) == 5
        assert all(got is want for got, want in zip(found, (a, b, c, d, e), strict=True))

    def test_anything_but_an_array_is_passed_over(self) -> None:
        value: tuple[Any, ...] = (None, "causal", 3, 1.5, object(), [None, ()], {}, {"mask": None})
        assert list(blocks._arrays_in(mx, value)) == []

    def test_an_object_holding_arrays_is_not_entered(self) -> None:
        cache = type("Cache", (), {"keys": mx.array([1.0]), "values": mx.array([2.0])})()
        assert list(blocks._arrays_in(mx, [cache, {"cache": cache}])) == []
