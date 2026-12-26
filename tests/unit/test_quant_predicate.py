# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""When an architecture's own quantization predicate stops a run (MEMORY.md D-068).

``mlx-lm`` asks a model's ``quant_predicate`` about every module it is about to
quantize. MRound refused any model that defined one (Q-010) until 2026-11-28; it
now refuses only a model on which the predicate acts, leaving one of its own
modules dense or quantizing it with other settings. Gemma 4 is the case that
moved it: its predicate speaks only for mixture of experts routers, so on a
dense Gemma 4 it answers ``True`` everywhere and changes nothing.

The rule reads a model's module paths, a module's capacity to be quantized and
the predicate's answers, so it is tested here on plain objects in place of
modules, without MLX.
"""

from __future__ import annotations

from typing import Any

import pytest

from mround.exceptions import ArchitectureError
from mround.pipeline.blocks import predicate_action, refuse_acting_predicate


class _Linear:
    """A module ``mlx-lm`` could quantize: it has ``to_quantized``."""

    def to_quantized(self, **_: Any) -> None:
        """Never called; its presence is what is read."""


class _Norm:
    """A module ``mlx-lm`` would never quantize."""


DENSE = [
    ("", object()),
    ("model.embed_tokens", _Linear()),
    ("model.layers.0.input_layernorm", _Norm()),
    ("model.layers.0.mlp.down_proj", _Linear()),
    ("model.layers.0.self_attn.o_proj", _Linear()),
]
MIXTURE = [*DENSE, ("model.layers.0.mlp.router.proj", _Linear())]


def _gemma4_predicate(path: str, _module: Any) -> bool | dict[str, int]:
    """Gemma 4's own, as ``mlx-lm`` 0.31.3 defines it in ``gemma4_text.py``."""
    if path.endswith("router.proj"):
        return {"group_size": 64, "bits": 8}
    return True


class _Model:
    def __init__(self, modules: list[tuple[str, Any]], predicate: Any = None) -> None:
        self._modules = modules
        if predicate is not None:
            self.quant_predicate = predicate

    def named_modules(self) -> list[tuple[str, Any]]:
        return list(self._modules)


class _NoneProperty(_Model):
    """Dense Qwen3.5: the property exists and answers ``None``."""

    @property
    def quant_predicate(self) -> None:
        return None


class TestPredicateAction:
    def test_a_model_without_a_predicate_is_not_acted_on(self) -> None:
        assert predicate_action(_Model(DENSE)) is None

    def test_a_property_that_answers_none_defines_no_predicate(self) -> None:
        assert predicate_action(_NoneProperty(DENSE)) is None

    def test_gemma_4s_predicate_does_nothing_on_a_dense_model(self) -> None:
        assert predicate_action(_Model(DENSE, _gemma4_predicate)) is None

    def test_it_acts_on_a_router_a_mixture_of_experts_has(self) -> None:
        acted = predicate_action(_Model(MIXTURE, _gemma4_predicate))
        assert acted == ("model.layers.0.mlp.router.proj", {"group_size": 64, "bits": 8})

    def test_a_module_left_dense_is_an_action(self) -> None:
        def keep_down_dense(path: str, _module: Any) -> bool:
            return not path.endswith("down_proj")

        assert predicate_action(_Model(DENSE, keep_down_dense)) == (
            "model.layers.0.mlp.down_proj",
            False,
        )

    def test_only_modules_mlx_lm_could_quantize_are_asked(self) -> None:
        asked: list[str] = []

        def recording(path: str, _module: Any) -> bool:
            asked.append(path)
            return True

        assert predicate_action(_Model(DENSE, recording)) is None
        assert asked == [
            "model.embed_tokens",
            "model.layers.0.mlp.down_proj",
            "model.layers.0.self_attn.o_proj",
        ]


class TestRefusal:
    def test_a_predicate_that_does_nothing_is_not_refused(self) -> None:
        refuse_acting_predicate(_Model(DENSE, _gemma4_predicate))

    def test_a_predicate_that_acts_is_refused_by_layer_and_answer(self) -> None:
        with pytest.raises(ArchitectureError, match=r"router\.proj to be quantized with") as info:
            refuse_acting_predicate(_Model(MIXTURE, _gemma4_predicate))
        assert "'bits': 8" in str(info.value)
        assert "D-068" in str(info.value)

    def test_a_layer_left_dense_is_named_as_such(self) -> None:
        def keep_embedding_dense(path: str, _module: Any) -> bool:
            return path != "model.embed_tokens"

        with pytest.raises(ArchitectureError, match=r"model\.embed_tokens to be left dense"):
            refuse_acting_predicate(_Model(DENSE, keep_embedding_dense))
