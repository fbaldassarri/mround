# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""What a task suite may hold of the Mac's memory.

A suite's batches change shape all the time and MLX keeps the memory it frees,
so a suite could end up holding most of the machine's, and one was killed from
outside while it ran (MEMORY.md, 2026-12-27). It now runs under a limit on what
MLX keeps, the limit before is put back when it ends or fails, and its progress
line says how much was held. ``lm_eval`` is replaced here by small modules of
the same names, so none of this needs it, a model or a Mac.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

import pytest

from mround.eval import zeroshot
from mround.eval.zeroshot import ZeroShotError, evaluate_zeroshot, template_lm

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

mx = pytest.importorskip("mlx.core", reason="the limit is MLX's")

from mround.pipeline import device  # noqa: E402
from mround.pipeline.device import bounded_cache, held_memory  # noqa: E402

GB = 10**9


def _limit() -> int:
    """MLX's limit as it stands: setting one returns the one before."""
    limit = int(mx.set_cache_limit(0))
    mx.set_cache_limit(limit)
    return limit


class _Tokenizer:
    bos_token_id = None
    eos_token_id = 0
    pad_token_id = 0


@pytest.fixture
def lm_eval(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[..., Any]], None]:
    """Stand in for ``lm_eval``, with the evaluation the test hands over."""

    class TemplateLM:
        cache_hook = types.SimpleNamespace(add_partial=lambda *_: None)

    def install(simple_evaluate: Callable[..., Any]) -> None:
        contents: dict[str, dict[str, Any]] = {
            "lm_eval": {},
            "lm_eval.api": {},
            "lm_eval.api.model": {"TemplateLM": TemplateLM},
            "lm_eval.evaluator": {"simple_evaluate": simple_evaluate},
        }
        for name, attributes in contents.items():
            module = types.ModuleType(name)
            module.__path__ = []
            for key, value in attributes.items():
                setattr(module, key, value)
            monkeypatch.setitem(sys.modules, name, module)

    return install


class TestTheLimit:
    """``bounded_cache`` and ``held_memory``, on whatever build is installed."""

    def test_it_holds_inside_and_the_one_before_is_put_back(self) -> None:
        before = _limit()
        with bounded_cache(3 * GB):
            assert _limit() == 3 * GB
            with bounded_cache(GB):
                assert _limit() == GB
            assert _limit() == 3 * GB
        assert _limit() == before

    def test_the_one_before_is_put_back_after_a_failure(self) -> None:
        before = _limit()
        with pytest.raises(RuntimeError, match="stop"), bounded_cache(GB):
            raise RuntimeError("stop")
        assert _limit() == before

    @pytest.mark.parametrize("nested", [False, True])
    def test_either_place_mlx_has_kept_these_is_found(
        self, monkeypatch: pytest.MonkeyPatch, nested: bool
    ) -> None:
        # They moved from mx.metal to the top level between MLX releases.
        limits = [7]

        def set_cache_limit(limit: int) -> int:
            limits.append(limit)
            return limits[-2]

        there = types.SimpleNamespace(
            get_active_memory=lambda: 5 * GB,
            get_cache_memory=lambda: 2 * GB,
            set_cache_limit=set_cache_limit,
        )
        monkeypatch.setattr(device, "mx", types.SimpleNamespace(metal=there) if nested else there)
        assert held_memory() == 7 * GB
        with bounded_cache(GB):
            assert limits == [7, GB]
        assert limits == [7, GB, 7]

    def test_a_build_that_has_neither_runs_as_it_did(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(device, "mx", types.SimpleNamespace())
        assert held_memory() == 0
        with bounded_cache(GB):
            pass


class TestTheSuite:
    def test_it_runs_under_the_limit(self, lm_eval: Any) -> None:
        inside: list[int] = []

        def simple_evaluate(**_: Any) -> dict[str, Any]:
            inside.append(_limit())
            return {"results": {"piqa": {"acc,none": 0.5}}}

        lm_eval(simple_evaluate)
        before = _limit()
        result, _ = evaluate_zeroshot(None, _Tokenizer(), tasks=["piqa"])
        assert result.mean_accuracy == 0.5
        assert inside == [zeroshot.CACHE_LIMIT]
        assert _limit() == before

    def test_a_failure_puts_the_old_limit_back(self, lm_eval: Any) -> None:
        def simple_evaluate(**_: Any) -> dict[str, Any]:
            raise KeyError("no_such_task")

        lm_eval(simple_evaluate)
        before = _limit()
        with pytest.raises(ZeroShotError, match="no_such_task"):
            evaluate_zeroshot(None, _Tokenizer(), tasks=["no_such_task"])
        assert _limit() == before

    def test_the_limit_holds_about_one_batch_of_logits(self) -> None:
        # The reason for the number: one batch of the largest vocabulary the
        # suite has scored, in float32, fits, and most of a small Mac does not.
        batch = zeroshot.DEFAULT_TOKEN_BUDGET * 151_936 * 4
        assert batch < zeroshot.CACHE_LIMIT < 2 * batch

    def test_what_mlx_holds_is_what_the_line_is_given(
        self, lm_eval: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        given: list[Any] = []

        def record(*_: Any, **options: Any) -> None:
            given.append(options["held"])

        lm_eval(lambda **_: {"results": {"piqa": {"acc,none": 0.5}}})
        monkeypatch.setattr(zeroshot, "template_lm", record)
        evaluate_zeroshot(None, _Tokenizer(), tasks=["piqa"])
        assert given == [held_memory]


class TestTheProgressLine:
    def _forward(
        self, rows: Sequence[Any], windows: Sequence[int], finals: Sequence[Sequence[int]]
    ) -> list[Any]:
        return [
            ([0.0] * (window - 1), [0] * window, [0.0] * len(wanted))
            for _, window, wanted in zip(rows, windows, finals, strict=True)
        ]

    def test_it_gives_the_most_held_after_any_batch(
        self, lm_eval: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        lm_eval(lambda **_: None)
        readings = iter([2 * GB, 6_540_000_000, 3 * GB])
        model = template_lm(
            self._forward, _Tokenizer(), max_length=8, token_budget=1, held=readings.__next__
        )
        requests = [(("a", "b"), [token], [1]) for token in (1, 2, 3)]
        assert len(model._loglikelihood_tokens(requests)) == 3
        line = capsys.readouterr().err.rstrip("\n").split("\r")[-1]
        assert line.startswith("scoring 3/3 inputs (3 tokens in all), ")
        assert line.endswith(" s, at most 6.5 GB held")
        with pytest.raises(StopIteration):
            next(readings)

    def test_it_says_nothing_of_memory_that_is_not_reported(
        self, lm_eval: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        lm_eval(lambda **_: None)
        for held in (None, lambda: 0):
            model = template_lm(self._forward, _Tokenizer(), max_length=8, held=held)
            model._loglikelihood_tokens([(("a", "b"), [1], [1])])
            line = capsys.readouterr().err.rstrip("\n").split("\r")[-1]
            assert line.startswith("scoring 1/1 inputs")
            assert line.endswith(" s")
