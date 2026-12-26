# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""What ``api.quantize`` and its block runner record and refuse.

Run on a tiny model built in memory, so there is no download and no Apple
hardware: the host check and the loader are replaced, and the model is an
``mlx-lm`` Llama with two blocks of width 64.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("mlx.core", reason="the block loop is the MLX layer")
pytest.importorskip("mlx_lm", reason="the tiny model is an mlx-lm architecture")

import mlx.core as mx
from mlx_lm.models import llama

from mround import api
from mround.exceptions import ArchitectureError, CalibrationError, MemoryBudgetError, SchemeError
from mround.pipeline import loader
from mround.pipeline.runner import BlockResult, QuantizationRunner, RunSummary
from mround.planner.memory import RULE_VERSION, ModelShape, RunShape, predict_memory
from mround.planner.timing import RULE_VERSION as TIME_RULE_VERSION
from mround.schemes import QuantScheme, TuningConfig

if TYPE_CHECKING:
    from pathlib import Path

CONFIG: dict[str, Any] = {
    "model_type": "llama",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
    "tie_word_embeddings": True,
}
TUNING = TuningConfig(iters=2, n_samples=1, seq_len=16, batch_size=1)


class _Tokenizer:
    bos_token_id: int | None = None
    eos_token_id = 1

    def encode(self, text: str, **_: Any) -> list[int]:
        return [2 + (ord(c) % 60) for c in text]

    def save_pretrained(self, _: Any) -> None:
        return None


class _OpeningTokenizer(_Tokenizer):
    """One that puts its beginning of sequence token before every text, as Llama's does."""

    bos_token_id = 0

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return [self.bos_token_id, *super().encode(text, **kwargs)]


def _bundle(tokenizer: Any = None) -> loader.ModelBundle:
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(**CONFIG))
    mx.eval(model.parameters())
    return loader.ModelBundle(
        model=model,
        tokenizer=_Tokenizer() if tokenizer is None else tokenizer,
        config=dict(CONFIG),
        source="tiny",
        dtype=mx.float32,
    )


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(api, "_require_supported_host", lambda: None)
    monkeypatch.setattr(loader, "load_model", lambda *_, **__: _bundle())
    # The memory check reads the configuration before anything loads, which
    # for a name that is not a directory means the Hub; this model has none.
    monkeypatch.setattr(loader, "read_config", lambda *_: dict(CONFIG))
    path = tmp_path / "corpus.txt"
    path.write_text("the quick brown fox jumps over the lazy dog " * 40, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("quantized_inputs", [True, False])
def test_the_run_record_names_the_activation_stream(
    corpus: str, tmp_path: Path, quantized_inputs: bool
) -> None:
    # Which stream every block was tuned against changes the checkpoint and
    # cannot be read back from it, so the file that claims to reproduce the
    # run has to carry it (Q-001).
    result = api.quantize(
        "tiny",
        output_dir=tmp_path / "out",
        tuning=TUNING,
        calibration=corpus,
        quantized_inputs=quantized_inputs,
    )
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["quantized_inputs"] is quantized_inputs


def test_a_negative_holdout_is_refused_before_the_model_loads(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unrefused, it loaded the model, built the corpus and then divided by
    # zero inside the first block.
    def must_not_load(*_: Any, **__: Any) -> None:
        msg = "the model was loaded for a run that could never tune"
        raise AssertionError(msg)

    monkeypatch.setattr(loader, "load_model", must_not_load)
    with pytest.raises(CalibrationError, match="holdout_batches"):
        api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            tuning=TUNING,
            calibration=corpus,
            holdout_batches=-1,
        )


def test_an_unknown_packing_is_refused_before_the_model_loads(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_load(*_: Any, **__: Any) -> None:
        msg = "the model was loaded for a corpus no packing can build"
        raise AssertionError(msg)

    monkeypatch.setattr(loader, "load_model", must_not_load)
    known = "'filter', 'concat', 'staggered'"
    with pytest.raises(CalibrationError, match=f"packing must be one of {known}, not 'shuffled'"):
        api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            tuning=TUNING,
            calibration=corpus,
            packing="shuffled",
        )


def test_the_packing_is_recorded_with_the_corpus(corpus: str, tmp_path: Path) -> None:
    # The staggered mode of D-079, which a cell of the support matrix asks for.
    result = api.quantize(
        "tiny",
        output_dir=tmp_path / "out",
        tuning=TUNING,
        calibration=corpus,
        packing="staggered",
    )
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["calibration"]["packing"] == "staggered"
    default = api.quantize(
        "tiny", output_dir=tmp_path / "default", tuning=TUNING, calibration=corpus
    )
    unchanged = json.loads(default.config_path.read_text(encoding="utf-8"))["calibration"]
    assert unchanged["packing"] == "filter"
    assert unchanged["content_hash"] != record["calibration"]["content_hash"]


def test_the_default_packing_is_read_off_the_tokenizer_and_said(
    corpus: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # D-082: staggered where the tokenizer opens every text with its beginning
    # of sequence token, the reference's rule where it puts none, and an
    # asked packing taken as asked; the run says which once it has read the
    # tokenizer, and records what it did.
    def calibrated(name: str, **asked: Any) -> dict[str, Any]:
        result = api.quantize(
            "tiny", output_dir=tmp_path / name, tuning=TUNING, calibration=corpus, **asked
        )
        record = json.loads(result.config_path.read_text(encoding="utf-8"))
        return dict(record["calibration"])

    assert calibrated("plain")["packing"] == "filter"
    assert "calibration: filter, the reference's, the default" in capsys.readouterr().out
    monkeypatch.setattr(loader, "load_model", lambda *_, **__: _bundle(_OpeningTokenizer()))
    opened = calibrated("opening")
    assert opened["packing"] == "staggered"
    said = capsys.readouterr().out
    assert "calibration: staggered, the default for a tokenizer that begins every text" in said
    asked = calibrated("asked", packing="filter")
    assert asked["packing"] == "filter"
    assert asked["content_hash"] != opened["content_hash"]
    assert "calibration: filter, as asked; the default here is staggered" in capsys.readouterr().out
    assert calibrated("same", packing="staggered")["content_hash"] == opened["content_hash"]
    assert "calibration: staggered, as asked; the default here too" in capsys.readouterr().out


def test_the_runner_refuses_a_negative_holdout() -> None:
    with pytest.raises(CalibrationError, match="holdout_batches"):
        QuantizationRunner(QuantScheme(), TUNING, holdout_batches=-1)
    # Zero and a holdout larger than the corpus stay accepted; the second
    # degrades to tuning on one batch, as the runner documents.
    QuantizationRunner(QuantScheme(), TUNING, holdout_batches=0)
    QuantizationRunner(QuantScheme(), TUNING, holdout_batches=100)


@pytest.mark.parametrize("batch", [0, -3])
def test_a_scoring_batch_below_one_is_refused(corpus: str, batch: int) -> None:
    # It was clamped to 1 without a word, which is a run other than the one
    # asked for.
    with pytest.raises(SchemeError, match="scoring_batch_size"):
        api.plan_mixed_precision(
            "tiny",
            3.0,
            (2, 4),
            scoring_samples=1,
            scoring_seq_len=16,
            scoring_batch_size=batch,
            calibration=corpus,
        )


def test_a_string_symmetry_resolves_the_same_initialization(corpus: str, tmp_path: Path) -> None:
    # QuantScheme coerces "sym", so the run is symmetric either way; the
    # initialization it gets at 2 bits must not depend on the spelling.
    result = api.quantize(
        "tiny",
        output_dir=tmp_path / "out",
        bits=2,
        symmetry="sym",  # type: ignore[arg-type]
        tuning=TUNING,
        calibration=corpus,
    )
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["scheme"]["scale_init"] == "searched"


def test_a_mixed_run_tunes_a_fresh_lazy_load_not_the_scored_model(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The scoring backward reads every weight, and the scored model kept them
    # resident through the block loop: 5.4 GB at a 3B model's first block
    # (log0151). The block loop is given a second lazy load instead.
    loads: list[tuple[Any, dict[str, Any]]] = []

    def load(*_: Any, **kwargs: Any) -> loader.ModelBundle:
        bundle = _bundle()
        loads.append((bundle.model, kwargs))
        return bundle

    tuned: list[Any] = []
    run = QuantizationRunner.run

    def recording_run(self: QuantizationRunner, model: Any, *args: Any, **kwargs: Any) -> Any:
        tuned.append(model)
        return run(self, model, *args, **kwargs)

    monkeypatch.setattr(loader, "load_model", load)
    monkeypatch.setattr(QuantizationRunner, "run", recording_run)
    api.quantize(
        "tiny",
        output_dir=tmp_path / "out",
        average_bits=3.0,
        candidate_bits=(2, 4),
        scoring_samples=1,
        scoring_seq_len=16,
        tuning=TUNING,
        calibration=corpus,
    )
    assert [kwargs for _, kwargs in loads] == [{"lazy": True}, {"lazy": True}]
    assert len(tuned) == 1
    assert tuned[0] is loads[1][0]
    assert tuned[0] is not loads[0][0]


def _block(index: int, seconds: float, *, reverted: bool = False) -> BlockResult:
    return BlockResult(
        index=index,
        name=f"model.layers.{index}",
        initial_loss=1.0,
        final_loss=1.0 if reverted else 0.5,
        iterations=200,
        seconds=seconds,
        peak_memory_bytes=0,
        reverted=reverted,
        search_seconds=seconds / 10,
    )


def test_a_reverted_block_says_it_kept_its_untuned_rounding() -> None:
    # Round-to-nearest only when its scales were not searched, which a run that
    # searched them (every harness run) would misstate (MEMORY.md, rows 233 to
    # 236).
    line = _block(2, 592.4, reverted=True).describe()
    assert line.endswith("reverted to its untuned rounding")
    assert "round-to-nearest" not in line
    assert "reverted" not in _block(3, 596.7).describe()


def test_the_loop_s_time_is_recorded_block_by_block() -> None:
    summary = RunSummary(
        blocks=[_block(0, 100.0), _block(1, 120.0)],
        total_seconds=250.0,
        peak_memory_bytes=0,
        scheme_by_layer={},
    )
    record = summary.timing_record()
    assert record["loop_seconds"] == 250.0
    assert record["between_blocks_seconds"] == pytest.approx(30.0)
    assert record["by_block"] == [
        {"block": 0, "seconds": 100.0, "search_seconds": 10.0},
        {"block": 1, "seconds": 120.0, "search_seconds": 12.0},
    ]


def _must_not_load(*_: Any, **__: Any) -> None:
    msg = "the model was loaded for a run the memory check should have refused"
    raise AssertionError(msg)


class TestTheMemoryCheck:
    """The prediction before a run, and the measurement after its loop (M5)."""

    def test_the_run_record_carries_the_prediction_beside_the_measurement(
        self, corpus: str, tmp_path: Path
    ) -> None:
        result = api.quantize(
            "tiny", output_dir=tmp_path / "out", bits=2, tuning=TUNING, calibration=corpus
        )
        record = json.loads(result.config_path.read_text(encoding="utf-8"))
        predicted = record["memory_check"]
        assert predicted["rule"] == RULE_VERSION
        assert predicted["enforced"] is True
        assert predicted["fits"] is True
        assert set(predicted["by_stage_bytes"]) >= {"entrance", "tune", "remainder", "export"}
        assert predicted["model"]["layers"] == CONFIG["num_hidden_layers"]
        assert predicted["run"]["samples"] == TUNING.n_samples

    def test_the_run_record_carries_the_time_beside_the_prediction(
        self, corpus: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        result = api.quantize(
            "tiny", output_dir=tmp_path / "out", bits=2, tuning=TUNING, calibration=corpus
        )
        assert "time: predicted" in capsys.readouterr().out
        record = json.loads(result.config_path.read_text(encoding="utf-8"))
        predicted = record["time_check"]
        assert predicted["rule"] == TIME_RULE_VERSION
        assert predicted["blocks"] == CONFIG["num_hidden_layers"]
        assert predicted["iters"] == TUNING.iters
        # Two bits: the outlier rule is on, as the block loop resolves it.
        assert predicted["outlier_rule"] is True
        timing = record["result"]["timing"]
        blocks = [entry["seconds"] for entry in timing["by_block"]]
        assert [entry["block"] for entry in timing["by_block"]] == [0, 1]
        assert timing["loop_seconds"] == pytest.approx(record["result"]["total_seconds"])
        assert timing["between_blocks_seconds"] == pytest.approx(
            timing["loop_seconds"] - sum(blocks)
        )
        assert set(timing["after_blocks_seconds"]) == {"remainder", "export"}
        assert all(seconds >= 0 for seconds in timing["after_blocks_seconds"].values())

    def test_the_stages_after_the_loop_are_measured(self, corpus: str, tmp_path: Path) -> None:
        result = api.quantize(
            "tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus
        )
        memory = json.loads(result.config_path.read_text(encoding="utf-8"))["result"]["memory"]
        assert {"remainder", "export"} <= set(memory["by_stage_bytes"])
        assert set(result.summary.after_blocks) == {"remainder", "export"}
        # The run's peak is the whole run's now, the export included.
        assert memory["peak_bytes"] >= max(memory["by_stage_bytes"].values())

    @pytest.mark.parametrize("asked", [True, None])
    def test_a_dense_remainder_is_left_dense_and_predicted_as_one(
        self, corpus: str, tmp_path: Path, asked: bool | None
    ) -> None:
        # Left dense, the remainder rounds nothing, the checkpoint keeps the
        # embedding at the model's width, and the check says so. A uniform run
        # keeps it so by default from 2026-12-03 (MEMORY.md D-080).
        result = api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            tuning=TUNING,
            calibration=corpus,
            dense_remainder=asked,
        )
        record = json.loads(result.config_path.read_text(encoding="utf-8"))
        assert record["dense_remainder"] is True
        assert [
            "model.embed_tokens",
            "dense, as the tensors outside the blocks are kept",
        ] in record["result"]["skipped"]
        predicted = record["memory_check"]
        assert predicted["run"]["dense_remainder"] is True
        shape = ModelShape(**predicted["model"])
        rounded = RunShape(**{**predicted["run"], "dense_remainder": False})
        remainder = predicted["by_stage_bytes"]["remainder"]
        assert remainder < predict_memory(shape, rounded).stages["remainder"]

    def test_a_run_past_its_budget_is_refused_before_the_model_loads(
        self, corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(loader, "load_model", _must_not_load)
        with pytest.raises(MemoryBudgetError, match="predicted to reach") as caught:
            api.quantize(
                "tiny",
                output_dir=tmp_path / "out",
                tuning=TUNING,
                calibration=corpus,
                memory_budget=1,
            )
        assert "--memory-budget" in str(caught.value)
        assert not (tmp_path / "out").exists()

    def test_with_the_check_off_the_run_is_recorded_and_made(
        self, corpus: str, tmp_path: Path
    ) -> None:
        result = api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            tuning=TUNING,
            calibration=corpus,
            memory_budget=1,
            memory_check=False,
        )
        predicted = json.loads(result.config_path.read_text(encoding="utf-8"))["memory_check"]
        assert predicted["fits"] is False
        assert predicted["enforced"] is False
        assert predicted["budget_bytes"] == 1
        assert predicted["budget_source"] == "caller"

    def test_an_unreadable_configuration_is_checked_after_the_load(
        self, corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Offline with nothing cached, say: the loader's own configuration is
        # checked instead, before any weight is read.
        def unreadable(*_: Any) -> None:
            msg = "no network"
            raise ArchitectureError(msg)

        loads: list[str] = []

        def load(*_: Any, **__: Any) -> loader.ModelBundle:
            loads.append("loaded")
            return _bundle()

        monkeypatch.setattr(loader, "read_config", unreadable)
        monkeypatch.setattr(loader, "load_model", load)
        with pytest.raises(MemoryBudgetError):
            api.quantize(
                "tiny",
                output_dir=tmp_path / "out",
                tuning=TUNING,
                calibration=corpus,
                memory_budget=1,
            )
        assert loads == ["loaded"]

    def test_the_width_the_weights_loaded_at_corrects_the_configuration(
        self, corpus: str, tmp_path: Path
    ) -> None:
        # The configuration names no dtype, which reads as two bytes a weight;
        # the tiny model loads in float32, and the check is made again at four.
        result = api.quantize(
            "tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus
        )
        predicted = json.loads(result.config_path.read_text(encoding="utf-8"))["memory_check"]
        assert predicted["model"]["dtype_bytes"] == 4

    def test_the_planning_pass_is_held_to_its_scoring_alone(self, corpus: str) -> None:
        info = api.plan_mixed_precision(
            "tiny", 3.0, (2, 4), scoring_samples=1, scoring_seq_len=16, calibration=corpus
        )
        assert set(info["memory_check"]["by_stage_bytes"]) == {"scoring"}

    def test_a_planning_pass_past_its_budget_is_refused_before_the_model_loads(
        self, corpus: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(loader, "load_model", _must_not_load)
        with pytest.raises(MemoryBudgetError, match="scoring"):
            api.plan_mixed_precision(
                "tiny",
                3.0,
                (2, 4),
                scoring_samples=1,
                scoring_seq_len=16,
                calibration=corpus,
                memory_budget=1,
            )

    def test_the_planner_scores_a_small_model_at_the_widest_width_by_size(
        self, corpus: str
    ) -> None:
        # D-053: nobody named a source, so the planner read the size of what it
        # scores, far below the threshold, and took the widest width's
        # gradients; the record says both what was asked and what was read.
        from mround.planner.sensitivity import OWN_WIDTH_FROM_WEIGHTS  # noqa: PLC0415

        info = api.plan_mixed_precision(
            "tiny", 3.0, (2, 4), scoring_samples=1, scoring_seq_len=16, calibration=corpus
        )
        assert info["gradient_source"] == "widest"
        assert info["gradient_source_requested"] == "auto"
        assert 0 < info["scored_weights"] < OWN_WIDTH_FROM_WEIGHTS
        assert info["describe"].endswith("billion weights")
        assert "the widest width, by size at" in info["describe"]

    def test_from_the_threshold_up_the_planner_scores_each_width_at_its_own(
        self, corpus: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.planner import sensitivity  # noqa: PLC0415

        monkeypatch.setattr(sensitivity, "OWN_WIDTH_FROM_WEIGHTS", 1)
        info = api.plan_mixed_precision(
            "tiny", 3.0, (2, 4), scoring_samples=1, scoring_seq_len=16, calibration=corpus
        )
        assert info["gradient_source"] == "own_width"
        assert "each own width, by size at" in info["describe"]

    def test_a_named_source_is_taken_and_recorded_as_named(self, corpus: str) -> None:
        info = api.plan_mixed_precision(
            "tiny",
            3.0,
            (2, 4),
            scoring_samples=1,
            scoring_seq_len=16,
            calibration=corpus,
            sensitivity_gradients="own_width",
        )
        assert info["gradient_source"] == "own_width"
        assert info["gradient_source_requested"] == "own_width"
        assert "by size" not in info["describe"]

    def test_an_unknown_source_is_refused_before_scoring(self, corpus: str) -> None:
        with pytest.raises(SchemeError, match="sensitivity_gradients"):
            api.plan_mixed_precision(
                "tiny",
                3.0,
                (2, 4),
                scoring_samples=1,
                scoring_seq_len=16,
                calibration=corpus,
                sensitivity_gradients="fp",
            )


def _plan_layers() -> list[str]:
    from mround.pipeline.scoring import eligible_block_layers  # noqa: PLC0415

    _, eligible, _, _ = eligible_block_layers(_bundle().model, 64, expected_blocks=2)
    return sorted(eligible)


class TestAGivenPlan:
    """A mixed run tuned at an allocation it is handed (MEMORY.md Q-016)."""

    def test_the_loop_tunes_at_the_plan_and_nothing_is_scored(
        self, corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.pipeline import scoring  # noqa: PLC0415

        def must_not_score(*_: Any, **__: Any) -> None:
            msg = "a run given its plan scored one anyway"
            raise AssertionError(msg)

        loads: list[str] = []

        def load(*_: Any, **__: Any) -> loader.ModelBundle:
            loads.append("loaded")
            return _bundle()

        handed: list[Any] = []
        run = QuantizationRunner.run

        def recording_run(self: QuantizationRunner, model: Any, *args: Any, **kwargs: Any) -> Any:
            handed.append(kwargs["scheme_by_layer"])
            return run(self, model, *args, **kwargs)

        monkeypatch.setattr(scoring, "score_widths", must_not_score)
        monkeypatch.setattr(loader, "load_model", load)
        monkeypatch.setattr(QuantizationRunner, "run", recording_run)
        layers = _plan_layers()
        plan = {path: 2 if index % 2 else 4 for index, path in enumerate(layers)}
        result = api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            average_bits=3.0,
            candidate_bits=(2, 4),
            plan=plan,
            tuning=TUNING,
            calibration=corpus,
        )
        assert result.mixed is not None
        assert result.mixed["plan"] == "given"
        assert result.mixed["assignments"] == plan
        assert result.mixed["scoring_seconds"] == 0.0
        assert {path: scheme.bits for path, scheme in handed[0].items()} == plan
        # Nothing was scored, so nothing was read whole, and the one lazy load
        # is the one the loop tunes.
        assert loads == ["loaded"]

    def test_a_plan_without_an_average_is_refused_before_the_model_loads(
        self, corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(loader, "load_model", _must_not_load)
        with pytest.raises(SchemeError, match="average_bits"):
            api.quantize(
                "tiny",
                output_dir=tmp_path / "out",
                plan=dict.fromkeys(_plan_layers(), 2),
                tuning=TUNING,
                calibration=corpus,
            )

    def test_a_width_off_the_menu_is_refused_before_the_model_loads(
        self, corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layers = _plan_layers()
        monkeypatch.setattr(loader, "load_model", _must_not_load)
        with pytest.raises(SchemeError, match="candidate_bits"):
            api.quantize(
                "tiny",
                output_dir=tmp_path / "out",
                average_bits=3.0,
                candidate_bits=(2, 4),
                plan={**dict.fromkeys(layers, 2), layers[0]: 3},
                tuning=TUNING,
                calibration=corpus,
            )

    @pytest.mark.parametrize("change", ["left out", "does not plan over"])
    def test_a_plan_over_other_layers_is_refused(
        self, corpus: str, tmp_path: Path, change: str
    ) -> None:
        plan = dict.fromkeys(_plan_layers(), 2)
        if change == "left out":
            plan.pop(next(iter(plan)))
        else:
            plan["model.layers.9.mlp.down_proj"] = 2
        with pytest.raises(SchemeError, match=change):
            api.quantize(
                "tiny",
                output_dir=tmp_path / "out",
                average_bits=3.0,
                candidate_bits=(2, 4),
                plan=plan,
                tuning=TUNING,
                calibration=corpus,
            )

    def test_the_size_is_reported_against_the_budget_and_not_held_to_it(
        self, corpus: str, tmp_path: Path
    ) -> None:
        result = api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            average_bits=3.0,
            candidate_bits=(2, 4),
            plan=dict.fromkeys(_plan_layers(), 4),
            tuning=TUNING,
            calibration=corpus,
        )
        assert result.mixed is not None
        assert result.mixed["achieved_code_bits"] == pytest.approx(4.0)
        assert result.mixed["allocated_cost_bits"] > result.mixed["budget_bits"]
        assert "over the budget" in result.mixed["describe"]


class TestRoundToNearestCoverage:
    """Round-to-nearest rounds what a run with the same flag tunes (MEMORY.md D-054).

    It is the baseline a run with no reference arm is set against, and a
    baseline that rounds the embedding where the run leaves it dense compares
    two coverages and calls the difference the tuning's.
    """

    BLOCK_LAYERS = 14  # two blocks of q, k, v, o and the gated MLP's three

    def test_a_rounded_remainder_rounds_the_embedding_too(
        self, corpus: str, tmp_path: Path
    ) -> None:
        del corpus  # the fixture replaces the host check and the loader
        result = api.quantize_round_to_nearest(
            "tiny", output_dir=tmp_path / "rtn", dense_remainder=False
        )
        assert "model.embed_tokens" in result.quantized
        assert len(result.quantized) == self.BLOCK_LAYERS + 1
        assert result.skipped == ()

    def test_by_default_the_block_layers_alone_are_rounded(
        self, corpus: str, tmp_path: Path
    ) -> None:
        # As a uniform run keeps the remainder dense by default (D-080), so
        # does its baseline.
        del corpus
        result = api.quantize_round_to_nearest("tiny", output_dir=tmp_path / "rtn")
        assert len(result.quantized) == self.BLOCK_LAYERS
        assert all(path.startswith("model.layers.") for path in result.quantized)
        assert result.skipped == (
            ("model.embed_tokens", "dense, as the tensors outside the blocks are kept"),
        )
        record = json.loads((tmp_path / "rtn" / "config.json").read_text(encoding="utf-8"))
        assert "model.embed_tokens" not in json.dumps(record.get("quantization", {}))

    @pytest.mark.parametrize("dense", [True, False, None])
    def test_the_layers_rounded_are_the_layers_a_run_tunes(
        self, corpus: str, tmp_path: Path, dense: bool | None
    ) -> None:
        # Each at its own default when ``dense`` is None: the two agree there.
        tuned = api.quantize(
            "tiny",
            output_dir=tmp_path / "out",
            tuning=TUNING,
            calibration=corpus,
            dense_remainder=dense,
        )
        asked: dict[str, Any] = {} if dense is None else {"dense_remainder": dense}
        rounded = api.quantize_round_to_nearest("tiny", output_dir=tmp_path / "rtn", **asked)
        record = json.loads(tuned.config_path.read_text(encoding="utf-8"))
        outside = {"model.embed_tokens"} if record["dense_remainder"] is False else set()
        assert set(rounded.quantized) == set(tuned.scheme_by_layer) | outside
        assert set(rounded.skipped) == set(tuned.skipped)


def test_sequences_longer_than_the_model_s_positions_are_refused_after_the_load(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MLX reads past the end of a table of positions without an error, so
    # GPT-2's 1,024 at the default recipe's 2,048 tokens would not fail
    # (MEMORY.md D-071).
    short = loader.ModelBundle(
        model=_bundle().model,
        tokenizer=_Tokenizer(),
        config={**CONFIG, "max_position_embeddings": 8},
        source="tiny",
        dtype=mx.float32,
    )
    monkeypatch.setattr(loader, "load_model", lambda *_, **__: short)
    with pytest.raises(ArchitectureError, match="16 tokens are longer than the 8 positions"):
        api.quantize("tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus)
    assert not (tmp_path / "out").exists()


def test_the_run_record_names_the_blocks_given_their_own_arguments(
    corpus: str, tmp_path: Path
) -> None:
    # A Llama's blocks are all of one kind, so none is handed anything of its
    # own (MEMORY.md D-070).
    result = api.quantize("tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus)
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["result"]["own_arguments"] == []


def test_a_checkpoint_carries_the_source_s_python_and_generation_configuration(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As mlx-lm's own convert does, so a configuration that names its own
    # Python (auto_map) is no longer refused (MEMORY.md D-072).
    source = tmp_path / "source"
    source.mkdir()
    (source / "modeling_tiny.py").write_text("# the repository's own model\n", encoding="utf-8")
    (source / "generation_config.json").write_text('{"eos_token_id": 1}\n', encoding="utf-8")
    (source / "config.json").write_text("{}\n", encoding="utf-8")
    custom = loader.ModelBundle(
        model=_bundle().model,
        tokenizer=_Tokenizer(),
        config={**CONFIG, "auto_map": {"AutoModelForCausalLM": "modeling_tiny.Model"}},
        source="tiny",
        dtype=mx.float32,
        path=source,
    )
    monkeypatch.setattr(loader, "load_model", lambda *_, **__: custom)
    result = api.quantize("tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus)
    out = result.output_dir
    assert (out / "modeling_tiny.py").read_text(
        encoding="utf-8"
    ) == "# the repository's own model\n"
    assert json.loads((out / "generation_config.json").read_text(encoding="utf-8")) == {
        "eos_token_id": 1
    }
    # The configuration is the export's, not the source's.
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["quantization"]


def test_the_run_record_names_the_snapshot_the_weights_were_read_from(
    corpus: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A repository's name says nothing of which of its commits was quantized;
    # the snapshot directory the Hub cache read it from does (MEMORY.md D-072).
    snapshot = tmp_path / "models--org--tiny" / "snapshots" / "ab12cd34"
    snapshot.mkdir(parents=True)
    cached = loader.ModelBundle(
        model=_bundle().model,
        tokenizer=_Tokenizer(),
        config=dict(CONFIG),
        source="org/tiny",
        dtype=mx.float32,
        path=snapshot,
    )
    monkeypatch.setattr(loader, "load_model", lambda *_, **__: cached)
    result = api.quantize("tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus)
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["model_revision"] == "ab12cd34"


def test_a_local_model_has_no_revision_to_record(corpus: str, tmp_path: Path) -> None:
    result = api.quantize("tiny", output_dir=tmp_path / "out", tuning=TUNING, calibration=corpus)
    record = json.loads(result.config_path.read_text(encoding="utf-8"))
    assert record["model_revision"] is None
