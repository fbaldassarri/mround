# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""``scripts/support_matrix.py``: A1's members, what the probe says, and the cells.

The probe and the cells load models, so they run on the Mac; what is tested
here is everything around them that decides what a report or a row means:
which members there are (MEMORY.md D-067), what a configuration says, how two
blocks' arguments are told apart, the line each member gets in the table, and
for the cells (D-074) what each is planned to run, the row it writes, and the
order and the resumption of the queue.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import support_matrix
from support_matrix import (
    DEFAULT_SEQ_LEN,
    FAMILIES,
    Member,
    _parse,
    arguments_differ,
    cell_line,
    cell_record,
    config_facts,
    plan_cell,
    plan_line,
    probe_seq_len,
    select,
    summary_line,
)

from mround.eval.results import read_ledger

REPO_ROOT = Path(__file__).resolve().parents[2]
# The members a run of the matrix runs without being named: all but Gemma 4.
LISTED = [member for member in FAMILIES if member.deferred is None]


@pytest.fixture(autouse=True)
def _outputs_of_its_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every test's own outputs directory, never the repository's.

    The queue asks of each cell whether the checkpoint it left can be written
    again rather than tuned, and reads ``OUTPUTS`` for it when it plans: on the
    Mac that is ``outputs/support``, with the real cells' checkpoints in it,
    and three of the queue's tests ordered their cells by those (log0396). A
    test that wants a checkpoint there writes one into ``tmp_path / "outputs"``.
    """
    monkeypatch.setattr(support_matrix, "OUTPUTS", tmp_path / "outputs")


class TestMembers:
    """The twenty families of D-067, each once, from its official repository."""

    def test_twenty_families_each_named_once(self) -> None:
        assert len(FAMILIES) == 20
        assert len({member.family for member in FAMILIES}) == len(FAMILIES)
        assert len({member.model for member in FAMILIES}) == len(FAMILIES)

    def test_the_two_gated_ones_are_the_official_llama_and_gemma_3(self) -> None:
        gated = {member.model for member in FAMILIES if member.gated}
        assert gated == {"meta-llama/Llama-3.2-1B-Instruct", "google/gemma-3-1b-it"}

    def test_no_member_comes_from_a_copy(self) -> None:
        # The maintainer chose the official repositories over Unsloth's copies.
        assert not any(member.model.startswith("unsloth/") for member in FAMILIES)

    def test_ministral_is_its_unquantized_release(self) -> None:
        # The plain repository serves FP8 weights; its -BF16 sibling does not.
        (ministral,) = select(["ministral3"])
        assert ministral.model.endswith("-BF16")

    def test_a_selection_keeps_the_matrixs_order(self) -> None:
        assert [member.family for member in select(["gpt2", "llama"])] == ["llama", "gpt2"]
        assert select(None) == list(FAMILIES)

    def test_an_unknown_family_is_refused_by_name(self) -> None:
        with pytest.raises(SystemExit, match="no family mamba in the matrix"):
            select(["llama", "mamba"])

    def test_phi_2_stands_where_openelm_did(self) -> None:
        # OpenELM's repositories ship no tokenizer; the maintainer chose Phi-2,
        # whose architecture no other member has (MEMORY.md D-073).
        assert "openelm" not in {member.family for member in FAMILIES}
        (phi,) = select(["phi"])
        assert (phi.architecture, phi.model) == ("phi", "microsoft/phi-2")

    def test_gpt2_runs_at_its_1024_positions_and_the_rest_at_the_recipe_s_2048(self) -> None:
        lengths = {member.family: member.seq_len for member in FAMILIES}
        assert lengths.pop("gpt2") == 1024
        assert set(lengths.values()) == {DEFAULT_SEQ_LEN} == {2048}

    def test_only_gemma4_is_deferred_and_it_says_why(self) -> None:
        deferred = [member for member in FAMILIES if member.deferred]
        assert [member.family for member in deferred] == ["gemma4"]
        assert "D-073" in str(deferred[0].deferred)
        assert "keys and values" in str(deferred[0].deferred)

    def test_a_probe_runs_at_the_member_s_length_within_its_positions(self) -> None:
        (gpt2,) = select(["gpt2"])
        (llama,) = select(["llama"])
        assert probe_seq_len(gpt2, 1024) == 1024
        assert probe_seq_len(llama, 131072) == 2048
        assert probe_seq_len(llama, 512) == 512
        assert probe_seq_len(llama, None) == 2048


class TestConfiguration:
    def test_a_multimodal_configuration_is_read_through_its_text_model(self) -> None:
        facts = config_facts(
            {
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "num_hidden_layers": 35,
                    "max_position_embeddings": 131072,
                    "sliding_window": 512,
                },
            }
        )
        assert facts["model_type"] == "gemma4"
        assert facts["text_model_type"] == "gemma4_text"
        assert (facts["layers"], facts["context"], facts["sliding_window"]) == (35, 131072, 512)
        assert facts["custom_code"] is False

    def test_custom_code_and_a_quantization_it_carries_are_noticed(self) -> None:
        facts = config_facts(
            {
                "model_type": "mistral3",
                "auto_map": {"AutoModel": "modeling.Model"},
                "quantization_config": {"quant_method": "fp8"},
            }
        )
        assert facts["custom_code"] is True
        assert facts["quantized"] == "fp8"
        assert config_facts({"quantization": {"bits": 4}})["quantized"] is True
        assert config_facts({})["quantized"] is None

    def test_gpt2s_context_is_read_from_its_own_key(self) -> None:
        assert (
            config_facts({"model_type": "gpt2", "n_positions": 1024, "n_layer": 12})["context"]
            == 1024
        )


class TestArguments:
    """How two captures' arguments, past the hidden state, are told apart."""

    @staticmethod
    def _capture(*positional: Any, **keywords: Any) -> SimpleNamespace:
        return SimpleNamespace(args=[tuple(positional)], kwargs=[dict(keywords)])

    def test_the_same_mask_is_no_difference(self) -> None:
        mx = pytest.importorskip("mlx.core", reason="MLX is not installed")
        mask = mx.ones((4, 4), dtype=mx.bool_)
        one = self._capture(mask, None, cache=None)
        assert arguments_differ(mx, one, self._capture(mask, None, cache=None)) is None

    def test_a_window_and_a_causal_mask_differ(self) -> None:
        # What a tiny Gemma 3 handed its local and global blocks on 2026-11-28.
        mx = pytest.importorskip("mlx.core", reason="MLX is not installed")
        window = mx.tril(mx.ones((4, 4), dtype=mx.bool_))
        found = arguments_differ(mx, self._capture(window, None), self._capture("causal", None))
        assert found is not None
        assert "'causal'" in found

    def test_two_masks_of_one_shape_differ_by_value(self) -> None:
        mx = pytest.importorskip("mlx.core", reason="MLX is not installed")
        full = mx.ones((4, 4), dtype=mx.bool_)
        banded = mx.tril(full)
        found = arguments_differ(mx, self._capture(full), self._capture(banded))
        assert found is not None
        assert "differs by up to 6" in found

    def test_keywords_are_compared_too(self) -> None:
        mx = pytest.importorskip("mlx.core", reason="MLX is not installed")
        found = arguments_differ(
            mx, self._capture(mask=mx.zeros((2,))), self._capture(mask=mx.ones((2,)))
        )
        assert found == "keyword mask differs by up to 1.000e+00"


class TestTable:
    @staticmethod
    def _report(**blocks: Any) -> dict[str, Any]:
        return {
            "family": "gemma3",
            "refusals": {"predicate": None},
            "blocks": {
                "blocks": 26,
                "coverage_g64": {"total": 182, "blocked_count": 0},
                "arguments_differ": {},
                "propagation_gap": 0.0,
                "recording": {"own": [], "disagree": []},
                **blocks,
            },
        }

    def test_a_clean_member(self) -> None:
        line = summary_line(self._report())
        assert "26 blocks" in line
        assert "g64 182/182" in line
        assert "arguments uniform" in line
        assert line.endswith("quantize would run")

    def test_a_sliding_window_member_says_how_many_blocks_differ(self) -> None:
        differ = {f"model.layers.{i}": "positional" for i in (5, 11, 17, 23)}
        assert "arguments 4 of 25 differ" in summary_line(self._report(arguments_differ=differ))

    def test_what_quantize_would_refuse_is_named(self) -> None:
        report = self._report(recording={"refused": "changes with the hidden states"})
        report["refusals"] = {"predicate": "router.proj: {...}"}
        assert summary_line(report).endswith("refused: predicate, recording")

    def test_custom_code_is_no_longer_a_refusal(self) -> None:
        # A checkpoint carries the source's Python since D-072; the reports of
        # log0385 still carry the key, and it stops nothing.
        report = self._report()
        report["refusals"] = {"custom_code": True, "predicate": None}
        assert summary_line(report).endswith("quantize would run")

    def test_a_recording_that_disagrees_with_the_captures_is_named(self) -> None:
        line = summary_line(self._report(recording={"own": [], "disagree": ["a", "b"]}))
        assert line.endswith("refused: recording disagrees at 2 blocks")

    def test_a_deferred_member_says_so(self) -> None:
        report = {
            "family": "gemma4",
            "deferred": "after the others",
            "failed": {"step": "load", "error": "Received 60 parameters not in model"},
        }
        assert summary_line(report).endswith("(deferred)")

    def test_a_failure_names_its_step(self) -> None:
        report = {"family": "llama", "failed": {"step": "load", "error": "401 Client Error"}}
        assert summary_line(report) == "llama       FAILED at load: 401 Client Error"


class TestArgumentsOfTheCommandLine:
    def test_a_stage_or_the_list_is_needed(self) -> None:
        with pytest.raises(SystemExit):
            _parse([])
        assert _parse(["--list"]).list
        assert _parse(["--stage", "probe", "--family", "gpt2"]).family == ["gpt2"]

    def test_the_list_names_every_member_and_what_sets_one_apart(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert support_matrix.main(["--list"]) == 0
        out = capsys.readouterr().out.splitlines()
        assert len(out) == len(FAMILIES)
        assert sum("gated" in line for line in out) == 2
        (gpt2,) = [line for line in out if line.startswith("gpt2 ")]
        assert "1024 tokens" in gpt2
        (gemma4,) = [line for line in out if line.startswith("gemma4")]
        assert "deferred" in gemma4
        # The five quantize calibrates staggered by default say which cell
        # its defaults make (D-082); no other line does.
        noted = [line.split()[0] for line in out if "at quantize's defaults" in line]
        assert sorted(noted) == sorted(support_matrix.OPENS_WITH_BOS)
        (llama,) = [line for line in out if line.startswith("llama ")]
        assert "at quantize's defaults: llama+staggered" in llama

    def test_the_cells_stage_needs_the_families_it_runs_named(self) -> None:
        with pytest.raises(SystemExit):
            _parse(["--stage", "cell"])
        assert _parse(["--stage", "cell", "--family", "gpt2"]).family == ["gpt2"]
        assert _parse(["--stage", "cells"]).family is None
        assert not _parse(["--stage", "cells"]).again

    def test_the_queue_leaves_a_deferred_member_out_unless_it_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        queued: list[list[str]] = []

        def queue(members: list[Member], cells: Path, *, again: bool) -> int:  # noqa: ARG001
            queued.append([member.family for member in members])
            return 0

        monkeypatch.setattr(support_matrix, "run_cells", queue)
        assert support_matrix.main(["--stage", "cells"]) == 0
        assert support_matrix.main(["--stage", "cells", "--family", "gemma4"]) == 0
        assert "gemma4" not in queued[0]
        assert len(queued[0]) == len(FAMILIES) - 1
        assert queued[1] == ["gemma4"]


# A Llama 3.2 1B's shape, which the rules of mround/planner read, and GPT-2's,
# which they do not.
LLAMA = {
    "model_type": "llama",
    "hidden_size": 2048,
    "num_hidden_layers": 16,
    "intermediate_size": 8192,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}
GPT2 = {"model_type": "gpt2", "n_positions": 1024, "n_embd": 768, "n_layer": 12, "n_head": 12}


def _member(tmp_path: Path, config: dict[str, Any], **fields: Any) -> Member:
    directory = tmp_path / str(config["model_type"])
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return Member(str(config["model_type"]), str(config["model_type"]), str(directory), **fields)


class TestPlan:
    """What a cell is planned to run, from its configuration alone (D-074)."""

    def test_a_member_that_fits_runs_whole_at_the_recipe_s_length(self, tmp_path: Path) -> None:
        plan = plan_cell(_member(tmp_path, LLAMA), budget=int(29.2e9))
        assert (plan["seq_len"], plan["micro_batches"], plan["note"]) == (2048, 1, None)
        assert 0 < plan["predicted_peak_bytes"] <= plan["budget_bytes"] == int(29.2e9)
        assert plan["predicted_seconds"] > 0

    def test_a_member_past_the_budget_runs_in_the_fewest_pieces_that_fit(
        self, tmp_path: Path
    ) -> None:
        member = _member(tmp_path, LLAMA)
        whole = plan_cell(member, budget=int(29.2e9))["predicted_peak_bytes"]
        plan = plan_cell(member, budget=whole - 1)
        assert plan["micro_batches"] > 1
        assert plan["predicted_peak_bytes"] < whole
        assert plan["note"].startswith(f"in {plan['micro_batches']} pieces, since whole")
        # Pieces cost time, which the plan carries into the queue's order.
        assert plan["predicted_seconds"] > plan_cell(member, budget=whole)["predicted_seconds"]

    def test_a_member_no_number_of_pieces_fits_is_left_for_quantize_to_refuse(
        self, tmp_path: Path
    ) -> None:
        plan = plan_cell(_member(tmp_path, LLAMA), budget=1)
        assert plan["micro_batches"] == 1
        assert plan["note"].endswith("so quantize will refuse it")

    def test_a_model_the_rules_cannot_read_runs_at_its_positions_unpredicted(
        self, tmp_path: Path
    ) -> None:
        plan = plan_cell(_member(tmp_path, GPT2, seq_len=1024))
        assert (plan["seq_len"], plan["micro_batches"]) == (1024, 1)
        assert plan["predicted_seconds"] is None
        assert plan["note"].startswith("nothing predicted:")

    def test_a_length_past_the_positions_is_cut_to_them(self, tmp_path: Path) -> None:
        # The member says 2,048; the configuration has 1,024 (D-071).
        assert plan_cell(_member(tmp_path, GPT2))["seq_len"] == 1024


def _run_file(*, pieces: int = 1, dense: bool = True, packing: str = "filter") -> dict[str, Any]:
    """A run record as quantize writes it, at today's default remainder unless ``dense`` is off."""
    return {
        "model": "org/model",
        "model_revision": "ab12cd34",
        "scheme": {"bits": 4, "group_size": 64, "symmetry": "sym", "scale_init": "observed_range"},
        "dense_remainder": dense,
        # As quantize writes it: every field of the recipe.
        "tuning": {
            "iters": 200,
            "batch_size": 8,
            "n_samples": 128,
            "seq_len": 2048,
            "lr": None,
            "minmax_lr": None,
            "gradient_accumulate_steps": 1,
            "suppress_outliers": None,
            "micro_batches": pieces,
        },
        "calibration": {
            "source": "NeelNanda/pile-10k",
            "packing": packing,
            "seed": 42,
            "content_hash": "dadd95c3",
        },
        "result": {
            "total_seconds": 3600.0,
            "peak_memory_bytes": 9_000_000_000,
            "bits_per_weight": 4.53,
            "blocks": 16,
            "reverted": 0,
            "mean_improvement": 0.4,
            "own_arguments": [],
            "skipped": [],
        },
    }


def _cell_report(original: float = 10.0, rtn: float = 12.0, mround: float = 10.8) -> dict[str, Any]:
    return {
        "family": "llama",
        "plan": {"predicted_seconds": 3500, "predicted_peak_bytes": 8_900_000_000},
        "revision": "ab12cd34",
        "quantize": {
            "seconds": 3600.0,
            "bits_per_weight": 4.53,
            "micro_batches": 1,
            "dense_remainder": True,
        },
        "rtn": {"seconds": 12.5, "peak_memory_bytes": 3_000_000_000, "bits_per_weight": 4.53},
        "perplexity": {
            "scores": {"original": original, "rtn": rtn, "quantized": mround},
            "seconds": {"original": 30.0, "rtn": 25.0, "quantized": 26.0},
            "evaluation": {"dataset": "wikitext2", "tokens": 65504, "seq_len": 2048},
        },
        "generation": {
            "original": {"text": "Rayleigh scattering.", "chat_template": True, "seconds": 1.0},
            "quantized": {"text": "Rayleigh scattering!", "chat_template": True, "seconds": 1.1},
        },
    }


# Where a row is written, as capture_environment returns it, with the snapshot.
ENVIRONMENT = {"mlx_lm": "0.31.3", "packages": None, "model_revision": "ab12cd34"}
# Seconds of tuning the queue's plan predicts, or None for a model it cannot read.
PREDICTED = {"llama": 5800, "qwen2": 3560, "gpt2": None, "phi3": 16060}


class TestRow:
    """The ``support`` row a cell writes (D-074)."""

    MEMBER = Member("llama", "llama", "org/model")

    def _record(self, report: dict[str, Any], run: dict[str, Any]) -> Any:
        return cell_record(
            self.MEMBER,
            report,
            run,
            disk={"quantized": 700_000_000, "rtn": 700_000_001},
            environment=dict(ENVIRONMENT),
        )

    def test_a_row_sets_mround_against_round_to_nearest_and_the_original(self) -> None:
        record = self._record(_cell_report(), _run_file())
        assert record.kind == "support"
        assert record.model == "org/model"
        assert record.perplexity == {"original": 10.0, "rtn": 12.0, "quantized": 10.8}
        assert record.scheme == {
            "bits": 4,
            "group_size": 64,
            "symmetry": "sym",
            "scale_init": "observed_range",
            "dense_remainder": True,
        }
        assert record.tuning["micro_batches"] == 1
        assert record.calibration == {
            "source": "NeelNanda/pile-10k",
            "packing": "filter",
            "seed": 42,
            "content_hash": "dadd95c3",
        }
        assert "the remainder left dense" in record.notes
        assert "keep_remainder_dense" not in record.notes
        assert record.environment["model_revision"] == "ab12cd34"
        assert record.memory["mround_predicted_peak_bytes"] == 8_900_000_000
        assert record.cost["predicted_seconds"] == 3500
        assert record.storage["rtn_disk_bytes"] == 700_000_001
        assert "MRound against round-to-nearest -10.00% on perplexity" in record.notes
        assert "mlx-lm 0.31.3" in record.notes

    def test_a_row_names_the_family_and_carries_both_generations(self) -> None:
        evaluation = self._record(_cell_report(), _run_file()).evaluation
        assert (evaluation["family"], evaluation["architecture"]) == ("llama", "llama")
        assert evaluation["generation"]["original"] == {
            "text": "Rayleigh scattering.",
            "chat_template": True,
        }
        assert evaluation["generation"]["quantized"]["text"] == "Rayleigh scattering!"
        assert evaluation["generation"]["max_tokens"] == support_matrix.GENERATED_TOKENS

    def test_a_run_in_pieces_says_why(self) -> None:
        notes = self._record(_cell_report(), _run_file(pieces=2)).notes
        assert "in 2 pieces since whole it was predicted past the budget" in notes

    def test_a_number_that_is_not_finite_is_stored_as_none_and_named(self, tmp_path: Path) -> None:
        from mround.eval.results import append_record  # noqa: PLC0415

        record = self._record(_cell_report(rtn=math.nan), _run_file())
        assert record.perplexity["rtn"] is None
        assert record.notes.endswith("Not finite, so stored as None: rtn.")
        assert "round-to-nearest ? on perplexity" in record.notes
        # The ledger refuses a number JSON cannot hold; this row it takes.
        ledger = append_record(record, tmp_path / "ledger.jsonl")
        assert json.loads(ledger.read_text(encoding="utf-8"))["perplexity"]["rtn"] is None


class TestLines:
    def test_a_done_cell_reads_as_its_three_perplexities(self) -> None:
        report = {**_cell_report(), "done": True, "ledger_row": 260}
        report["quantize"]["seconds"] = 5400.0
        line = cell_line(report)
        assert line.startswith("llama       perplexity 10.000 original, 12.000 rtn, 10.800 mround")
        assert "(-10.00% against rtn)" in line
        assert line.endswith("4.53 bits  1.50 h  row 260")

    def test_a_cell_written_again_says_its_hours_are_the_tuning_s(self) -> None:
        report = {**_cell_report(), "done": True, "ledger_row": 284}
        report["quantize"]["kept_remainder"] = True
        line = cell_line(report)
        assert line.endswith("1.00 h  row 284  (remainder kept dense, nothing tuned)")

    def test_a_cell_in_pieces_and_one_that_failed_or_never_ran(self) -> None:
        report = {**_cell_report(), "done": True, "ledger_row": 261}
        report["quantize"]["micro_batches"] = 2
        assert " in 2 pieces  row 261" in cell_line(report)
        failed = {"family": "phi3", "failed": {"step": "rtn", "error": "MemoryError: out"}}
        assert cell_line(failed) == "phi3        FAILED at rtn: MemoryError: out"
        assert cell_line({"family": "gpt2"}) == "gpt2        not run"

    def test_the_plan_says_what_it_predicts_or_why_it_does_not(self) -> None:
        member = Member("ministral3", "mistral3", "org/m")
        plan = {
            "seq_len": 2048,
            "predicted_peak_bytes": 24_600_000_000,
            "predicted_seconds": 26640,
            "note": "in 2 pieces, since whole it is predicted at 31.9 GB",
        }
        line = plan_line(member, plan)
        assert line.startswith("ministral3   2048 tokens  peak 24.6 GB   7.40 h")
        assert line.endswith("(in 2 pieces, since whole it is predicted at 31.9 GB)")
        unread = plan_line(Member("gpt2", "gpt2", "g", seq_len=1024), {"seq_len": 1024})
        assert "memory not predicted  time not predicted" in unread


class TestQueue:
    """Shortest predicted first, a process each, a done cell skipped (D-074)."""

    def _queue(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fails: str | None = None
    ) -> tuple[int, list[str], str]:
        members = select(list(PREDICTED))
        monkeypatch.setattr(
            support_matrix,
            "plan_cell",
            lambda member: {"seq_len": 2048, "predicted_seconds": PREDICTED[member.family]},
        )
        ran: list[str] = []

        def child(command: list[str], **_: Any) -> SimpleNamespace:
            family = command[command.index("--family") + 1]
            ran.append(family)
            report = {**_cell_report(), "family": family, "done": True, "ledger_row": 260}
            if family == fails:
                report = {"family": family, "failed": {"step": "quantize", "error": "x"}}
            cells = Path(command[command.index("--cells") + 1])
            (cells / f"{family}.json").write_text(json.dumps(report), encoding="utf-8")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", child)
        code = support_matrix.run_cells(members, tmp_path)
        return code, ran, ""

    def test_the_cells_run_shortest_predicted_first_each_in_its_own_process(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, ran, _ = self._queue(tmp_path, monkeypatch)
        assert code == 0
        # GPT-2, which the rules cannot predict, goes first among the short.
        assert ran == ["gpt2", "qwen2", "llama", "phi3"]
        out = capsys.readouterr().out
        assert f"{(5800 + 3560 + 16060) / 3600:.1f} h of tuning predicted" in out
        assert out.count("perplexity 10.000 original") == 4

    def test_a_done_cell_is_skipped_and_the_queue_can_start_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        done = {**_cell_report(), "family": "llama", "done": True, "ledger_row": 259}
        (tmp_path / "llama.json").write_text(json.dumps(done), encoding="utf-8")
        failed = {"family": "qwen2", "failed": {"step": "quantize", "error": "x"}}
        (tmp_path / "qwen2.json").write_text(json.dumps(failed), encoding="utf-8")
        code, ran, _ = self._queue(tmp_path, monkeypatch)
        assert code == 0
        assert ran == ["gpt2", "qwen2", "phi3"]
        out = capsys.readouterr().out
        # The time still to run leaves out the cell that is done.
        assert f"{(3560 + 16060) / 3600:.1f} h of tuning predicted" in out
        (planned,) = [
            line for line in out.splitlines() if line.startswith(" llama ") and "tokens" in line
        ]
        assert planned.endswith("(done)")

    def test_a_cell_that_fails_leaves_the_others_to_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, ran, _ = self._queue(tmp_path, monkeypatch, fails="qwen2")
        assert code == 1
        assert ran == ["gpt2", "qwen2", "llama", "phi3"]

    def test_a_cell_done_with_its_remainder_rounded_runs_again_and_tunes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from mround.pipeline import loader  # noqa: PLC0415

        # Done before 2026-12-03, so its report says nothing of the remainder.
        before = {**_cell_report(), "family": "llama", "done": True, "ledger_row": 268}
        before["quantize"].pop("dense_remainder")
        (tmp_path / "llama.json").write_text(json.dumps(before), encoding="utf-8")
        (llama,) = select(["llama"])
        # Where the fixture points the queue (_outputs_of_its_own).
        checkpoint = tmp_path / "outputs" / "llama" / "mround"
        checkpoint.mkdir(parents=True)
        rounded = {**_run_file(dense=False), "model": llama.model}
        (checkpoint / "mround_run.json").write_text(json.dumps(rounded), encoding="utf-8")
        monkeypatch.setattr(
            loader, "source_directory", lambda _: tmp_path / "snapshots" / "ab12cd34"
        )
        code, ran, _ = self._queue(tmp_path, monkeypatch)
        assert code == 0
        # Minutes, where the others tune for hours: it goes first.
        assert ran == ["llama", "gpt2", "qwen2", "phi3"]
        out = capsys.readouterr().out
        # Its tuning is not waited for, since it does not run.
        assert f"{(3560 + 16060) / 3600:.1f} h of tuning predicted" in out
        (planned,) = [
            line for line in out.splitlines() if line.startswith(" llama ") and "tokens" in line
        ]
        assert planned.endswith("(remainder kept dense, nothing tuned)")


class TestTheRemainderKept:
    """A cell done with the tensors outside its blocks rounded is not done today (D-080)."""

    def test_a_report_says_whether_its_cell_kept_the_remainder_dense(self, tmp_path: Path) -> None:
        target = tmp_path / "llama.json"
        report = {**_cell_report(), "done": True}
        target.write_text(json.dumps(report), encoding="utf-8")
        assert support_matrix._done(target)
        for rounded in ({}, {"dense_remainder": False}):
            facts = {k: v for k, v in report["quantize"].items() if k != "dense_remainder"}
            changed = {**report, "quantize": {**facts, **rounded}}
            target.write_text(json.dumps(changed), encoding="utf-8")
            assert not support_matrix._done(target), rounded

    def test_a_report_run_again_names_the_row_it_replaces(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = {**_cell_report(), "family": "llama", "done": True, "ledger_row": 268}
        before["quantize"].pop("dense_remainder")
        (tmp_path / "llama.json").write_text(json.dumps(before), encoding="utf-8")
        monkeypatch.setattr(support_matrix, "plan_cell", lambda _: {"seq_len": 2048})
        monkeypatch.setattr(
            support_matrix,
            "run_cell",
            lambda *_, **__: {**_cell_report(), "family": "llama", "done": True, "ledger_row": 285},
        )
        assert support_matrix.run_cell_stage(select(["llama"]), tmp_path) == 0
        after = json.loads((tmp_path / "llama.json").read_text(encoding="utf-8"))
        assert after["ledger_row"] == 285
        assert after["replaces"] == {"ledger_row": 268, "dense_remainder": False}
        assert support_matrix._done(tmp_path / "llama.json")


class TestCell:
    """One cell's steps, with the models stood in for (D-074)."""

    @pytest.fixture
    def cell(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        pytest.importorskip("mlx.core", reason="a cell hands memory back to MLX between steps")
        from mround import api  # noqa: PLC0415

        asked: dict[str, Any] = {}

        def quantize(_model: str, *, output_dir: Path, **kwargs: Any) -> SimpleNamespace:
            asked["quantize"] = kwargs
            output_dir.mkdir(parents=True)
            (output_dir / "model.safetensors").write_bytes(b"0" * 700)
            path = output_dir / "mround_run.json"
            path.write_text(json.dumps(_run_file()), encoding="utf-8")
            return SimpleNamespace(config_path=path)

        def rounded(_model: str, *, output_dir: Path, **kwargs: Any) -> SimpleNamespace:
            asked["rtn"] = kwargs
            output_dir.mkdir(parents=True)
            (output_dir / "model.safetensors").write_bytes(b"0" * 701)
            return SimpleNamespace(bits_per_weight=4.53, quantized=["a", "b"], skipped=[])

        monkeypatch.setattr(api, "quantize", quantize)
        monkeypatch.setattr(api, "quantize_round_to_nearest", rounded)
        monkeypatch.setattr(
            support_matrix,
            "score_three",
            lambda *_, **__: _cell_report()["perplexity"],
        )
        monkeypatch.setattr(
            support_matrix,
            "generate_stock",
            lambda source: {"text": f"from {Path(str(source)).name}", "chat_template": False},
        )
        asked["tmp"] = tmp_path
        return asked

    def _run(self, tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
        member = Member("llama", "llama", "org/model")
        plan = {"seq_len": 2048, "micro_batches": 2, "predicted_seconds": 3500}
        return support_matrix.run_cell(
            member,
            plan,
            outputs=tmp_path / "outputs",
            ledger=tmp_path / "ledger.jsonl",
            environments=tmp_path / "environments",
            **kwargs,
        )

    def test_a_cell_runs_the_defaults_at_its_plan_and_writes_one_row(
        self, cell: dict[str, Any]
    ) -> None:
        tmp_path = cell["tmp"]
        stale = tmp_path / "outputs" / "llama" / "mround" / "model-00002-of-00002.safetensors"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"left by a run that was stopped")
        report = self._run(tmp_path)
        assert report.get("failed") is None
        assert report["done"] is True
        assert report["ledger_row"] == 1
        assert not stale.exists(), "a cell that was not done starts over"
        recipe = cell["quantize"]["tuning"]
        assert (recipe.seq_len, recipe.micro_batches, recipe.iters, recipe.n_samples) == (
            2048,
            2,
            200,
            128,
        )
        assert (cell["quantize"]["bits"], cell["quantize"]["group_size"]) == (4, 64)
        assert (cell["rtn"]["bits"], cell["rtn"]["group_size"]) == (4, 64)
        # Today's default remainder, kept dense, in both arms (D-080).
        assert cell["quantize"]["dense_remainder"] is True
        assert cell["rtn"]["dense_remainder"] is True
        assert cell["quantize"]["packing"] == "filter"
        assert report["revision"] == "ab12cd34"
        assert report["generation"]["quantized"]["text"] == "from mround"
        (row,) = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        row = json.loads(row)
        assert row["kind"] == "support"
        assert row["storage"]["disk_bytes"] == 700
        assert row["storage"]["rtn_disk_bytes"] == 701
        assert row["environment"]["model_revision"] == "ab12cd34"
        manifest = tmp_path / "environments" / f"{row['environment']['packages']}.json"
        assert manifest.is_file(), "the manifest the row cites is written beside it"

    def test_a_step_that_fails_is_named_and_writes_no_row(
        self, cell: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround import api  # noqa: PLC0415

        def refuses(*_: Any, **__: Any) -> None:
            msg = "the predicate acts on lm_head"
            raise RuntimeError(msg)

        monkeypatch.setattr(api, "quantize_round_to_nearest", refuses)
        report = self._run(cell["tmp"])
        assert report["failed"] == {
            "step": "rtn",
            "error": "RuntimeError: the predicate acts on lm_head",
        }
        assert "done" not in report
        assert not (cell["tmp"] / "ledger.jsonl").exists()

    @staticmethod
    def _stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: dict[str, Any]) -> Path:
        # What a cell that stopped after its tuning leaves: a checkpoint and,
        # written last, its run record; and the snapshot the cache holds now.
        from mround.pipeline import loader  # noqa: PLC0415

        kept = tmp_path / "outputs" / "llama" / "mround"
        kept.mkdir(parents=True)
        (kept / "model.safetensors").write_bytes(b"0" * 702)
        (kept / "mround_run.json").write_text(json.dumps(run), encoding="utf-8")
        snapshot = tmp_path / "hub" / "snapshots" / "ab12cd34"
        monkeypatch.setattr(loader, "source_directory", lambda _: snapshot)
        return kept

    def test_a_cell_stopped_after_its_tuning_keeps_what_the_tuning_made(
        self, cell: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kept = self._stopped(cell["tmp"], monkeypatch, _run_file(pieces=2))
        report = self._run(cell["tmp"])
        assert report["done"] is True
        assert "quantize" not in cell, "a finished checkpoint of this cell's is not tuned again"
        assert report["quantize"]["kept"] is True
        assert "rtn" in cell, "round-to-nearest is built again"
        assert (kept / "model.safetensors").stat().st_size == 702

    @pytest.mark.parametrize(
        ("change", "fresh"),
        [
            ({"tuning": {**_run_file()["tuning"], "micro_batches": 1}}, False),
            ({"model_revision": "ffff0000"}, False),
            ({"scheme": {**_run_file()["scheme"], "group_size": 128}}, False),
            ({"calibration": {**_run_file()["calibration"], "packing": "staggered"}}, False),
            ({}, True),
        ],
    )
    def test_a_checkpoint_of_another_run_or_asked_again_is_made_again(
        self,
        cell: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        change: dict[str, Any],
        fresh: bool,
    ) -> None:
        self._stopped(cell["tmp"], monkeypatch, {**_run_file(pieces=2), **change})
        report = self._run(cell["tmp"], fresh=fresh)
        assert report["done"] is True
        assert "quantize" in cell
        assert report["quantize"]["kept"] is False

    def test_a_cell_rounded_outside_its_blocks_keeps_them_and_tunes_nothing(
        self, cell: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A cell from before 2026-12-03: its blocks stand, its checkpoint is
        # written again with the tensors outside them dense, round-to-nearest
        # is built at that coverage, and the row says how (D-080).
        from mround import api  # noqa: PLC0415

        target = self._stopped(cell["tmp"], monkeypatch, _run_file(pieces=2, dense=False))

        def keep(checkpoint: Path, *, output_dir: Path, model: str) -> SimpleNamespace:
            cell["kept_from"] = (checkpoint, model)
            output_dir.mkdir(parents=True)
            (output_dir / "model.safetensors").write_bytes(b"0" * 703)
            run = {**_run_file(pieces=2), "kept_remainder": {"from": str(checkpoint)}}
            (output_dir / "mround_run.json").write_text(json.dumps(run), encoding="utf-8")
            return SimpleNamespace(describe=lambda: "14 block layers carried over")

        monkeypatch.setattr(api, "keep_remainder_dense", keep)
        report = self._run(cell["tmp"])
        assert report["done"] is True, report.get("failed")
        assert "quantize" not in cell, "nothing is tuned"
        assert cell["kept_from"] == (target, "org/model")
        assert (target / "model.safetensors").stat().st_size == 703
        assert not (target.parent / support_matrix.KEPT_DENSE).exists()
        assert cell["rtn"]["dense_remainder"] is True
        facts = report["quantize"]
        assert (facts["dense_remainder"], facts["kept_remainder"], facts["kept"]) == (
            True,
            True,
            False,
        )
        (line,) = (cell["tmp"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        row = json.loads(line)
        assert row["scheme"]["dense_remainder"] is True
        assert "kept dense afterwards by keep_remainder_dense, nothing tuned again" in row["notes"]
        assert "the remainder left dense" in row["notes"]

    def test_a_checkpoint_written_again_and_left_alone_is_taken_up(
        self, cell: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Stopped once the checkpoint it read was gone and before the one it
        # wrote took its place: that one is whole, so it is the cell's.
        target = self._stopped(cell["tmp"], monkeypatch, _run_file(pieces=2))
        target.rename(target.parent / support_matrix.KEPT_DENSE)
        report = self._run(cell["tmp"])
        assert report["done"] is True
        assert "quantize" not in cell
        assert report["quantize"]["kept"] is True
        assert (target / "model.safetensors").stat().st_size == 702

    def test_a_staggered_cell_asks_quantize_for_its_packing(self, cell: dict[str, Any]) -> None:
        member = support_matrix.varied(Member("llama", "llama", "org/model"), "staggered")
        report = support_matrix.run_cell(
            member,
            {"seq_len": 2048, "micro_batches": 1, "predicted_seconds": 3500},
            outputs=cell["tmp"] / "outputs",
            ledger=cell["tmp"] / "ledger.jsonl",
            environments=cell["tmp"] / "environments",
        )
        assert report["done"] is True
        assert cell["quantize"]["packing"] == "staggered"
        assert cell["quantize"]["tuning"].suppress_outliers is None


class TestVariants:
    """A cell at a change to the default recipe is a cell of its own (D-076)."""

    def test_a_varied_member_is_named_apart_and_runs_the_changed_recipe(self) -> None:
        (llama,) = select(["llama"])
        outliers = support_matrix.varied(llama, "outliers")
        assert (outliers.family, outliers.base, outliers.variant) == (
            "llama+outliers",
            "llama",
            "outliers",
        )
        assert support_matrix.varied(llama, None) is llama
        recipe = support_matrix._recipe(outliers, 2048, 2)
        assert (recipe.suppress_outliers, recipe.seq_len, recipe.micro_batches) == (True, 2048, 2)
        assert support_matrix._recipe(llama, 2048).suppress_outliers is None

    def test_an_unknown_variant_is_refused(self) -> None:
        (llama,) = select(["llama"])
        with pytest.raises(SystemExit, match="no variant 'louder'"):
            support_matrix.varied(llama, "louder")
        with pytest.raises(SystemExit):
            _parse(["--stage", "cell", "--family", "llama", "--variant", "louder"])

    def test_a_varied_row_says_what_changed(self) -> None:
        outliers = support_matrix.varied(Member("llama", "llama", "org/model"), "outliers")
        run = _run_file()
        run["tuning"] = {**run["tuning"], "suppress_outliers": True}
        record = cell_record(
            outliers,
            _cell_report(),
            run,
            disk={"quantized": 1, "rtn": 1},
            environment=dict(ENVIRONMENT),
        )
        assert record.tuning["suppress_outliers"] is True
        assert (record.evaluation["family"], record.evaluation["variant"]) == ("llama", "outliers")
        assert "with the outlier suppressed loss on" in record.notes
        assert record.notes.startswith("A1's support matrix under D-067 and D-074: llama (llama)")

    def test_a_default_row_carries_no_variant(self) -> None:
        record = cell_record(
            Member("llama", "llama", "org/model"),
            _cell_report(),
            _run_file(),
            disk={"quantized": 1, "rtn": 1},
            environment=dict(ENVIRONMENT),
        )
        assert "suppress_outliers" not in record.tuning
        assert "variant" not in record.evaluation

    def test_the_queue_hands_each_process_the_family_and_the_variant(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(support_matrix, "plan_cell", lambda _: {"predicted_seconds": 1})
        commands: list[list[str]] = []

        def child(command: list[str], **_: Any) -> SimpleNamespace:
            commands.append(command)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", child)
        members = [support_matrix.varied(member, "outliers") for member in select(["llama"])]
        support_matrix.run_cells(members, tmp_path)
        (command,) = commands
        assert command[command.index("--family") + 1] == "llama"
        assert command[command.index("--variant") + 1] == "outliers"

    def test_the_staggered_variant_changes_the_packing_and_not_the_recipe(self) -> None:
        (llama,) = select(["llama"])
        staggered = support_matrix.varied(llama, "staggered")
        assert (staggered.family, staggered.variant) == ("llama+staggered", "staggered")
        assert support_matrix._packing(staggered) == "staggered"
        assert support_matrix._packing(llama) == "filter"
        assert support_matrix._recipe(staggered, 2048, 2) == support_matrix._recipe(llama, 2048, 2)
        assert _parse(["--stage", "cells", "--variant", "staggered"]).variant == "staggered"

    def test_the_cell_at_quantize_s_defaults_is_staggered_where_every_text_opens(self) -> None:
        # D-082: quantize staggers by default where the tokenizer begins every
        # text with its beginning of sequence token, so such a member's cell
        # at the defaults is its staggered one, and its base cell, asked for
        # the reference's sequences by name, is not.
        for member in FAMILIES:
            default = support_matrix.at_default(member)
            if member.base in support_matrix.OPENS_WITH_BOS:
                staggered = (f"{member.base}+staggered", "staggered")
                assert (default.family, default.variant) == staggered
            else:
                assert default is member
            assert support_matrix._packing(member) == support_matrix.BASE_PACKING == "filter"
        assert {member.family for member in FAMILIES} >= support_matrix.OPENS_WITH_BOS
        (llama,) = select(["llama"])
        with pytest.raises(ValueError, match="variant"):
            support_matrix.at_default(support_matrix.varied(llama, "staggered"))

    def test_the_members_said_to_open_every_text_are_those_their_diagnoses_found(
        self,
    ) -> None:
        # Each diagnosis took the view of the windows begun only for a
        # tokenizer that begins every text it encodes with the token
        # (_bos_view), so the reports on disk say which members do.
        reports = support_matrix.DIAGNOSES
        if not reports.is_dir():
            pytest.skip("the diagnoses' reports are not in this tree")
        diagnosed = {}
        for member in FAMILIES:
            path = reports / f"{member.family}.json"
            report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            if "bos" in report:
                diagnosed[member.family] = report["bos"] is not None
        assert set(diagnosed) >= support_matrix.OPENS_WITH_BOS
        assert {family for family, opens in diagnosed.items() if opens} == (
            support_matrix.OPENS_WITH_BOS
        )

    def test_the_packing_stage_reads_each_tokenizer_as_quantize_does(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from mround.pipeline import loader  # noqa: PLC0415

        class Tokenizer:
            def __init__(self, opens: bool) -> None:
                self.bos_token_id = 1 if opens else None

            def encode(self, text: str) -> list[int]:
                ids = [ord(character) for character in text]
                return [1, *ids] if self.bos_token_id is not None else ids

        loaded: list[tuple[str, bool]] = []

        def load_model(model: str, *, lazy: bool = False) -> SimpleNamespace:
            loaded.append((model, lazy))
            if model.startswith("broken/"):
                msg = "no such repository"
                raise ValueError(msg)
            opens = model in {"meta-llama/Llama-3.2-1B-Instruct", "org/opens"}
            return SimpleNamespace(tokenizer=Tokenizer(opens))

        monkeypatch.setattr(loader, "load_model", load_model)
        members = select(["llama", "qwen2"])
        assert support_matrix.run_packing(members) == 0
        out = capsys.readouterr().out
        assert "llama       staggered  at quantize's defaults: llama+staggered" in out
        assert "qwen2       filter     at quantize's defaults: qwen2" in out
        assert "2 of 2 as the matrix records them" in out
        # Weights left on disk: the tokenizer is all the stage reads.
        assert all(lazy for _, lazy in loaded)
        # A tokenizer the matrix misreads, or a member that will not load,
        # fails the stage and says so.
        misread = [Member("qwen2", "qwen2", "org/opens"), Member("gpt2", "gpt2", "broken/x")]
        assert support_matrix.run_packing(misread) == 1
        out = capsys.readouterr().out
        assert "qwen2       staggered  at quantize's defaults: qwen2; the matrix says filter" in out
        assert "gpt2        not loaded: ValueError: no such repository" in out
        assert "0 of 2 as the matrix records them" in out
        with pytest.raises(SystemExit):
            _parse(["--stage", "packing", "--variant", "staggered"])
        assert _parse(["--stage", "packing"]).stage == "packing"

    def test_a_checkpoint_calibrated_one_way_is_not_a_cell_of_the_other(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.pipeline import loader  # noqa: PLC0415

        monkeypatch.setattr(
            loader, "source_directory", lambda _: tmp_path / "snapshots" / "ab12cd34"
        )
        member = Member("llama", "llama", "org/model")
        staggered = support_matrix.varied(member, "staggered")
        recipe = support_matrix._recipe(member, 2048)
        filtered, shifted = tmp_path / "filter.json", tmp_path / "staggered.json"
        filtered.write_text(json.dumps(_run_file()), encoding="utf-8")
        shifted.write_text(json.dumps(_run_file(packing="staggered")), encoding="utf-8")
        assert support_matrix._finished(filtered, member, recipe)
        assert not support_matrix._finished(filtered, staggered, recipe)
        assert support_matrix._finished(shifted, staggered, recipe)
        assert not support_matrix._finished(shifted, member, recipe)

    def test_a_staggered_row_says_so(self) -> None:
        staggered = support_matrix.varied(Member("llama", "llama", "org/model"), "staggered")
        record = cell_record(
            staggered,
            _cell_report(),
            _run_file(packing="staggered"),
            disk={"quantized": 1, "rtn": 1},
            environment=dict(ENVIRONMENT),
        )
        assert record.calibration["packing"] == "staggered"
        assert record.evaluation["variant"] == "staggered"
        assert "without the beginning of sequence token (variant staggered, D-079)" in record.notes
        assert "suppress_outliers" not in record.tuning

    def test_a_finished_checkpoint_of_the_default_is_not_a_variant_s(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.pipeline import loader  # noqa: PLC0415

        snapshot = tmp_path / "snapshots" / "ab12cd34"
        monkeypatch.setattr(loader, "source_directory", lambda _: snapshot)
        run = _run_file()
        path = tmp_path / "mround_run.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        member = Member("llama", "llama", "org/model")
        assert support_matrix._finished(path, member, support_matrix._recipe(member, 2048))
        outliers = support_matrix.varied(member, "outliers")
        assert not support_matrix._finished(path, outliers, support_matrix._recipe(outliers, 2048))


class TestDiagnosis:
    """What the diagnosis reads off two checkpoints (D-076)."""

    def test_positions_are_read_in_spans_four_times_as_long_each(self) -> None:
        np = pytest.importorskip("numpy")
        nlls = np.arange(20, dtype=np.float64)[None, :].repeat(2, axis=0)
        spans = support_matrix._spans(nlls)
        assert list(spans) == ["0-0", "1-3", "4-15", "16-19"]
        assert spans["1-3"] == 2.0
        assert spans["16-19"] == 17.5

    def test_the_lines_say_what_each_view_found(self) -> None:
        row = {"block": 1, "rtn": [9.0, 1.0], "quantized": [4.5, 2.0], "peak_first": 900.0}
        report = {
            "family": "llama",
            "tokens": 16384,
            "window": 2048,
            "perplexity": {"original": 13.7, "rtn": 16.8, "quantized": 20.8},
            "kl": {"rtn": 0.12, "quantized": 0.2},
            "remainder_kept": {"rtn": 15.0, "quantized": 19.0},
            "prefix": [16.9, 18.0],
            "positions": {
                arm: {"0-0": 5.0 + index, "1-3": 4.0}
                for index, arm in enumerate(("rtn", "quantized"))
            },
            "local": {"first": [row], "second": [row]},
        }
        lines = support_matrix.diagnosis_lines(report)
        assert lines[0].startswith("llama: on 16384 tokens in windows of 2048: perplexity 13.700")
        assert lines[0].endswith("divergence from the original 0.1200 rtn, 0.2000 mround")
        # A report taken before D-078: no window by window, and the remainder kept alone.
        assert lines[1].endswith("0-0 +1.000, 1-3 +0.000")
        assert (
            lines[2] == "  the original's remainder kept: 15.000 rtn blocks, 19.000 mround blocks"
        )
        assert lines[3].endswith("16.900, 18.000")
        # 90 percent of round-to-nearest's error at the first position; MRound
        # half of it there and twice it elsewhere.
        assert lines[4].endswith("1:90% 0.50/2.00")
        assert lines[5].startswith("  second window, block:")
        assert len(lines) == 6
        # Only the views named are said, the three always.
        assert support_matrix.diagnosis_lines(report, ("prefix",)) == [*lines[:2], lines[3]]
        assert support_matrix.diagnosis_lines(report, ()) == lines[:2]
        failed = {"family": "phi3", "failed": {"view": "prefix", "error": "MemoryError: out"}}
        assert support_matrix.diagnosis_lines(failed) == [
            "phi3: FAILED at prefix: MemoryError: out"
        ]

    def test_the_diagnosis_and_the_comparison_need_their_families_named(self) -> None:
        for stage in ("diagnose", "recurrence"):
            with pytest.raises(SystemExit):
                _parse(["--stage", stage])
            assert _parse(["--stage", stage, "--family", "llama"]).family == ["llama"]


def _two_llamas() -> tuple[Any, Any]:
    """Two tiny Llamas of one shape, different weights."""
    mx = pytest.importorskip("mlx.core", reason="the views run MLX models")
    llama = pytest.importorskip("mlx_lm.models.llama", reason="an mlx-lm architecture")

    def build(seed: int) -> Any:
        mx.random.seed(seed)
        model = llama.Model(
            llama.ModelArgs(
                model_type="llama",
                hidden_size=32,
                num_hidden_layers=3,
                intermediate_size=64,
                num_attention_heads=2,
                rms_norm_eps=1e-5,
                vocab_size=64,
                num_key_value_heads=1,
            )
        )
        mx.eval(model.parameters())
        return model

    return build(0), build(1)


class TestViews:
    def test_an_arm_against_itself_diverges_by_nothing(self) -> None:
        one, other = _two_llamas()
        ids = list(range(1, 50))
        scored = support_matrix._window_scores(
            {"original": one, "rtn": one, "quantized": other}, ids, 16
        )
        assert scored["nll"]["original"].shape == (3, 15)
        assert abs(scored["kl"]["rtn"]) < 1e-6
        assert scored["kl"]["quantized"] > 1e-3
        assert (scored["nll"]["rtn"] == scored["nll"]["original"]).all()

    def test_without_the_original_nothing_diverges(self) -> None:
        one, _ = _two_llamas()
        scored = support_matrix._window_scores({"rtn": one}, list(range(1, 20)), 8)
        assert scored["kl"] == {}
        assert scored["nll"]["rtn"].shape == (2, 7)

    def test_blocks_put_in_whole_and_put_back(self) -> None:
        from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415

        one, other = _two_llamas()
        ids = list(range(1, 34))
        names = [block.name for block in discover_blocks(one)]
        own = support_matrix._modules(one, names)
        before = support_matrix._window_scores({"one": one}, ids, 16)["nll"]["one"]
        support_matrix._place(one, support_matrix._modules(other, names))
        swapped = support_matrix._window_scores({"one": one}, ids, 16)["nll"]["one"]
        support_matrix._place(one, own)
        after = support_matrix._window_scores({"one": one}, ids, 16)["nll"]["one"]
        assert (before == after).all()
        assert not (before == swapped).all()

    def test_a_block_against_itself_errs_by_nothing_and_peaks_are_read(self) -> None:
        mx = pytest.importorskip("mlx.core")
        from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415

        one, other = _two_llamas()
        blocks = discover_blocks(one)
        names = [block.name for block in blocks]
        arms = {
            "rtn": support_matrix._modules(one, names),
            "quantized": support_matrix._modules(other, names),
        }
        rows = support_matrix._local_errors(one, blocks, arms, mx.array([list(range(1, 17))]))
        assert [row["block"] for row in rows] == [0, 1, 2]
        assert all(row["rtn"] == [0.0, 0.0] for row in rows)
        assert all(row["quantized"][0] > 0.0 and row["quantized"][1] > 0.0 for row in rows)
        assert all(row["peak_first"] > 0.0 and row["peak_rest"] > 0.0 for row in rows)


def _llama(*, tied: bool, seed: int = 0) -> Any:
    """A tiny Llama whose table and layers divide into the cell's groups of 64."""
    mx = pytest.importorskip("mlx.core", reason="the views run MLX models")
    llama = pytest.importorskip("mlx_lm.models.llama", reason="an mlx-lm architecture")
    mx.random.seed(seed)
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=128,
            num_key_value_heads=1,
            tie_word_embeddings=tied,
        )
    )
    mx.eval(model.parameters())
    return model


def _rounded_by_the_run(model: Any, path: str, bits: int) -> Any:
    """``path`` of ``model`` as a run's remainder pass rounds it at ``bits``."""
    from mround import api  # noqa: PLC0415
    from mround.schemes import QuantScheme  # noqa: PLC0415

    bundle: Any = SimpleNamespace(model=model)
    others = {name for name, _ in model.named_modules() if name != path}
    ((_, layer, _),) = api._round_to_nearest_layers(
        bundle, QuantScheme(bits=bits, group_size=64), skip=others
    )
    return layer


class TestRemainder:
    """The remainder at other widths and kept, in both arms at once (D-078)."""

    def test_the_remainder_is_what_a_run_rounds_after_its_block_loop(self) -> None:
        from mround import api  # noqa: PLC0415
        from mround.pipeline.blocks import (  # noqa: PLC0415
            discover_blocks,
            iter_quantizable_modules,
        )

        for tied, expected in (
            (True, ["model.embed_tokens"]),
            (False, ["lm_head", "model.embed_tokens"]),
        ):
            model = _llama(tied=tied)
            paths = support_matrix._remainder_paths(model, discover_blocks(model))
            assert paths == expected
            # The run's own split: the block loop's layers, and everything else.
            bundle: Any = SimpleNamespace(model=model, config={})
            tuned = api._block_linear_paths(bundle)
            every = {path for path, _, eligible in iter_quantizable_modules(model, group_size=64)}
            assert set(paths) == every - tuned

    def test_a_rounded_table_is_what_the_run_writes(self) -> None:
        mx = pytest.importorskip("mlx.core")
        from mround.formats.mlx_export import _tensors_for_layer  # noqa: PLC0415

        model = _llama(tied=False)
        table = model.model.embed_tokens
        # 48 rows at a time, which 128 rows do not divide into, against all at once.
        pieces = support_matrix._rounded(table, 8, mx.bfloat16, rows=48)
        whole = support_matrix._rounded(table, 8, mx.bfloat16)
        assert type(whole).__name__ == "QuantizedEmbedding"
        assert (whole.bits, whole.group_size) == (8, 64)
        written = _tensors_for_layer(
            "t", _rounded_by_the_run(model, "model.embed_tokens", 8), mx.bfloat16
        )
        for name in ("weight", "scales", "biases"):
            assert mx.array_equal(pieces[name], whole[name])
            assert mx.array_equal(whole[name], written[f"t.{name}"].astype(whole[name].dtype))
        assert whole["scales"].dtype == mx.float32
        restored = mx.dequantize(whole.weight, whole.scales, whole.biases, group_size=64, bits=8)
        assert float(mx.max(mx.abs(restored - table.weight))) < 0.01 * float(
            mx.max(mx.abs(table.weight))
        )

    def test_a_rounded_head_is_a_layer_of_its_width(self) -> None:
        mx = pytest.importorskip("mlx.core")
        model = _llama(tied=False)
        head = support_matrix._rounded(model.lm_head, 6, mx.bfloat16)
        assert type(head).__name__ == "QuantizedLinear"
        assert head.bits == 6
        x = mx.random.normal((3, 64))
        assert float(mx.max(mx.abs(head(x) - model.lm_head(x)))) < 0.1 * float(
            mx.max(mx.abs(model.lm_head(x)))
        )

    def test_the_bits_stored_are_mround_s_own_accounting(self) -> None:
        mx = pytest.importorskip("mlx.core")
        from mlx import nn  # noqa: PLC0415
        from mlx.utils import tree_flatten, tree_unflatten  # noqa: PLC0415

        from mround import api  # noqa: PLC0415
        from mround.schemes import QuantScheme  # noqa: PLC0415

        dense_model = _llama(tied=True)
        bundle: Any = SimpleNamespace(model=dense_model, dtype=mx.bfloat16)
        layers = {
            path: layer
            for path, layer, _ in api._round_to_nearest_layers(bundle, QuantScheme(bits=4))
            if layer is not None
        }
        replaced = {f"{path}.weight" for path in layers}
        dense = {
            name: array
            for name, array in tree_flatten(dense_model.parameters())
            if name not in replaced
        }
        held = _llama(tied=True)
        nn.quantize(held, group_size=64, bits=4)
        expected = api._storage(bundle, layers, dense).bits_per_weight
        assert support_matrix._stored_bits(held, 16) == pytest.approx(expected, rel=1e-12)
        # Its table at 8 bits, as a run given 8 bits for its remainder stores it.
        table = support_matrix._rounded(dense_model.model.embed_tokens, 8, mx.bfloat16)
        held.update_modules(tree_unflatten([("model.embed_tokens", table)]))
        layers["model.embed_tokens"] = _rounded_by_the_run(dense_model, "model.embed_tokens", 8)
        wider = api._storage(bundle, layers, dense).bits_per_weight
        assert wider > expected
        assert support_matrix._stored_bits(held, 16) == pytest.approx(wider, rel=1e-12)

    def test_the_view_scores_each_width_and_puts_each_arm_s_own_back(self) -> None:
        mx = pytest.importorskip("mlx.core")
        from mlx import nn  # noqa: PLC0415

        from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415

        original = _llama(tied=True)
        # One arm is the original with its table alone rounded, the other another model.
        table_only = _llama(tied=True)
        nn.quantize(
            table_only,
            group_size=64,
            bits=4,
            class_predicate=lambda path, _: path == "model.embed_tokens",
        )
        other = _llama(tied=True, seed=1)
        nn.quantize(other, group_size=64, bits=4)
        models = {"original": original, "rtn": table_only, "quantized": other}
        ids = list(range(1, 66))
        scored = support_matrix._window_scores(models, ids, 16)
        three = {
            "perplexity": {
                arm: support_matrix._perplexity(nll) for arm, nll in scored["nll"].items()
            },
            "kl": scored["kl"],
        }
        own = (table_only.model.embed_tokens, other.model.embed_tokens)
        view = support_matrix._remainder_view(
            models, discover_blocks(original), ids, 16, mx.bfloat16, three
        )
        assert view["modules"] == ["model.embed_tokens"]
        assert view["weights"] == 128 * 64
        assert view["dtype_bits"] == 16
        widths = view["widths"]
        assert list(widths) == ["4", "6", "8", "kept"]
        assert widths["4"]["perplexity"] == {
            arm: three["perplexity"][arm] for arm in ("rtn", "quantized")
        }
        # The original's table back in the arm that differed from it by its table alone.
        assert widths["kept"]["kl"]["rtn"] < 1e-6
        assert widths["kept"]["perplexity"]["rtn"] == pytest.approx(three["perplexity"]["original"])
        assert widths["8"]["kl"]["rtn"] < widths["4"]["kl"]["rtn"]
        stored = [widths[width]["bits_per_weight"] for width in ("4", "6", "8", "kept")]
        assert stored == sorted(stored)
        assert len(set(stored)) == len(stored)
        assert (table_only.model.embed_tokens, other.model.embed_tokens) == own

    def test_what_the_checkpoints_did_with_the_remainder_is_read_off_them(self) -> None:
        pytest.importorskip("mlx.core")
        from mlx import nn  # noqa: PLC0415

        from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415

        original = _llama(tied=True)
        paths = support_matrix._remainder_paths(original, discover_blocks(original))
        rounded = _llama(tied=True)
        nn.quantize(rounded, group_size=64, bits=4)
        blocks_only = _llama(tied=True)
        nn.quantize(
            blocks_only,
            group_size=64,
            bits=4,
            class_predicate=lambda path, module: (
                path.startswith("model.layers.") and hasattr(module, "to_quantized")
            ),
        )
        made = support_matrix._made_remainder
        assert made({"rtn": rounded, "quantized": rounded}, paths) == "4"
        assert made({"rtn": blocks_only, "quantized": blocks_only}, paths) == "kept"
        with pytest.raises(ValueError, match="remainders differ"):
            made({"rtn": rounded, "quantized": blocks_only}, paths)

    def test_a_kept_remainder_comes_first_and_the_cell_s_width_is_rounded(self) -> None:
        mx = pytest.importorskip("mlx.core")
        from mlx import nn  # noqa: PLC0415

        from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415

        def blocks_rounded(seed: int) -> Any:
            model = _llama(tied=True, seed=seed)
            nn.quantize(
                model,
                group_size=64,
                bits=4,
                class_predicate=lambda path, module: (
                    path.startswith("model.layers.") and hasattr(module, "to_quantized")
                ),
            )
            return model

        original = _llama(tied=True)
        models = {"original": original, "rtn": blocks_rounded(0), "quantized": blocks_rounded(1)}
        ids = list(range(1, 66))
        scored = support_matrix._window_scores(models, ids, 16)
        three = {
            "perplexity": {
                arm: support_matrix._perplexity(nll) for arm, nll in scored["nll"].items()
            },
            "kl": scored["kl"],
        }
        view = support_matrix._remainder_view(
            models, discover_blocks(original), ids, 16, mx.bfloat16, three
        )
        assert view["made"] == "kept"
        assert list(view["widths"]) == ["kept", "4", "6", "8"]
        assert view["widths"]["kept"]["perplexity"] == {
            arm: three["perplexity"][arm] for arm in ("rtn", "quantized")
        }
        stored = [view["widths"][width]["bits_per_weight"] for width in ("4", "6", "8", "kept")]
        assert stored == sorted(stored)
        assert support_matrix._remainder_lines(view)[0].startswith(
            "  the remainder at kept, 4 bits, 6 bits, 8 bits, mround storing"
        )

    def test_the_stored_dtype_is_read_from_a_header(self, tmp_path: Path) -> None:
        mx = pytest.importorskip("mlx.core")
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        mx.save_safetensors(
            str(checkpoint / "model.safetensors"),
            {
                "a.weight": mx.zeros((2, 8), dtype=mx.uint32),
                "a.scales": mx.zeros((2, 1), dtype=mx.bfloat16),
            },
        )
        assert support_matrix._stored_dtype(checkpoint) == mx.bfloat16
        with pytest.raises(ValueError, match="no quantized tensor"):
            support_matrix._stored_dtype(tmp_path)


class TestBeginningOfSequence:
    """Windows begun as every calibration sequence is (D-078)."""

    def test_every_window_begins_with_the_prefix(self) -> None:
        mx = pytest.importorskip("mlx.core")
        np = pytest.importorskip("numpy")
        from mlx import nn  # noqa: PLC0415

        one = _llama(tied=True)
        ids = list(range(1, 40))
        scored = support_matrix._window_scores({"one": one}, ids, 16, prefix=7)
        # Fifteen tokens of the text behind the prefix a window: two windows of 39.
        assert scored["nll"]["one"].shape == (2, 15)
        tokens = mx.array([[7, *ids[15:30]]])
        logits = one(tokens[:, :-1]).astype(mx.float32)
        expected = nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")[0]
        assert np.allclose(scored["nll"]["one"][1], np.array(expected))

    def test_only_a_tokenizer_that_begins_every_text_has_the_view(self) -> None:
        one, other = _llama(tied=True), _llama(tied=True, seed=1)
        models = {"original": one, "rtn": one, "quantized": other}
        ids = [3, *range(10, 50)]
        assert support_matrix._bos_view(models, ids, 16, SimpleNamespace(bos_token_id=None)) is None
        assert support_matrix._bos_view(models, ids, 16, SimpleNamespace(bos_token_id=4)) is None
        view = support_matrix._bos_view(models, ids, 16, SimpleNamespace(bos_token_id=3))
        assert view is not None
        assert view["token"] == 3
        assert set(view["perplexity"]) == {"original", "rtn", "quantized"}
        assert abs(view["kl"]["rtn"]) < 1e-6
        assert view["kl"]["quantized"] > 1e-3


class TestNewLines:
    """What the two views of D-078 print."""

    def test_the_remainder_and_the_windows_begun_get_their_lines(self) -> None:
        def width(stored: float, rtn: float, ours: float) -> dict[str, Any]:
            return {
                "bits_per_weight": stored,
                "perplexity": {"rtn": rtn, "quantized": ours},
                "kl": {"rtn": rtn / 100, "quantized": ours / 100},
            }

        report = {
            "family": "llama",
            "tokens": 16384,
            "window": 2048,
            "perplexity": {"original": 13.7, "rtn": 16.8, "quantized": 20.8},
            "kl": {"rtn": 0.12, "quantized": 0.2},
            "remainder_kept": {"rtn": 15.0, "quantized": 19.0},
            "remainder": {
                "widths": {
                    "4": width(4.5, 16.8, 20.8),
                    "6": width(4.92, 15.5, 19.5),
                    "8": width(5.35, 15.1, 19.1),
                    "kept": width(7.89, 15.0, 19.0),
                }
            },
            "bos": {
                "token": 128000,
                "perplexity": {"original": 13.0, "rtn": 15.0, "quantized": 14.0},
                "kl": {"rtn": 0.1, "quantized": 0.05},
                "windows": {"original": [9.0, 9.0], "rtn": [10.0, 20.0], "quantized": [9.0, 19.0]},
            },
            "windows": {"original": [9.0, 9.0], "rtn": [10.0, 20.0], "quantized": [11.0, 30.0]},
            "prefix": [16.9, 18.0],
            "positions": {arm: {"0-0": 5.0} for arm in ("rtn", "quantized")},
            "local": {"first": [], "second": []},
        }
        lines = support_matrix.diagnosis_lines(report)
        assert lines[1] == "  window by window, mround over rtn: 1.10, 1.50"
        assert lines[2] == "  loss by position, mround less rtn: 0-0 +0.000"
        assert lines[3] == (
            "  the remainder at 4 bits, 6 bits, 8 bits, kept, mround storing 4.50, 4.92, 5.35, "
            "7.89 bits per weight: perplexity rtn 16.800, 15.500, 15.100, 15.000; "
            "mround 20.800, 19.500, 19.100, 19.000"
        )
        assert lines[4] == (
            "  and divergence from the original rtn 0.1680, 0.1550, 0.1510, 0.1500; "
            "mround 0.2080, 0.1950, 0.1910, 0.1900"
        )
        assert lines[5] == (
            "  windows begun as calibration's are, with token 128000: perplexity 13.000 "
            "original, 15.000 rtn, 14.000 mround; divergence 0.1000 rtn, 0.0500 mround; "
            "mround over rtn 0.90, 0.95"
        )
        assert lines[6].startswith("  mround's blocks put in one by one: ")
        report["bos"] = None
        assert support_matrix.diagnosis_lines(report)[5] == (
            "  windows begun as calibration's are: the tokenizer begins no text with a token"
        )

    def test_a_cell_without_checkpoints_is_passed_over(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        (member,) = select(["gpt2"])
        code = support_matrix.run_diagnose([member], tmp_path / "diagnose", outputs=tmp_path)
        assert code == 0
        assert not (tmp_path / "diagnose" / "gpt2.json").exists()
        assert "gpt2: no checkpoints in" in capsys.readouterr().out


def _cell_on_disk(monkeypatch: pytest.MonkeyPatch, outputs: Path) -> Member:
    """A tiny cell the diagnosis can load: an original and two rounded arms.

    The loader, the evaluation text and the checkpoints' stored dtype are
    stood in for, so that :func:`support_matrix.diagnose_cell` runs whole on
    three tiny Llamas, windows of 16 tokens, every text begun with token 1.
    """
    mx = pytest.importorskip("mlx.core", reason="the views run MLX models")
    from mlx import nn  # noqa: PLC0415

    from mround.eval import perplexity  # noqa: PLC0415
    from mround.pipeline import loader  # noqa: PLC0415

    member = Member("llama", "llama", "org/model")
    original, rtn, ours = _llama(tied=True), _llama(tied=True), _llama(tied=True, seed=1)
    nn.quantize(rtn, group_size=64, bits=4)
    nn.quantize(ours, group_size=64, bits=4)
    found = {"org/model": original}
    for arm, model in (("rtn", rtn), ("mround", ours)):
        (outputs / member.family / arm).mkdir(parents=True)
        found[str(outputs / member.family / arm)] = model
    tokenizer = SimpleNamespace(bos_token_id=1)

    def load(source: str, **_: Any) -> Any:
        return SimpleNamespace(model=found[str(source)], tokenizer=tokenizer, config={})

    monkeypatch.setattr(loader, "load_model", load)
    monkeypatch.setattr(perplexity, "load_evaluation_text", lambda _: "text")
    # Within the vocabulary of 128 whatever is asked: past its end MLX reads
    # whatever lies beyond the table.
    monkeypatch.setattr(
        perplexity, "_encode_prefix", lambda _t, _x, n: [1, *(2 + i % 120 for i in range(n - 1))]
    )
    monkeypatch.setattr(support_matrix, "EVAL_SEQ_LEN", 16)
    monkeypatch.setattr(support_matrix, "DIAGNOSE_TOKENS", 64)
    monkeypatch.setattr(support_matrix, "_stored_dtype", lambda _: mx.bfloat16)
    return member


class TestTakingViews:
    """The views a diagnosis takes, and a report a view is added to (D-078)."""

    def test_the_three_always_and_the_views_named(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        member = _cell_on_disk(monkeypatch, tmp_path)
        report = support_matrix.diagnose_cell(member, views=("bos",), outputs=tmp_path, tokens=64)
        assert report.get("done"), report.get("failed")
        assert {"perplexity", "kl", "positions", "windows", "bos"} <= set(report)
        assert not {"remainder", "remainder_kept", "prefix", "local"} & set(report)
        # Four windows of sixteen; begun with the token, four of fifteen of the text.
        assert [len(report["windows"][arm]) for arm in ("original", "rtn", "quantized")] == [4] * 3
        assert report["bos"]["token"] == 1
        assert len(report["bos"]["windows"]["quantized"]) == 4
        assert report["windows"]["rtn"] != report["windows"]["quantized"]
        whole = support_matrix.diagnose_cell(member, outputs=tmp_path, tokens=64)
        assert whole.get("done"), whole.get("failed")
        assert list(whole["remainder"]["widths"]) == ["4", "6", "8", "kept"]
        assert len(whole["prefix"]) == 2
        assert [row["block"] for row in whole["local"]["second"]] == [0, 1]
        # The three is the same three, whatever else is taken.
        assert whole["perplexity"] == report["perplexity"]
        assert whole["windows"] == report["windows"]

    def test_a_view_taken_again_joins_the_report_that_was_there(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        member = _cell_on_disk(monkeypatch, tmp_path / "outputs")
        reports = tmp_path / "diagnose"
        first = support_matrix.run_diagnose(
            [member], reports, views=("prefix",), outputs=tmp_path / "outputs"
        )
        assert first == 0
        before = json.loads((reports / "llama.json").read_text(encoding="utf-8"))
        assert "prefix" in before
        assert "bos" not in before
        capsys.readouterr()
        second = support_matrix.run_diagnose(
            [member], reports, views=("bos",), outputs=tmp_path / "outputs"
        )
        assert second == 0
        after = json.loads((reports / "llama.json").read_text(encoding="utf-8"))
        assert after["prefix"] == before["prefix"]
        assert after["bos"]["token"] == 1
        assert after["done"] is True
        out = capsys.readouterr().out
        # What this run took is said, what it kept is not said again.
        assert "windows begun as calibration's are, with token 1" in out
        assert "blocks put in one by one" not in out

    def test_a_failure_now_is_the_report_s_word_whatever_it_said_before(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "llama.json"
        target.write_text(json.dumps({"family": "llama", "prefix": [1.0], "done": True}))
        failed = {"family": "llama", "failed": {"view": "bos", "error": "MemoryError: out"}}
        whole = support_matrix.merged(target, failed)
        assert whole["prefix"] == [1.0]
        assert "done" not in whole
        assert whole["failed"]["view"] == "bos"
        assert support_matrix.merged(tmp_path / "absent.json", failed) == failed

    def test_a_report_of_other_checkpoints_is_replaced_whole(self, tmp_path: Path) -> None:
        # Before 2026-12-03 a report said nothing of its checkpoints, which
        # all rounded their remainder; one taken of a cell whose remainder was
        # kept dense afterwards, or that was calibrated again, is of others.
        target = tmp_path / "llama.json"
        before = {"family": "llama", "prefix": [1.0], "done": True}
        target.write_text(json.dumps(before), encoding="utf-8")
        dense = {"dense_remainder": True, "calibration_hash": "aa"}
        now = {"family": "llama", "checkpoints": dense, "bos": None, "done": True}
        assert support_matrix.merged(target, now) == now
        rounded = {**now, "checkpoints": {**dense, "dense_remainder": False}}
        assert support_matrix.merged(target, rounded)["prefix"] == [1.0]
        target.write_text(
            json.dumps({**before, "checkpoints": {**dense, "calibration_hash": "bb"}}),
            encoding="utf-8",
        )
        assert "prefix" not in support_matrix.merged(target, now)
        target.write_text(json.dumps({**before, "checkpoints": dense}), encoding="utf-8")
        assert support_matrix.merged(target, now)["prefix"] == [1.0]
        # A run that failed before it read them says nothing against the report.
        failed = {"family": "llama", "failed": {"view": "load", "error": "x"}}
        assert support_matrix.merged(target, failed)["prefix"] == [1.0]

    def test_a_diagnosis_says_what_it_was_taken_of(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        member = _cell_on_disk(monkeypatch, tmp_path)
        run = {"dense_remainder": True, "calibration": {"content_hash": "cc"}}
        (tmp_path / "llama" / "mround" / "mround_run.json").write_text(json.dumps(run))
        report = support_matrix.diagnose_cell(member, views=("bos",), outputs=tmp_path, tokens=64)
        assert report["checkpoints"] == {"dense_remainder": True, "calibration_hash": "cc"}

    def test_the_views_are_named_on_the_command_line_and_only_for_the_diagnosis(self) -> None:
        assert _parse(["--stage", "diagnose", "--family", "llama"]).views is None
        args = _parse(["--stage", "diagnose", "--family", "llama", "--views", "bos", "remainder"])
        assert args.views == ["bos", "remainder"]
        for wrong in (
            ["--stage", "diagnose", "--family", "llama", "--views", "everything"],
            ["--stage", "cells", "--views", "bos"],
        ):
            with pytest.raises(SystemExit):
                _parse(wrong)


def _qwen3_5() -> Any:
    """A tiny Qwen3.5: linear attention blocks with a gated delta rule, and one of attention."""
    mx = pytest.importorskip("mlx.core", reason="the rule runs in MLX")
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


@pytest.fixture
def on_the_cpu() -> Any:
    """The CPU stream for one test, where a float32 product is exact to float32.

    On a Mac's GPU the chunked rule's products round their inputs (MEMORY.md
    D-077), which is what the comparison measures there and not what is held
    here: that its three ways are the ones they say they are.
    """
    mx = pytest.importorskip("mlx.core")
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _compared(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The comparison of a tiny Qwen3.5's rule, on 70 tokens, which no chunk divides."""
    from mround.eval import perplexity  # noqa: PLC0415
    from mround.pipeline import loader  # noqa: PLC0415

    model = _qwen3_5()
    monkeypatch.setattr(
        loader,
        "load_model",
        lambda *_, **__: SimpleNamespace(model=model, tokenizer=None, config={}),
    )
    monkeypatch.setattr(perplexity, "load_evaluation_text", lambda _: "text")
    monkeypatch.setattr(perplexity, "_encode_prefix", lambda _t, _x, n: [i % 64 for i in range(n)])
    monkeypatch.setattr(support_matrix, "EVAL_SEQ_LEN", 70)
    return support_matrix.compare_recurrence(Member("qwen3.5", "qwen3_5", "org/model"))


def test_the_three_ways_run_where_the_model_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the default device, the GPU on a Mac, with the rule's own work on the CPU stream.

    What a Mac's GPU does to the products is the comparison's to measure, so
    the bounds here only say the three ways ran and landed near each other.
    """
    from mround.pipeline import recurrences  # noqa: PLC0415

    real = recurrences.gated_delta_chunked
    report = _compared(monkeypatch)
    assert report.get("done"), report.get("failed")
    assert recurrences.gated_delta_chunked is real
    for found in (report, report["arithmetic"], report["products"]):
        assert found["logit_gap"] < 0.05
        assert found["argmax_agreement"] > 0.9


@pytest.mark.usefixtures("on_the_cpu")
class TestTheRecurrenceThreeWays:
    """The kernel, the chunked rule, and the chunked rule on the CPU stream (D-078)."""

    def test_the_rule_s_arithmetic_and_the_products_are_apart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mround.pipeline import recurrences  # noqa: PLC0415

        real = recurrences.gated_delta_chunked
        report = _compared(monkeypatch)
        assert report.get("done"), report.get("failed")
        assert recurrences.gated_delta_chunked is real
        assert "mlx_lm.models.qwen3_5" in report["chunked"]
        assert report["tokens"] == 70
        assert report["logit_gap"] < 1e-4
        assert report["arithmetic"]["logit_gap"] < 1e-4
        assert report["arithmetic"]["argmax_agreement"] == 1.0
        # Here every product is the CPU's, so the GPU's share is nothing.
        assert report["products"]["logit_gap"] < 1e-6
        assert {"kernel_seconds", "chunked_seconds", "cpu_seconds"} <= set(report)

    def test_the_rule_is_put_back_when_the_comparison_fails(self) -> None:
        from mround.pipeline import recurrences  # noqa: PLC0415

        real = recurrences.gated_delta_chunked
        replaced: list[bool] = []
        msg = "a layer failed"

        def fails() -> None:
            with support_matrix._rule_on_the_cpu():
                replaced.append(recurrences.gated_delta_chunked is not real)
                raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match=msg):
            fails()
        assert replaced == [True]
        assert recurrences.gated_delta_chunked is real

    def test_the_line_says_each_comparison(self) -> None:
        measured = {"logit_gap": 2.3e-3, "divergence": 3.6e-6, "argmax_agreement": 0.9995}
        report = {
            "family": "qwen3.5",
            "chunked": ["mlx_lm.models.qwen3_5"],
            "tokens": 2048,
            **measured,
            "arithmetic": {"logit_gap": 3e-6, "divergence": 5e-8, "argmax_agreement": 1.0},
            "products": measured,
            "kernel_seconds": 0.8,
            "chunked_seconds": 0.84,
            "cpu_seconds": 3.1,
            "done": True,
        }
        line = support_matrix.recurrence_line(report)
        assert line.startswith(
            "qwen3.5: chunked in mlx_lm.models.qwen3_5; on 2048 tokens, chunked against the "
            "kernel: gap 2.30e-03 of the largest logit, divergence 3.60e-06 nats, top token "
            "the same at 99.95%; its arithmetic alone"
        )
        assert "chunked on the CPU stream against the kernel: gap 3.00e-06" in line
        assert line.endswith("0.8 s with the kernel, 0.84 s chunked, 3.1 s on the CPU stream")
        # A report taken before D-078 says what it has.
        older = {
            key: value
            for key, value in report.items()
            if key not in {"arithmetic", "products", "cpu_seconds"}
        }
        assert "arithmetic" not in support_matrix.recurrence_line(older)
        failed = {"family": "qwen3.5", "failed": {"error": "ValueError: no"}}
        assert support_matrix.recurrence_line(failed) == "qwen3.5: FAILED: ValueError: no"


@pytest.fixture(scope="module")
def ledger() -> list[dict[str, Any]]:
    """The project's ledger, which the published table is read from."""
    return read_ledger(support_matrix.LEDGER)


def _results_md() -> str:
    """RESULTS.md as this tree carries it: under public/ here, at the root exported."""
    for path in (REPO_ROOT / "public" / "RESULTS.md", REPO_ROOT / "RESULTS.md"):
        if path.is_file():
            return path.read_text(encoding="utf-8")
    pytest.skip("no RESULTS.md in this tree")


class TestPublishedTable:
    """A1's table, each member's cell at quantize's defaults, held to the ledger."""

    def test_results_md_publishes_the_table_the_ledger_makes(
        self, ledger: list[dict[str, Any]]
    ) -> None:
        table = support_matrix.support_table(ledger)
        assert len(table.splitlines()) == 2 + len(LISTED)
        assert table in _results_md()

    @pytest.mark.parametrize("member", LISTED, ids=lambda member: member.family)
    def test_each_member_has_its_cell_at_the_defaults(
        self, ledger: list[dict[str, Any]], member: Member
    ) -> None:
        # One test a cell: the row the table prints is the member's own, at
        # quantize's defaults, its calibration the one quantize's default
        # makes of its tokenizer (D-082), scored and generated from.
        _, row = support_matrix.default_rows(ledger)[member.family]
        evaluation = row["evaluation"]
        assert row["model"] == member.model
        assert evaluation["architecture"] == member.architecture
        assert evaluation.get("variant") == support_matrix.at_default(member).variant
        assert row["scheme"] == {
            "bits": 4,
            "dense_remainder": True,
            "group_size": 64,
            "scale_init": "observed_range",
            "symmetry": "sym",
        }
        opens = member.base in support_matrix.OPENS_WITH_BOS
        assert row["calibration"]["packing"] == ("staggered" if opens else "filter")
        tuning = row["tuning"]
        assert (tuning["iters"], tuning["n_samples"], tuning["seq_len"]) == (
            200,
            128,
            member.seq_len,
        )
        assert all(math.isfinite(value) and value > 0 for value in row["perplexity"].values())
        assert evaluation["requested_tokens"] == support_matrix.EVAL_TOKENS
        assert evaluation["generation"]["quantized"]["text"].strip()

    def test_a_member_not_yet_run_has_no_line(self, ledger: list[dict[str, Any]]) -> None:
        assert "gemma4" not in support_matrix.default_rows(ledger)

    def test_the_row_taken_is_the_latest_at_the_defaults_and_not_retracted(self) -> None:
        def row(family: str, *, variant: str | None = None, dense: bool = True) -> dict[str, Any]:
            evaluation = {"family": family, **({"variant": variant} if variant else {})}
            return {
                "kind": "support",
                "evaluation": evaluation,
                "scheme": {"dense_remainder": dense},
            }

        ledger = [
            row("qwen2"),  # 1, taken
            row("qwen2", dense=False),  # 2, its remainder rounded
            row("qwen2", variant="staggered"),  # 3, not qwen2's cell at the defaults
            row("qwen2"),  # 4, retracted by 5
            {"kind": "retraction", "source": "row 4"},
            row("llama"),  # 6, the reference's sequences, not llama's default
            row("llama", variant="staggered"),  # 7, taken
            row("llama", variant="outliers"),  # 8, another variant
        ]
        chosen = support_matrix.default_rows(ledger)
        assert {family: number for family, (number, _) in chosen.items()} == {
            "llama": 7,
            "qwen2": 1,
        }
        assert list(chosen) == ["llama", "qwen2"]

    def test_the_table_stage_prints_the_table(
        self, capsys: pytest.CaptureFixture[str], ledger: list[dict[str, Any]]
    ) -> None:
        assert support_matrix.main(["--stage", "table"]) == 0
        assert capsys.readouterr().out.strip() == support_matrix.support_table(ledger)
        with pytest.raises(SystemExit):
            _parse(["--stage", "table", "--variant", "staggered"])
