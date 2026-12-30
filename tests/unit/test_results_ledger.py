# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""The run ledger, which is the paper's raw data and must not lose or invent.

Framework-free like the module it tests. The properties that matter: appends
never disturb earlier lines, unknown stays None rather than becoming a guess,
old entries remain readable after the schema grows, and corruption stops the
reader instead of silently shrinking the dataset.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import pytest

from mround.eval.results import (
    ENVIRONMENTS_DIR,
    MODEL_WEIGHTS_PATH,
    SCHEMA_VERSION,
    RunRecord,
    append_record,
    capture_environment,
    capture_packages,
    peak_resident_bytes,
    read_ledger,
    reference_size,
    write_environment_manifest,
)

# The ledger and its manifests are found from this file rather than from the
# working directory, which LEDGER_PATH and ENVIRONMENTS_DIR are relative to.
REPO_ROOT = Path(__file__).resolve().parents[2]


def minimal(kind: str = "rtn", notes: str = "") -> RunRecord:
    return RunRecord(
        kind=kind,
        model="test/model",
        scheme={"bits": 4, "group_size": 64, "symmetry": "sym"},
        notes=notes,
    )


class TestAppend:
    def test_round_trips(self, tmp_path: Path) -> None:
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(), ledger)
        (entry,) = read_ledger(ledger)
        assert entry["kind"] == "rtn"
        assert entry["scheme"]["bits"] == 4

    def test_appends_do_not_disturb_earlier_lines(self, tmp_path: Path) -> None:
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(notes="first"), ledger)
        before = ledger.read_text(encoding="utf-8")
        append_record(minimal(notes="second"), ledger)
        after = ledger.read_text(encoding="utf-8")
        # Append-only in the byte sense: history is a prefix of the new file.
        assert after.startswith(before)
        assert [e["notes"] for e in read_ledger(ledger)] == ["first", "second"]

    def test_the_timestamp_is_stamped_once(self, tmp_path: Path) -> None:
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(), ledger)
        stamped = read_ledger(ledger)[0]["recorded"]
        assert stamped  # filled in
        append_record(
            RunRecord(kind="rtn", model="m", scheme={}, recorded="2026-01-01T00:00:00"), ledger
        )
        # An explicit timestamp, as backfilled entries carry, is preserved.
        assert read_ledger(ledger)[1]["recorded"] == "2026-01-01T00:00:00"

    def test_unknown_fields_stay_none_not_guessed(self, tmp_path: Path) -> None:
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(), ledger)
        entry = read_ledger(ledger)[0]
        assert entry["perplexity"] is None
        assert entry["environment"] is None

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_a_number_that_is_not_finite_is_refused_before_the_ledger_opens(
        self, tmp_path: Path, value: float
    ) -> None:
        # Row 254 holds NaN, which strict JSON readers refuse and which a row
        # that is never edited would carry for good.
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(notes="first"), ledger)
        before = ledger.read_bytes()
        record = RunRecord(
            kind="parity-baseline",
            model="test/model",
            scheme={"bits": 4},
            perplexity={"original": 14.3, "baseline": value, "quantized": 15.0},
        )
        with pytest.raises(ValueError, match="not JSON compliant"):
            append_record(record, ledger)
        assert ledger.read_bytes() == before
        with pytest.raises(ValueError, match="not JSON compliant"):
            append_record(record, tmp_path / "new" / "ledger.jsonl")
        assert not (tmp_path / "new").exists()

    def test_the_project_ledger_holds_one_number_that_is_not_finite(self) -> None:
        # Row 254's baseline perplexity, retracted; every other row is strict JSON.
        lines = (REPO_ROOT / "benchmarks" / "ledger.jsonl").read_text(encoding="utf-8").splitlines()

        def refuse(constant: str) -> float:
            raise ValueError(constant)

        loose = []
        for number, line in enumerate(lines, start=1):
            try:
                json.loads(line, parse_constant=refuse)
            except ValueError:
                loose.append(number)
        assert loose == [254]


class TestRead:
    def test_a_missing_ledger_is_empty_not_an_error(self, tmp_path: Path) -> None:
        assert read_ledger(tmp_path / "absent.jsonl") == []

    def test_old_entries_missing_new_fields_still_read(self, tmp_path: Path) -> None:
        # The reader must tolerate history written before a field existed,
        # which is why it returns dictionaries rather than the dataclass.
        ledger = tmp_path / "ledger.jsonl"
        ledger.write_text('{"schema": 1, "kind": "rtn", "model": "m"}\n', encoding="utf-8")
        assert read_ledger(ledger)[0]["model"] == "m"

    def test_corruption_stops_the_reader_and_names_the_line(self, tmp_path: Path) -> None:
        # Silently skipping a bad line turns "every measurement" into "most
        # measurements" without anyone deciding it.
        ledger = tmp_path / "ledger.jsonl"
        ledger.write_text('{"kind": "rtn"}\nnot json\n', encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            read_ledger(ledger)


class TestEnvironment:
    def test_capture_works_without_mlx_and_never_invents(self) -> None:
        captured = capture_environment(packages=False)
        assert captured["python"]
        # In an environment without these packages the honest answer is None.
        for key in ("mlx", "mlx_lm", "torch"):
            assert key in captured

    def test_an_absent_package_is_none_not_a_guess(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The test above checks only that the keys exist, so a version
        # invented for an absent package would pass it.
        from importlib import metadata  # noqa: PLC0415

        def absent(name: str) -> str:
            raise metadata.PackageNotFoundError(name)

        monkeypatch.setattr(metadata, "version", absent)
        captured = capture_environment(packages=False)
        for key in ("mlx", "mlx_lm", "mround", "torch", "auto_round"):
            assert captured[key] is None, key

    def test_capture_is_json_serializable(self) -> None:
        json.dumps(capture_environment(packages=False))

    def test_capture_can_decline_to_touch_the_filesystem(self) -> None:
        # A caller that must not write gets an honest None rather than a hash
        # for a manifest that was never written.
        assert capture_environment(packages=False)["packages"] is None


class TestEnvironmentManifest:
    """The full inventory, hashed once and cited many times.

    The ledger records what a run measured; the manifest records what it
    measured *with*. Keeping the inventory out of the row and behind a hash is
    what lets several hundred package versions be recoverable without making
    every row unreadable, and what lets two runs prove they shared an
    environment rather than merely claiming it.
    """

    def test_both_channels_are_reported_even_when_one_is_empty(self) -> None:
        packages = capture_packages()
        # Empty rather than absent: a reader must be able to tell "no conda
        # here" from "nobody looked".
        assert isinstance(packages["pip"], dict)
        assert isinstance(packages["conda"], dict)
        assert packages["pip"], "the interpreter running this has packages"

    def test_names_and_versions_are_plain_strings(self) -> None:
        packages = capture_packages()
        for name, version in packages["pip"].items():
            assert isinstance(name, str)
            assert isinstance(version, str)

    def test_the_hash_is_content_addressed_and_stable(self, tmp_path: Path) -> None:
        packages = capture_packages()
        first = write_environment_manifest(packages, tmp_path)
        second = write_environment_manifest(packages, tmp_path)
        assert first == second
        assert len(list(tmp_path.glob("*.json"))) == 1
        assert (tmp_path / f"{first}.json").is_file()

    def test_a_changed_environment_is_a_new_manifest_not_an_edit(self, tmp_path: Path) -> None:
        # An environment that changed is a different environment. Overwriting
        # would silently rewrite the provenance of every run that cited the
        # old hash.
        before = capture_packages()
        after = {**before, "pip": {**before["pip"], "numpy": "0.0.0-not-real"}}
        first = write_environment_manifest(before, tmp_path)
        second = write_environment_manifest(after, tmp_path)
        assert first != second
        assert len(list(tmp_path.glob("*.json"))) == 2
        recovered = json.loads((tmp_path / f"{first}.json").read_text())
        assert recovered["pip"] == before["pip"], "the first manifest was rewritten"

    def test_the_manifest_carries_its_own_hash_and_a_timestamp(self, tmp_path: Path) -> None:
        digest = write_environment_manifest(capture_packages(), tmp_path)
        stored = json.loads((tmp_path / f"{digest}.json").read_text())
        assert stored["hash"] == digest
        assert stored["first_seen"].endswith("+00:00")


class TestSchemaTwo:
    def test_new_fields_default_to_unrecorded(self, tmp_path: Path) -> None:
        # A row written by a harness that observed neither block says so with
        # None rather than an empty mapping a reader could mistake for "nothing
        # to report".
        ledger = tmp_path / "ledger.jsonl"
        append_record(minimal(), ledger)
        (entry,) = read_ledger(ledger)
        assert entry["schema"] == SCHEMA_VERSION == 2
        assert entry["reference_environment"] is None
        assert entry["memory"] is None
        assert entry["tasks"] is None, "only a zeroshot row carries task results"

    def test_a_schema_one_row_reads_without_the_new_fields(self, tmp_path: Path) -> None:
        ledger = tmp_path / "ledger.jsonl"
        ledger.write_text(
            '{"schema": 1, "kind": "parity-reference", "model": "m", "source": "live"}\n',
            encoding="utf-8",
        )
        (entry,) = read_ledger(ledger)
        assert "reference_environment" not in entry, "the reader must not invent a field"

    def test_peak_resident_bytes_is_bytes_or_none(self) -> None:
        peak = peak_resident_bytes()
        if peak is None:
            pytest.skip("this platform does not expose the resident set")
        # A process running a test suite has resident memory in the megabytes.
        # On Linux ru_maxrss is in kilobytes and on macOS in bytes; a value
        # below a megabyte here would mean the unit was not normalized.
        assert peak >= 1 << 20


class TestProjectLedger:
    # The head to head rows written before schema 2, whose reference arm's
    # environment lived only in their notes. Each one has exactly one
    # provenance row restating it (rows 55 onward, appended 2026-09-23).
    SCHEMA_ONE_HEAD_TO_HEAD = frozenset({9, *range(29, 52), 54})

    @staticmethod
    def _entries() -> list[dict[str, Any]]:
        from mround.eval.results import LEDGER_PATH  # noqa: PLC0415

        entries = read_ledger(REPO_ROOT / LEDGER_PATH)
        if not entries:  # a copy of the tree without the data dir
            pytest.skip("project ledger not present here")
        return entries

    def test_the_committed_ledger_parses_and_carries_provenance(self) -> None:
        # The backfilled history is paper data; a malformed line or an entry
        # with no source would make a number uncitable.
        for entry in self._entries():
            assert entry["schema"] in (1, 2)
            assert entry["source"], "an entry with no source is uncitable"
            assert entry["kind"]
            assert entry["model"]

    # The accuracies the reference's authors publish for the unquantized
    # Qwen2.5-0.5B-Instruct in BF16 through `auto-round --eval`, as (the model
    # card of Intel/Qwen2.5-0.5B-Instruct-int4-inc at revision 5b69de7, that of
    # OPEA/Qwen2.5-0.5B-Instruct-int4-sym-inc at revision 7022cf9).
    PUBLISHED_ORIGINAL = (
        ("lambada_openai", (0.5015, 0.4968)),
        ("hellaswag", (0.4064, 0.4062)),
        ("winogrande", (0.5604, 0.5541)),
        ("piqa", (0.7035, 0.7051)),
        ("mmlu", (0.4587, 0.4582)),
        ("truthfulqa_mc1", (0.2693, 0.2693)),
        ("openbookqa", (0.2400, 0.2400)),
        ("boolq", (0.6798, 0.6783)),
        ("arc_easy", (0.6557, 0.6566)),
        ("arc_challenge", (0.3063, 0.3020)),
    )

    def test_the_evaluator_reproduces_the_published_accuracies_of_the_original(self) -> None:
        # Phase 0's exit criterion: the harness reproduces a published accuracy
        # of the unquantized model within normal run to run variance. Each task
        # both cards list lands within one standard error of each card's figure,
        # and row 239's original arm is the one every zero shot row of this
        # model repeats.
        entries = self._entries()
        original = entries[239 - 1]["tasks"]["original"]
        for task, figures in self.PUBLISHED_ORIGINAL:
            for figure in figures:
                assert abs(original[task]["acc"] - figure) <= original[task]["acc_stderr"], task

    def test_every_environment_a_row_cites_has_its_manifest(self) -> None:
        # A row names the packages it ran with by a manifest's hash, in its own
        # environment block and, for a head to head row, in its reference's.
        # The hash is provenance only while the manifest it names is committed
        # beside the ledger; 0.1.0a6 was published with rows 193 and 194 citing
        # one that its tree did not carry.
        entries = self._entries()
        missing = sorted(
            {
                (number, block["packages"])
                for number, row in enumerate(entries, start=1)
                for block in (row.get("environment"), row.get("reference_environment"))
                if isinstance(block, dict)
                and block.get("packages")
                and not (REPO_ROOT / ENVIRONMENTS_DIR / f"{block['packages']}.json").is_file()
            }
        )
        assert not missing, f"rows citing a manifest that is not committed: {missing[:10]}"

    def test_retractions_name_a_real_measurement_row_and_carry_none_themselves(self) -> None:
        # A retraction is the ledger's only way to say a row is void. It must
        # point at a row that exists and measured something, carry no
        # measurement of its own, and say why.
        entries = self._entries()
        for number, row in enumerate(entries, start=1):
            if row["kind"] != "retraction":
                continue
            target = int(row["source"].removeprefix("row "))
            assert 1 <= target < number, "a retraction names an earlier row"
            assert entries[target - 1]["kind"] not in ("provenance", "retraction")
            assert row["model"] == entries[target - 1]["model"]
            for field in ("perplexity", "cost", "evaluation", "calibration", "storage", "memory"):
                assert row[field] is None
            assert row["notes"].startswith(f"Retraction of row {target}.")

    def test_no_head_to_head_row_the_paper_cites_is_retracted(self) -> None:
        # The published results cite rows by number in two ranges: 1 to 79,
        # the provenance rows 55 to 79 among them, and 82 to 107, the zero
        # shot rows 97 to 104 among those. A retraction of any row in either
        # would have to reach RESULTS.md and the paper too. Row 80, retracted
        # by row 81, lies between them and must be cited by neither.
        entries = self._entries()
        retracted = {
            int(row["source"].removeprefix("row "))
            for row in entries
            if row["kind"] == "retraction"
        }
        cited = set(range(1, 80)) | set(range(82, 108))
        assert not (retracted & cited)

    def test_history_is_intact(self) -> None:
        # Provenance rows were appended, never inserted: the row numbers the
        # paper cites (`paper/figures.py` indexes by them) must still name the
        # measurements they named, and every schema 1 row is still schema 1.
        entries = self._entries()
        assert len(entries) >= 54
        for number, entry in enumerate(entries[:54], start=1):
            assert entry["schema"] == 1, f"row {number} was rewritten"
            assert entry["kind"] != "provenance"
        head_to_head = {
            number
            for number, entry in enumerate(entries[:54], start=1)
            if entry["kind"] == "parity-reference"
        }
        assert head_to_head == self.SCHEMA_ONE_HEAD_TO_HEAD

    def test_every_schema_one_head_to_head_row_has_one_provenance_row(self) -> None:
        entries = self._entries()
        provenance = [e for e in entries if e["kind"] == "provenance"]
        cited = [int(e["source"].removeprefix("row ")) for e in provenance]
        assert sorted(cited) == sorted(self.SCHEMA_ONE_HEAD_TO_HEAD), (
            "each schema 1 head to head row is restated exactly once"
        )
        for row in provenance:
            assert row["schema"] == 2
            for field in ("perplexity", "cost", "evaluation", "calibration", "storage", "memory"):
                assert row[field] is None, f"a provenance row carries no {field}"
            assert row["environment"] is None, "the machine that restated a fact is not part of it"
            block = row["reference_environment"]
            assert set(block) == {
                "packages",
                "auto_round",
                "torch",
                "python",
                "system",
                "machine",
                "processor",
                "host",
                "device",
            }
            assert block["device"] == "cpu", "every reference arm before 2026-09-23 ran on a CPU"
            assert block["auto_round"] in ("0.14.2", "0.15.0")
            assert row["notes"], "a provenance row says where each field came from"

    def test_provenance_rows_agree_with_the_rows_they_restate(self) -> None:
        # The restated block is only as good as its agreement with what the
        # original row already said in its cost field and its notes.
        entries = self._entries()
        for row in (e for e in entries if e["kind"] == "provenance"):
            original = entries[int(row["source"].removeprefix("row ")) - 1]
            block = row["reference_environment"]
            assert row["model"] == original["model"]
            assert row["scheme"] == original["scheme"]
            cost = original.get("cost") or {}
            if cost.get("reference_host"):
                assert block["host"] == cost["reference_host"]
            if block["packages"] is not None:
                # Row 44 is a correction line that repeats row 30's fields and
                # cites only its own Linux timing arm; the hash of the Mac
                # checkpoint it scored is in row 30's notes.
                cited = original["notes"] + (
                    entries[29]["notes"] if row["source"] == "row 44" else ""
                )
                assert block["packages"] in cited, (
                    "the environment hash must be the one the original row cited"
                )
                manifest = REPO_ROOT / ENVIRONMENTS_DIR / f"{block['packages']}.json"
                assert manifest.is_file(), "a cited manifest is committed beside the ledger"
                inventory = json.loads(manifest.read_text(encoding="utf-8"))
                assert inventory["pip"]["auto-round"] == block["auto_round"]
                assert inventory["pip"]["torch"] == block["torch"]
            if block["auto_round"] == "0.15.0":
                # The whole reason schema 2 exists: these rows read 0.14.2 in
                # their own environment block, which describes the scorer.
                assert original["environment"]["auto_round"] == "0.14.2"

    # Rows 55 to 129 in the order they were appended. The paper and RESULTS.md
    # cite most of them by number, so their kinds are history as much as the
    # head to head rows of SCHEMA_ONE_HEAD_TO_HEAD are.
    SCHEMA_TWO_KINDS = (
        ("provenance",) * 25  # rows 55 to 79
        + ("parity-reference", "retraction")  # rows 80 and 81
        + ("parity-reference",) * 15  # rows 82 to 96
        + ("zeroshot",) * 8  # rows 97 to 104
        + ("parity-reference",) * 6  # rows 105 to 110
        + ("zeroshot",) * 6  # rows 111 to 116
        + ("parity-reference",) * 4  # rows 117 to 120
        + ("parity-reference",)  # row 121
        + ("parity-reference",)  # row 122
        + ("parity-reference",)  # row 123
        + ("parity-reference",) * 3  # rows 124 to 126
        + ("parity-reference",) * 3  # rows 127 to 129
    )
    # ``parity-rtn`` from row 230 (MEMORY.md D-054): a run with no reference
    # arm set against round-to-nearest, which no head to head reader takes in;
    # ``parity-baseline`` (D-061), set against GPTQ or AWQ, which none takes in
    # either; ``support`` (D-074), one cell of A1's support matrix, which none
    # takes in either.
    KINDS = frozenset(
        {
            "rtn",
            "quantize",
            "generate",
            "parity-reference",
            "parity-rtn",
            "parity-baseline",
            "provenance",
            "retraction",
            "zeroshot",
            "support",
        }
    )

    def test_rows_55_to_129_are_schema_2_and_keep_their_kinds(self) -> None:
        entries = self._entries()
        assert len(entries) >= 129
        assert {entry["kind"] for entry in entries} <= self.KINDS, "a reader filters on kind"
        assert tuple(entry["kind"] for entry in entries[54:129]) == self.SCHEMA_TWO_KINDS
        for number, entry in enumerate(entries[54:], start=55):
            assert entry["schema"] >= 2, f"row {number} predates schema 2"
            if entry["kind"] == "parity-reference":
                # Written under schema 2, so the reference arm's environment
                # is the row's own block rather than a provenance row's.
                assert entry["reference_environment"], f"row {number}"

    # The two Qwen2.5-0.5B-Instruct tables again, with the reference's own
    # SignRound v2 tuning on, each row beside the default arm of the same
    # seed: the 2 bit table (rows 105 to 107) and the mixed 2.5 one (rows 108
    # to 110).
    OWN_TUNING_TABLES = (
        ((105, 88), (106, 33), (107, 89)),
        ((108, 43), (109, 45), (110, 46)),
    )
    OWN_TUNING_TWINS = tuple(pair for table in OWN_TUNING_TABLES for pair in table)
    # A row of those tables whose twin was written under schema 1, beside a
    # schema 2 row scored against the same MRound checkpoint: the Arc arms of
    # seed 43, at 2 bits and at mixed 2.5.
    SAME_MROUND_CHECKPOINT = ((106, 90), (109, 84))
    # Where a head to head row keeps what belongs to its reference arm, and
    # the three fields that belong to the row itself. Everything else a
    # default twin records, the row with the reference's own tuning repeats.
    REFERENCE_ARM = (
        "cost.reference_",
        "memory.reference_",
        "perplexity.reference",
        "reference_environment",
    )
    OF_THE_ROW = frozenset({"recorded", "notes", "schema"})

    @staticmethod
    def _shared_scheme(row: dict[str, Any]) -> dict[str, Any]:
        """A row's scheme without MRound's own allocation, which follows the seed."""
        return {key: value for key, value in row["scheme"].items() if key != "layers_by_width"}

    @classmethod
    def _leaves(cls, value: Any, prefix: str = "") -> dict[str, Any]:
        """A row as dotted paths to its values, so two rows compare field by field."""
        if not isinstance(value, dict):
            return {prefix[:-1]: value}
        leaves: dict[str, Any] = {}
        for key, inner in value.items():
            leaves.update(cls._leaves(inner, f"{prefix}{key}."))
        return leaves

    def test_a_row_names_the_reference_s_own_tuning_in_its_block_and_its_notes(self) -> None:
        # The reference keeps its SignRound v2 tuning behind enable_alg_ext,
        # and rows 105 to 110 are the first whose reference arm turned it on.
        # The block says so as the class the release resolved and the notes
        # say so in words; a row carrying one without the other would be read
        # as a default arm by whoever filtered on the other.
        entries = self._entries()
        flagged = []
        for number, row in enumerate(entries, start=1):
            if row["kind"] not in ("parity-reference", "zeroshot"):
                continue
            block = row.get("reference_environment") or {}
            # The class name is the reference's own, spelled here because the
            # harness that reads it back is not part of every tree this test
            # runs in; a release that renames the class changes this line too.
            in_block = block.get("algorithm") == "SignRoundV2Config"
            in_notes = "enable_alg_ext" in (row.get("notes") or "")
            assert in_block == in_notes, f"row {number}"
            if in_block:
                flagged.append(number)
        own_tuning = [number for number, _ in self.OWN_TUNING_TWINS]
        assert flagged[: len(own_tuning)] == own_tuning, "no earlier arm ran it"
        for number in own_tuning:
            block = entries[number - 1]["reference_environment"]
            # Under 0.15.0 that tuning runs its block forward uncompiled while
            # the default arms compiled it, so a time beside a twin's names it.
            assert block["auto_round"] == "0.15.0"
            assert block["block_forward_compile"] is False
            assert block["torch_compile"] is True

    def test_the_own_tuning_rows_differ_from_their_twins_in_the_reference_arm_alone(
        self,
    ) -> None:
        # Each was scored against the MRound checkpoint its default twin was
        # scored against, which is what lets the two be read side by side. So
        # whatever the twin records outside its reference arm, the row repeats
        # to the last digit: the model, seed, recipe, scheme, evaluation and
        # scoring machine, the original and MRound figures, MRound's size and
        # time, and in the mixed table the two allocations, MRound's and the
        # reference's, counted by width. What differs is the reference arm,
        # and in two things, both of which the documents name: its tuning, and
        # the system it was produced on, since the Linux machine changed
        # operating system release between the default arms and these with
        # one package environment. The host control below shows the second to
        # have moved neither checkpoint.
        entries = self._entries()
        assert len(entries) >= 110
        provenance = {
            int(row["source"].removeprefix("row ")): row["reference_environment"]
            for row in entries
            if row["kind"] == "provenance"
        }
        first_of_its_table = {
            number: entries[table[0][0] - 1]
            for table in self.OWN_TUNING_TABLES
            for number, _ in table
        }
        first_of_all = entries[self.OWN_TUNING_TWINS[0][0] - 1]
        for number, twin_number in self.OWN_TUNING_TWINS:
            row, twin = entries[number - 1], entries[twin_number - 1]
            ours = self._leaves(row)
            # Rows 33 and 43 recorded the token count asked for under tokens.
            # From row 45 on a head to head row records the count scored
            # there and the request beside it, whatever its schema.
            asked_only = "requested_tokens" not in twin["evaluation"]
            for key, value in self._leaves(twin).items():
                if key in self.OF_THE_ROW or key.startswith(self.REFERENCE_ARM):
                    continue
                mine = (
                    "evaluation.requested_tokens"
                    if key == "evaluation.tokens" and asked_only
                    else key
                )
                assert mine in ours, f"row {number} records no {mine}"
                assert ours[mine] == value, f"row {number} {mine}"
            # A schema 1 twin records less than its row does. What it cannot
            # vouch for is held to an earlier row of the six. The scheme is
            # held to the first row of its table, MRound's own allocation
            # apart, which follows the seed and which every mixed twin
            # records. The recipe, the evaluation and the setup of the
            # reference arm are held to the first row of all: one setup
            # produced the six arms and one evaluation scored them.
            first = first_of_its_table[number]
            assert self._shared_scheme(row) == self._shared_scheme(first), f"row {number} scheme"
            for field in ("tuning", "evaluation", "reference_environment"):
                assert row[field] == first_of_all[field], f"row {number} {field}"
            # The six MRound checkpoints were produced before a run recorded
            # its memory, so the two fields a schema 2 row keeps for MRound's
            # are null in every one of these rows.
            for key in ("mround_peak_bytes", "mround_rss_bytes"):
                assert row["memory"][key] is None, f"row {number} {key}"

            assert row["perplexity"]["reference"] != twin["perplexity"]["reference"]
            assert row.get("tasks") is None, "a head to head row carries no task results"
            # A schema 1 twin (rows 33, 43, 45 and 46) keeps its reference
            # arm's environment in the provenance row that restates it.
            block = row["reference_environment"]
            twin_block = twin.get("reference_environment") or provenance[twin_number]
            for key in ("packages", "auto_round", "torch", "python", "machine", "device"):
                assert block[key] == twin_block[key], f"row {number} reference {key}"
            # The precision and the compiler are in a twin's block from
            # 2026-09-24 on, so the provenance row of a schema 1 twin has
            # neither.
            for key in ("precision", "torch_compile"):
                if key in twin_block:
                    assert block[key] == twin_block[key], f"row {number} reference {key}"
            assert "algorithm" not in twin_block, "the twin ran the default tuning"
            # The two systems, as the documents name them. A row records its
            # reference arm's host twice, in its block and beside its cost.
            assert block["host"] == "Linux x86_64 Ubuntu 26.04.1 LTS", f"row {number}"
            assert block["system"] == "Linux 7.0.0-38-generic", f"row {number}"
            assert row["cost"]["reference_host"] == block["host"], f"row {number}"
            assert block["host"] in row["notes"], f"row {number}"
            assert "Ubuntu 24.04" in twin_block["host"], f"row {twin_number}"
            assert twin_block["system"] == "Linux 7.0.0-31-generic", f"row {twin_number}"
            assert twin["cost"]["reference_host"] == twin_block["host"], f"row {twin_number}"
        # A schema 1 twin has no field for MRound's memory or for whether its
        # recipe was per layer, and row 33 has none for MRound's scoring time
        # or for its time in detail. Rows 90 and 84, the Arc arms of seed 43,
        # were scored against the MRound checkpoints of rows 106 and 109 under
        # schema 2 and have every one of those fields, so the two rows are
        # held to them: the same figures, and null where the sibling is null.
        for number, sibling in self.SAME_MROUND_CHECKPOINT:
            ours, theirs = self._leaves(entries[number - 1]), self._leaves(entries[sibling - 1])
            assert ours["perplexity.quantized"] == theirs["perplexity.quantized"]
            for key, value in theirs.items():
                if key.startswith(("cost.mround_", "memory.mround_", "scheme.mround_")):
                    assert ours[key] == value, f"row {number} {key}"

    # The host control, 2026-10-09: seed 42's two 2 bit reference arms
    # produced again after the Linux machine had been reinstalled and its
    # environment rebuilt, one under each tuning, each beside the row whose arm
    # it repeats.
    HOST_CONTROLS = ((117, 88), (118, 105))
    # Where the arm was produced and what producing it cost: what a
    # reproduction on another system is allowed to change.
    OF_THE_SYSTEM = ("cost.reference_", "memory.reference_", "reference_environment")
    # What the reference was asked to do, and what it ran on.
    OF_THE_ARM = (
        "auto_round",
        "torch",
        "python",
        "machine",
        "device",
        "precision",
        "torch_compile",
    )

    def test_the_host_controls_repeat_their_rows_but_for_the_system(self) -> None:
        # Both checkpoints are the ones rows 88 and 105 scored, all
        # 357,826,560 weights (scripts/compare_checkpoints.py, MEMORY.md
        # 2026-10-09), so each control repeats its row field for field, its
        # perplexities to the last digit, the reference's included. Its
        # reference arm differs in the system it was produced on, in the
        # environment as rebuilt and in the time and memory that go with them,
        # and in nothing it was asked to do. The two controls share that
        # system, so they differ from each other in the tuning alone, which is
        # what lets the documents read rows 105 to 110 as differing from their
        # default twins in the switch alone.
        entries = self._entries()
        assert len(entries) >= 118
        for number, original_number in self.HOST_CONTROLS:
            row, original = entries[number - 1], entries[original_number - 1]
            assert row["kind"] == original["kind"] == "parity-reference", f"row {number}"
            ours = self._leaves(row)
            for key, value in self._leaves(original).items():
                if key in self.OF_THE_ROW or key.startswith(self.OF_THE_SYSTEM):
                    continue
                assert key in ours, f"row {number} records no {key}"
                assert ours[key] == value, f"row {number} {key}"
            block, before = row["reference_environment"], original["reference_environment"]
            for key in self.OF_THE_ARM:
                assert block[key] == before[key], f"row {number} reference {key}"
            # Row 88 predates the two fields and ran the default tuning, its
            # block forward compiled as every default arm's was.
            assert block["algorithm"] == before.get("algorithm", "SignRoundConfig")
            assert block["block_forward_compile"] == before.get("block_forward_compile", True)
            # The reinstalled system, and the rebuilt environment as the
            # reference's own process inventories it; the originals were
            # produced in the first build, seen the same way.
            assert block["host"] == "Linux x86_64 Ubuntu 26.04.1 LTS", f"row {number}"
            assert block["system"] == "Linux 7.0.0-38-generic", f"row {number}"
            assert row["cost"]["reference_host"] == block["host"], f"row {number}"
            assert block["packages"] == "91d06b756b312979", f"row {number}"
            assert before["packages"] == "813625b7640e0168", f"row {original_number}"
            assert "ar0.15.0-u2604" in row["notes"], f"row {number}"
        default, own_tuning = (
            entries[number - 1]["reference_environment"] for number, _ in self.HOST_CONTROLS
        )
        tuning = {"algorithm", "block_forward_compile"}
        assert default["algorithm"] != own_tuning["algorithm"]
        assert {key: value for key, value in default.items() if key not in tuning} == {
            key: value for key, value in own_tuning.items() if key not in tuning
        }

    # The current release, 2026-10-09: the two host control arms produced
    # again under auto-round 0.16.0 on the same machine and system, each beside
    # the 0.15.0 control whose arm it repeats.
    CURRENT_RELEASE = ((119, 117), (120, 118))

    def test_the_current_release_repeats_the_controls_but_for_the_release(self) -> None:
        # Both 0.16.0 checkpoints are the 0.15.0 ones, all 357,826,560
        # weights (scripts/compare_checkpoints.py, MEMORY.md 2026-10-10), so
        # each row repeats its control field for field, its perplexities to the
        # last digit, the reference's included. What differs is the release,
        # the environment that carries it and the time and memory of producing
        # the arm; the machine, the system and everything the reference was
        # asked to do are the control's.
        entries = self._entries()
        assert len(entries) >= 120
        for number, control_number in self.CURRENT_RELEASE:
            row, control = entries[number - 1], entries[control_number - 1]
            assert row["kind"] == control["kind"] == "parity-reference", f"row {number}"
            ours = self._leaves(row)
            for key, value in self._leaves(control).items():
                if key in self.OF_THE_ROW or key.startswith(self.OF_THE_SYSTEM):
                    continue
                assert key in ours, f"row {number} records no {key}"
                assert ours[key] == value, f"row {number} {key}"
            block, before = row["reference_environment"], control["reference_environment"]
            assert (block["auto_round"], before["auto_round"]) == ("0.16.0", "0.15.0")
            # The 0.16.0 environment as the reference's own process inventories
            # it, beside the rebuilt 0.15.0 one seen the same way.
            assert (block["packages"], before["packages"]) == (
                "ac1862f7cb75f30a",
                "91d06b756b312979",
            )
            assert set(block) == set(before), f"row {number}"
            for key in set(block) - {"auto_round", "packages"}:
                assert block[key] == before[key], f"row {number} reference {key}"
            assert row["cost"]["reference_host"] == block["host"], f"row {number}"
            assert "auto-round 0.16.0" in row["notes"], f"row {number}"
            assert "ar0.16.0" in row["notes"], f"row {number}"

    # The Arc control, 2026-10-15: row 91's reference arm, seed 44 at 2 bits
    # on the Linux machine's Arc graphics, produced again after the machine
    # was reinstalled, on Ubuntu 26.04's own GPU compute runtime and in the
    # XPU environment as rebuilt, and scored against row 91's MRound arm.
    ARC_CONTROL = (123, 91)

    def test_the_arc_control_repeats_row_91_but_for_the_system(self) -> None:
        # The checkpoint is row 91's, all 357,826,560 weights (log0161), so the
        # row repeats row 91 field for field, its perplexities to the last
        # digit, the reference's included, as the CPU controls of rows 117 and
        # 118 repeat theirs. Its reference arm differs in the system, the GPU
        # runtime that no field records and the environment as rebuilt, and in
        # the time that goes with them, and in nothing it was asked to do; the
        # device pool it reserved is row 91's to the byte. The rebuilt
        # environment is cited by the hash its own check wrote, the process
        # that ran the reference on this device not having imported setuptools.
        entries = self._entries()
        assert len(entries) >= 123
        number, original_number = self.ARC_CONTROL
        row, original = entries[number - 1], entries[original_number - 1]
        assert row["kind"] == original["kind"] == "parity-reference"
        ours = self._leaves(row)
        for key, value in self._leaves(original).items():
            if key in self.OF_THE_ROW or key.startswith(self.OF_THE_SYSTEM):
                continue
            assert key in ours, f"row {number} records no {key}"
            assert ours[key] == value, f"row {number} {key}"
        block, before = row["reference_environment"], original["reference_environment"]
        for key in self.OF_THE_ARM:
            assert block[key] == before[key], f"row {number} reference {key}"
        assert (block["device"], block["precision"], block["torch_compile"]) == (
            "xpu",
            "bfloat16 autocast",
            False,
        )
        # Row 91 predates the two fields; it ran the default tuning with the
        # compiler off, so its block forward was not compiled either.
        assert before.get("algorithm") is None
        assert (block["algorithm"], block["block_forward_compile"]) == ("SignRoundConfig", False)
        assert (block["host"], before["host"]) == (
            "Linux x86_64 Ubuntu 26.04.1 LTS",
            "Linux x86_64 Ubuntu 24.04.5 LTS",
        )
        assert (block["system"], before["system"]) == (
            "Linux 7.0.0-38-generic",
            "Linux 7.0.0-31-generic",
        )
        assert row["cost"]["reference_host"] == block["host"]
        assert (block["packages"], before["packages"]) == ("24635a7aabaa22ff", "5cf84f77cc0b531e")
        manifest = json.loads(
            (REPO_ROOT / ENVIRONMENTS_DIR / "24635a7aabaa22ff.json").read_text(encoding="utf-8")
        )
        assert manifest["hash"] == block["packages"]
        assert (manifest["pip"]["auto-round"], manifest["pip"]["torch"]) == (
            block["auto_round"],
            block["torch"],
        )
        assert "autocommand" not in manifest["pip"], "nothing setuptools vendors"
        assert row["memory"]["reference_peak_bytes"] == original["memory"]["reference_peak_bytes"]
        assert (row["cost"]["reference_seconds"], original["cost"]["reference_seconds"]) == (
            4_995.8,
            4_958.6,
        )
        assert row["notes"] == original["notes"].replace(
            "labelled ar0.15.0,", "labelled ar0.15.0-u2604,"
        ).replace("Ubuntu 24.04.5 LTS", "Ubuntu 26.04.1 LTS").replace(
            "5cf84f77cc0b531e", "24635a7aabaa22ff"
        )

    # Q1's table under the reference's default tuning, scored on 2026-10-16:
    # Qwen2.5-3B-Instruct at 2 bits on seeds 42 to 44, the reference on the
    # Arc graphics in the environment row 123 cites, MRound's three arms of
    # the tree labelled tree1012.
    THREE_B_DEFAULT = (124, 125, 126)
    # What the calibration seed decides: both arms' perplexities and what
    # producing each arm cost in time and resident memory.
    OF_THE_SEED = (
        "calibration.seed",
        "perplexity.quantized",
        "perplexity.reference",
        "cost.mround_seconds",
        "cost.reference_seconds",
        "memory.mround_rss_bytes",
        "memory.reference_rss_bytes",
    )

    def test_the_3b_table_is_one_configuration_on_three_seeds(self) -> None:
        # The three rows differ in what the seed decides and in nothing else:
        # one model, one recipe, one release on one device in one environment,
        # one MRound tree, the original's perplexity, every size, and both
        # peaks, MRound's allocator at 20,069,954,386 bytes and the reference's
        # device pool at 15,900,606,464, on every seed. MRound is ahead on
        # every seed, by 10.80 to 15.13 percent, and its worst seed beats the
        # reference's best (MEMORY.md, "Rows 124 to 126").
        entries = self._entries()
        assert len(entries) >= 126
        rows = [entries[number - 1] for number in self.THREE_B_DEFAULT]
        first = self._leaves(rows[0])
        for number, row in zip(self.THREE_B_DEFAULT[1:], rows[1:], strict=True):
            ours = self._leaves(row)
            assert set(ours) == set(first), f"row {number}"
            for key, value in first.items():
                if key in self.OF_THE_ROW or key.startswith(self.OF_THE_SEED):
                    continue
                assert ours[key] == value, f"row {number} {key}"
        assert [row["calibration"]["seed"] for row in rows] == [42, 43, 44]
        assert rows[0]["kind"] == "parity-reference"
        assert rows[0]["model"] == "Qwen/Qwen2.5-3B-Instruct"
        assert rows[0]["scheme"]["bits"] == 2
        block = rows[0]["reference_environment"]
        assert (block["device"], block["auto_round"], block["algorithm"], block["packages"]) == (
            "xpu",
            "0.15.0",
            "SignRoundConfig",
            "24635a7aabaa22ff",
        )
        assert all("labelled tree1012" in row["notes"] for row in rows)
        assert rows[0]["memory"]["mround_peak_bytes"] == 20_069_954_386
        assert rows[0]["memory"]["reference_peak_bytes"] == 15_900_606_464
        mround = [row["perplexity"]["quantized"] for row in rows]
        reference = [row["perplexity"]["reference"] for row in rows]
        assert all(ours < theirs for ours, theirs in zip(mround, reference, strict=True))
        assert max(mround) < min(reference)

    # Q1's table under the reference's own SignRound v2 tuning, scored on
    # 2026-10-17: the three arms of THREE_B_DEFAULT produced again with
    # enable_alg_ext on, on one system in one environment, each scored against
    # the MRound checkpoint its default twin was scored against.
    THREE_B_OWN_TUNING = ((127, 124), (128, 125), (129, 126))

    def test_the_3b_own_tuning_table_is_one_configuration_on_three_seeds(self) -> None:
        # As the default table: the three rows differ in what the seed decides
        # alone, MRound's allocator at 20,069,954,386 bytes and the
        # reference's device pool at 14,084,472,832 on every seed, a pool
        # smaller than the default arms' 15,900,606,464. The reading the
        # documents make is pinned too: MRound is ahead on seeds 43 and 44 and
        # behind on seed 42, 1.25 percent ahead on the mean, and the two ranges
        # overlap (MEMORY.md, "Rows 127 to 129").
        entries = self._entries()
        assert len(entries) >= 129
        numbers = [number for number, _ in self.THREE_B_OWN_TUNING]
        rows = [entries[number - 1] for number in numbers]
        first = self._leaves(rows[0])
        for number, row in zip(numbers[1:], rows[1:], strict=True):
            ours = self._leaves(row)
            assert set(ours) == set(first), f"row {number}"
            for key, value in first.items():
                if key in self.OF_THE_ROW or key.startswith(self.OF_THE_SEED):
                    continue
                assert ours[key] == value, f"row {number} {key}"
        assert [row["calibration"]["seed"] for row in rows] == [42, 43, 44]
        block = rows[0]["reference_environment"]
        assert (block["device"], block["auto_round"], block["algorithm"], block["packages"]) == (
            "xpu",
            "0.15.0",
            "SignRoundV2Config",
            "24635a7aabaa22ff",
        )
        assert all("labelled tree1012" in row["notes"] for row in rows)
        assert all("enable_alg_ext" in row["notes"] for row in rows)
        assert rows[0]["memory"]["mround_peak_bytes"] == 20_069_954_386
        assert rows[0]["memory"]["reference_peak_bytes"] == 14_084_472_832
        mround = [row["perplexity"]["quantized"] for row in rows]
        reference = [row["perplexity"]["reference"] for row in rows]
        behind = [ours > theirs for ours, theirs in zip(mround, reference, strict=True)]
        assert behind == [True, False, False]
        assert sum(mround) < sum(reference)
        assert max(mround) > min(reference), "the two ranges overlap"

    def test_the_3b_own_tuning_rows_differ_from_their_twins_in_the_switch_alone(self) -> None:
        # Unlike the Qwen2.5-0.5B tables, whose two tunings were produced
        # under two operating system releases, each pair here was produced on
        # one system in one environment, so the reference arms' blocks differ
        # in the algorithm the release resolved and in nothing else. Outside
        # the reference arm the row repeats its twin to the last digit, MRound's
        # perplexity, time and memory included, since both were scored against
        # one MRound checkpoint. The switch made the block loop 5 to 6 percent
        # longer, both arms uncompiled.
        entries = self._entries()
        assert len(entries) >= 129
        for number, twin_number in self.THREE_B_OWN_TUNING:
            row, twin = entries[number - 1], entries[twin_number - 1]
            ours, theirs = self._leaves(row), self._leaves(twin)
            assert set(ours) == set(theirs), f"row {number}"
            for key, value in theirs.items():
                if key in self.OF_THE_ROW or key.startswith(self.REFERENCE_ARM):
                    continue
                assert ours[key] == value, f"row {number} {key}"
            block, twin_block = row["reference_environment"], twin["reference_environment"]
            assert {key for key in block if block[key] != twin_block[key]} == {"algorithm"}
            assert (block["algorithm"], twin_block["algorithm"]) == (
                "SignRoundV2Config",
                "SignRoundConfig",
            )
            assert row["perplexity"]["reference"] < twin["perplexity"]["reference"]
            seconds = row["cost"]["reference_seconds_detail"]["quantize"]
            twin_seconds = twin["cost"]["reference_seconds_detail"]["quantize"]
            assert 1.05 < seconds / twin_seconds < 1.06, f"row {number}"

    # The reference as its documentation recommends it at 2 bits, its SignRound
    # v2 tuning at 1,000 steps over 512 samples, beside MRound at that recipe:
    # Qwen2.5-0.5B-Instruct at mixed 2.5 and at 2 bits on seeds 42 to 44
    # (MEMORY.md, "R5's strongest corner on three seeds"). With each table,
    # MRound's lead on the means, the reference's spread over the seeds and
    # MRound's, and MRound's worst seed against the reference's best, which is
    # below zero where the ranges stand apart.
    STRONGEST_CORNER = (
        ("mixed 2.5", (358, 360, 361), -0.07212916, (0.03677545, 0.03265636), -0.04279324),
        ("2 bits", (353, 362, 363), -0.03069283, (0.09406081, 0.10069079), 0.07773492),
    )
    # The two readings of the corner made twice: the row and the earlier one,
    # head to head and then on the task suite.
    CORNER_REPEATS = ((358, 352), (359, 48))
    CORNER_SUITES_REPEAT = ((366, 355), (367, 327))
    # The corner beside what each of the two settings does alone, all at seed
    # 42: the default recipe with the option off and on, then the stronger one.
    RECIPE_BY_OPTION = (
        ("mixed 2.5", ((216,), (215,), (48, 359), (352, 358))),
        ("2 bits", ((160,), (159,), (354,), (353,))),
    )

    def test_the_strongest_corner_is_one_configuration_on_three_seeds(self) -> None:
        # The rows of a table differ in what the seed decides and in nothing
        # else but the Mac's system, which was updated after row 353. Here the
        # seed also decides MRound's allocation at mixed 2.5, thirteen bytes of
        # its configuration file with it, and MRound's allocator peak.
        entries = self._entries()
        assert len(entries) >= 371
        of_the_seed = (
            *self.OF_THE_SEED,
            "cost.mround_scoring_seconds",
            "environment.system",
            "memory.mround_peak_bytes",
            "scheme.layers_by_width",
            "storage.disk_bytes",
        )
        for scheme, numbers, lead, spreads, gap in self.STRONGEST_CORNER:
            rows = [entries[number - 1] for number in numbers]
            first = self._leaves(rows[0])
            for number, row in zip(numbers[1:], rows[1:], strict=True):
                ours = self._leaves(row)
                assert set(ours) == set(first), f"row {number}"
                for key, value in first.items():
                    if key in self.OF_THE_ROW or key.startswith(of_the_seed):
                        continue
                    assert ours[key] == value, f"row {number} {key}"
            assert [row["calibration"]["seed"] for row in rows] == [42, 43, 44], scheme
            assert rows[0]["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
            assert (rows[0]["tuning"]["iters"], rows[0]["tuning"]["n_samples"]) == (1000, 512)
            block = rows[0]["reference_environment"]
            assert (block["auto_round"], block["algorithm"]) == ("0.15.0", "SignRoundV2Config")
            assert (block["device"], block["precision"]) == ("cpu", "float32")
            sizes = [row["storage"]["disk_bytes"] for row in rows]
            assert max(sizes) - min(sizes) <= 13, scheme
            mround = [row["perplexity"]["quantized"] for row in rows]
            reference = [row["perplexity"]["reference"] for row in rows]
            assert all(ours < theirs for ours, theirs in zip(mround, reference, strict=True))
            assert sum(mround) / sum(reference) - 1 == pytest.approx(lead, abs=5e-8)
            for values, spread in zip((reference, mround), spreads, strict=True):
                assert max(values) / min(values) - 1 == pytest.approx(spread, abs=5e-8)
            assert max(mround) / min(reference) - 1 == pytest.approx(gap, abs=5e-8)

    def test_the_strongest_corner_made_twice_repeats_every_figure(self) -> None:
        # MRound's mixed 2.5 checkpoint at the stronger recipe, of September
        # and of December, is one file, so the rows that score it again repeat
        # the three perplexities and every task figure to the last digit.
        entries = self._entries()
        assert len(entries) >= 371
        for number, earlier in self.CORNER_REPEATS:
            row, before = entries[number - 1], entries[earlier - 1]
            assert row["perplexity"] == before["perplexity"], f"row {number}"
            assert row["storage"] == before["storage"], f"row {number}"
            assert row["tuning"]["iters"] == before["tuning"]["iters"] == 1000
        for number, earlier in self.CORNER_SUITES_REPEAT:
            row, before = entries[number - 1], entries[earlier - 1]
            assert (
                row["evaluation"]["head_to_head_row"],
                before["evaluation"]["head_to_head_row"],
            ) in self.CORNER_REPEATS
            assert row["evaluation"]["suite"] == before["evaluation"]["suite"]
            assert row["tasks"] == before["tasks"], f"row {number}"

    # The release after the ones that write 0.15.0's checkpoints: the 2 bit
    # table's six reference arms and seed 42's mixed 2.5 one produced again
    # under auto-round 0.17.0, each beside the 0.15.0 row whose MRound checkpoint
    # it was scored against, with how far the release moved the reference
    # (MEMORY.md, "R11's two 2 bit arms", "R11's mixed arm" and "R11 on three
    # seeds").
    LATER_RELEASE = (
        (
            "2 bits",
            "default",
            ((364, 160, 0.31336389), (376, 162, 0.28590586), (377, 164, -0.14191042)),
        ),
        (
            "2 bits",
            "SignRound v2",
            ((365, 159, -0.10180720), (378, 161, 0.01054889), (379, 163, -0.05074250)),
        ),
        ("mixed 2.5", "default", ((372, 227, 0.09147277),)),
    )
    # What the mixed arm's plan moves with it, and what the older twins do not
    # record: rows 162 and 227 predate the reference arm's own block.
    OF_THE_PLAN = ("scheme.reference_layers_by_width", "storage.reference_packed_bytes")
    UNRECORDED = frozenset({"device", "precision", "torch_compile"})
    # The rows from 376 on count the reference's zero points in its size, and
    # test_the_reference_s_size_counts_its_zero_points_in_every_row recounts the
    # rows before them.
    OF_THE_COUNT = ("storage.reference_packed_bytes", "storage.reference_zero_point_bytes")

    def test_the_later_release_moves_the_reference_arm_alone(self) -> None:
        # Outside the reference arm the row repeats its twin, but for the Mac's
        # system, updated in between, and the count above. The reference was
        # asked for the same arm on the same machine; the release is what
        # differs, its environment with it and, under the SignRound v2 tuning,
        # a block forward it compiles where 0.15.0 ran it eagerly. The arms went
        # both ways under each tuning. At mixed 2.5 the release also plans the
        # widths anew, six layers more at 2 bits.
        entries = self._entries()
        assert len(entries) >= 379
        weights = self._weights()
        for scheme, _, pairs in self.LATER_RELEASE:
            for number, twin_number, moved in pairs:
                row, twin = entries[number - 1], entries[twin_number - 1]
                ours, theirs = self._leaves(row), self._leaves(twin)
                for key, value in theirs.items():
                    if key in self.OF_THE_ROW or key.startswith(self.REFERENCE_ARM):
                        continue
                    if key == "environment.system" or key in self.OF_THE_COUNT:
                        continue
                    if scheme == "mixed 2.5" and key.startswith(self.OF_THE_PLAN):
                        continue
                    assert ours[key] == value, f"row {number} {key}"
                if scheme == "mixed 2.5":
                    plans = [r["scheme"]["reference_layers_by_width"] for r in (row, twin)]
                    assert plans == [{"2": 64, "3": 104}, {"2": 58, "3": 110}]
                else:
                    assert reference_size(row, weights) == reference_size(twin, weights)
                block, before = row["reference_environment"], twin["reference_environment"]
                assert (block["auto_round"], before["auto_round"]) == ("0.17.0", "0.15.0")
                unrecorded = {key for key in self.OF_THE_ARM if before[key] is None}
                assert unrecorded <= self.UNRECORDED, f"row {twin_number}"
                for key in set(self.OF_THE_ARM) - {"auto_round"} - unrecorded:
                    assert block[key] == before[key], f"row {number} reference {key}"
                # The older rows predate the field and ran the default tuning.
                assert block["algorithm"] == (before["algorithm"] or "SignRoundConfig")
                assert block["block_forward_compile"] is True, f"row {number}"
                reference = row["perplexity"]["reference"] / twin["perplexity"]["reference"] - 1
                assert reference == pytest.approx(moved, abs=5e-8), f"row {number}"
                assert row["perplexity"]["quantized"] < row["perplexity"]["reference"]

    # The 2 bit table's six reference arms made again under auto-round 0.15.0 on
    # torch 2.16.0 in place of 2.13.0, each beside the row whose MRound checkpoint
    # it was scored against (Q-037).
    LATER_TORCH = (
        (
            "2 bits",
            "default",
            ((387, 160, -0.14808472), (393, 162, -0.01411208), (394, 164, -0.18506198)),
        ),
        (
            "2 bits",
            "SignRound v2",
            ((395, 159, -0.09424302), (396, 161, 0.20634327), (397, 163, 0.12117730)),
        ),
    )

    def test_the_later_torch_moves_the_reference_arm_alone(self) -> None:
        # The release of auto-round, the machine, the precision and the text stay,
        # and torch is what differs, its environment with it and the Mac's system,
        # updated in between. The block forward is compiled or not as 0.15.0 does
        # it under each tuning on either torch.
        entries = self._entries()
        assert len(entries) >= 397
        weights = self._weights()
        for _, tuning, pairs in self.LATER_TORCH:
            for number, twin_number, moved in pairs:
                row, twin = entries[number - 1], entries[twin_number - 1]
                ours, theirs = self._leaves(row), self._leaves(twin)
                for key, value in theirs.items():
                    if key in self.OF_THE_ROW or key.startswith(self.REFERENCE_ARM):
                        continue
                    if key == "environment.system" or key in self.OF_THE_COUNT:
                        continue
                    assert ours[key] == value, f"row {number} {key}"
                assert reference_size(row, weights) == reference_size(twin, weights)
                block, before = row["reference_environment"], twin["reference_environment"]
                assert (block["torch"], before["torch"]) == ("2.16.0+cpu", "2.13.0+cpu")
                unrecorded = {key for key in self.OF_THE_ARM if before[key] is None}
                assert unrecorded <= self.UNRECORDED, f"row {twin_number}"
                for key in set(self.OF_THE_ARM) - {"torch"} - unrecorded:
                    assert block[key] == before[key], f"row {number} reference {key}"
                own = tuning == "SignRound v2"
                assert block["algorithm"] == ("SignRoundV2Config" if own else "SignRoundConfig")
                assert block["block_forward_compile"] is not own, f"row {number}"
                reference = row["perplexity"]["reference"] / twin["perplexity"]["reference"] - 1
                assert reference == pytest.approx(moved, abs=5e-8), f"row {number}"

    def test_results_md_reads_the_2_bit_lead_in_every_environment(self) -> None:
        # Three seeds in each of three environments of the reference under each
        # of its tunings, against MRound's three checkpoints.
        entries = self._entries()
        assert len(entries) >= 397

        def arms(which: Any, tuning: str, at: int) -> list[float]:
            """The reference's three perplexities, at 0 the later arms, at 1 their twins."""
            (pairs,) = [p for scheme, name, p in which if (scheme, name) == ("2 bits", tuning)]
            return [entries[pair[at] - 1]["perplexity"]["reference"] for pair in pairs]

        ours = [entries[number - 1]["perplexity"]["quantized"] for number in (160, 162, 164)]
        found = {
            tuning: [
                arms(self.LATER_TORCH, tuning, 1),
                arms(self.LATER_TORCH, tuning, 0),
                arms(self.LATER_RELEASE, tuning, 0),
            ]
            for tuning in ("default", "SignRound v2")
        }
        ahead = [
            mine < theirs
            for environments in found.values()
            for seeds in environments
            for mine, theirs in zip(ours, seeds, strict=True)
        ]
        assert ahead == [True] * 18
        mround = statistics.fmean(ours)
        means = {t: [statistics.fmean(seeds) for seeds in e] for t, e in found.items()}
        lead = {t: [100 * (1 - mround / mean) for mean in m] for t, m in means.items()}
        flat = self._flat(self._results_md())
        default, own = means["default"], means["SignRound v2"]
        assert (
            f"run from {min(default):.2f} to {max(default):.2f} under the default tuning and from"
            f" {min(own):.2f} to {max(own):.2f} under the SignRound v2 one, so MRound's lead runs"
            f" from {min(lead['default']):.2f} to {max(lead['default']):.2f} percent and from"
            f" {min(lead['SignRound v2']):.2f} to {max(lead['SignRound v2']):.2f},"
        ) in flat
        older, newer = (1 - own[at] / default[at] for at in (0, 1))
        assert (
            f"the option takes {100 * newer:.2f} percent off its mean perplexity on 2.16.0 and"
            f" {100 * older:.2f} on 2.13.0"
        ) in flat
        closed = [(default[at] - own[at]) / (default[at] - mround) for at in (1, 0)]
        assert (
            f"so it closes {100 * closed[0]:.0f} percent of the gap to MRound on the one and"
            f" {100 * closed[1]:.0f} on the other"
        ) in flat
        best = [min(found[tuning][1]) for tuning in ("default", "SignRound v2")]
        assert (
            f"its worst seed {100 * (1 - max(ours) / best[0]):.2f} percent below the best of the"
            f" default tuning's and {100 * (1 - max(ours) / best[1]):.2f} below the best of the"
            " SignRound v2 one's"
        ) in flat

    @staticmethod
    def _percent(ours: float, theirs: float) -> str:
        return f"{100 * (ours / theirs - 1):+.2f} percent"

    def test_results_md_prints_the_strongest_corner_and_the_later_release(self) -> None:
        # The perplexity tables of the two sections above, printed from the
        # rows they cite and looked for in the document.
        entries = self._entries()
        assert len(entries) >= 371
        results = self._results_md()

        def figures(number: int) -> tuple[float, float]:
            perplexity = entries[number - 1]["perplexity"]
            return perplexity["reference"], perplexity["quantized"]

        lines = ["| scheme | seed | reference | MRound | MRound against it | ledger |"]
        lines.append("|" + "---|" * 6)
        for scheme, numbers, *_ in self.STRONGEST_CORNER:
            pairs = [figures(number) for number in numbers]
            for at, (number, (theirs, ours)) in enumerate(zip(numbers, pairs, strict=True)):
                seed = entries[number - 1]["calibration"]["seed"]
                cells = [scheme if at == 0 else "", str(seed), f"{theirs:.4f}", f"{ours:.4f}"]
                lines.append(self._row([*cells, self._percent(ours, theirs), f"row {number}"]))
            theirs, ours = (statistics.fmean(side) for side in zip(*pairs, strict=True))
            lines.append(
                self._row(
                    [
                        "",
                        "**mean**",
                        f"{theirs:.4f}",
                        f"**{ours:.4f}**",
                        f"**{self._percent(ours, theirs)}**",
                        "",
                    ]
                )
            )
        assert "\n".join(lines) in results

        head = "| scheme | recipe | the option | reference | MRound | MRound against it | ledger |"
        lines = [head, "|" + "---|" * 7]
        settings = [(steps, option) for steps in ("200", "1,000") for option in ("off", "on")]
        for scheme, cited in self.RECIPE_BY_OPTION:
            for at, (of_one_arm, (steps, option)) in enumerate(zip(cited, settings, strict=True)):
                assert len({figures(number) for number in of_one_arm}) == 1, of_one_arm
                theirs, ours = figures(of_one_arm[0])
                assert entries[of_one_arm[0] - 1]["calibration"]["seed"] == 42
                ledger = "rows " if len(of_one_arm) > 1 else "row "
                ledger += ", ".join(str(number) for number in of_one_arm)
                cells = [scheme if at == 0 else "", f"{steps} steps", option]
                cells += [f"{theirs:.4f}", f"{ours:.4f}", self._percent(ours, theirs), ledger]
                lines.append(self._row(cells))
        assert "\n".join(lines) in results

        assert self._moved_table(self.LATER_RELEASE, "under 0.15.0", "under 0.17.0") in results
        assert self._moved_table(self.LATER_TORCH, "on 2.13.0", "on 2.16.0") in results

    HEAD_TO_HEAD = ("reference", "MRound", "MRound against it")

    @classmethod
    def _tables(cls, text: str) -> list[list[dict[str, str]]]:
        """Every table of a document as its lines, each a cell by its column's name."""
        tables: list[list[dict[str, str]]] = []
        head: list[str] | None = None
        for line in text.splitlines():
            if not line.startswith("|"):
                head = None
                continue
            cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")]
            if head is None:
                head = cells
                tables.append([])
            elif not set(line) <= set("|-"):
                tables[-1].append(dict(zip(head, cells, strict=True)))
        return tables

    def test_results_md_prints_every_head_to_head_from_the_rows_it_cites(self) -> None:
        # Each line of a table that sets a reference beside MRound cites its
        # rows and prints their figures, the means where it cites several, and
        # a mean line prints the means of the lines above it.
        entries = self._entries()
        assert len(entries) >= 380
        tables = [
            table
            for table in self._tables(self._results_md())
            if {*self.HEAD_TO_HEAD, "ledger"} <= set(table[0])
        ]
        assert len(tables) >= 16
        lines = means = 0
        columns = []
        for table in tables:
            above: list[tuple[float, ...]] = []
            columns.append([line["reference"] for line in table])
            for line in table:
                cited = [int(number) for number in re.findall(r"\d+", line["ledger"])]
                if cited:
                    found = [entries[number - 1]["perplexity"] for number in cited]
                    if "original" in line:
                        assert {f"{p['original']:.4f}" for p in found} == {line["original"]}, cited
                    sides = [(p["reference"], p["quantized"]) for p in found]
                    above.append(tuple(statistics.fmean(side) for side in zip(*sides, strict=True)))
                    theirs, ours = above[-1]
                    lines += 1
                else:
                    assert line.get("seed") == "mean", line
                    theirs, ours = (statistics.fmean(side) for side in zip(*above, strict=True))
                    above = []
                    means += 1
                printed = [line[column] for column in self.HEAD_TO_HEAD]
                assert printed == [f"{theirs:.4f}", f"{ours:.4f}", self._percent(ours, theirs)], (
                    line
                )
        assert lines >= 54
        assert means >= 12
        # A table of the SignRound v2 arms repeats the default ones beside them.
        beside = "the reference's default arm"
        repeated = [[line[beside] for line in table] for table in tables if beside in table[0]]
        assert len(repeated) == 3
        for column in repeated:
            assert column in columns

    def test_the_readme_s_table_is_results_md_s(self) -> None:
        # The README sums the head to head tables up in one, whose every line is
        # printed in RESULTS.md, so a table that moves there moves here as well.
        (table,) = [
            table
            for table in self._tables(self._public("README.md"))
            if {"scheme", "model", "reference", "MRound"} <= set(table[0])
        ]
        assert len(table) >= 22
        printed = [
            [cell.strip().strip("*") for cell in line.strip("|").split("|")]
            for line in self._results_md().splitlines()
            if line.startswith("|")
        ]
        for line in table:
            figures = {line["reference"], line["MRound"], line[""]}
            assert any(figures <= set(cells) for cells in printed), line
        # And its small one, the 2 bit lead in each environment of the reference.
        (small,) = [
            table
            for table in self._tables(self._public("README.md"))
            if "the reference's tuning at 2 bits" in table[0]
        ]
        cells = [cell for line in small for cell in list(line.values())[1:]]
        assert len(cells) == 6
        for cell in cells:
            theirs, lead = cell.removesuffix(" percent ahead").split(", MRound ")
            assert any({theirs, f"-{lead} percent"} <= set(line) for line in printed), cell

    @classmethod
    def _moved_table(cls, arms: Any, before: str, now: str) -> str:
        """Reference arms made twice, the earlier and the later beside MRound."""
        entries = cls._entries()
        later = now.removeprefix("under ").removeprefix("on ")
        lines = [
            f"| scheme | the reference's tuning | seed | {before} | {now} | moved by | MRound"
            f" | MRound against {later} | ledger |",
            "|" + "---|" * 9,
        ]
        above = None
        for scheme, tuning, pairs in arms:
            figures = []
            for number, twin, *_ in pairs:
                row = entries[number - 1]
                perplexity = row["perplexity"]
                theirs = entries[twin - 1]["perplexity"]["reference"]
                figures.append((theirs, perplexity["reference"], perplexity["quantized"]))
                first = len(figures) == 1
                cells = [scheme if first and scheme != above else "", tuning if first else ""]
                cells += [str(row["calibration"]["seed"]), *cls._moved(*figures[-1])]
                lines.append(cls._row([*cells, f"rows {twin}, {number}"]))
            above = scheme
            if len(figures) > 1:
                old, new, by, ours, lead = cls._moved(
                    *(statistics.fmean(side) for side in zip(*figures, strict=True))
                )
                cells = ["", "", "**mean**", old, new, by, f"**{ours}**", f"**{lead}**", ""]
                lines.append(cls._row(cells))
        return "\n".join(lines)

    @classmethod
    def _moved(cls, old: float, new: float, ours: float) -> list[str]:
        moved, lead = cls._percent(new, old), cls._percent(ours, new)
        return [f"{old:.4f}", f"{new:.4f}", moved, f"{ours:.4f}", lead]

    # The rows behind each sentence of RESULTS.md that opens "Size is", in the
    # document's order. Its tables with a size column name theirs beside it.
    SIZES_IN_PROSE = (
        (88,),  # Qwen2.5-0.5B-Instruct, 2 bits
        (105,),
        (92,),  # Qwen2.5-1.5B-Instruct, 2 bits
        (124,),  # Qwen2.5-3B-Instruct, 2 bits
        (127,),
        (43, 49),  # mixed 2.5 on Qwen2.5-0.5B-Instruct and SmolLM2-135M-Instruct
        (108,),
        (181,),  # Qwen2.5-3B-Instruct, mixed 2.5
        (201,),
        (358, 353),  # the strongest corner, mixed 2.5 and 2 bits
    )

    @staticmethod
    def _weights() -> dict[str, dict[str, int]]:
        path = REPO_ROOT / MODEL_WEIGHTS_PATH
        models: dict[str, dict[str, int]] = json.loads(path.read_text(encoding="utf-8"))["models"]
        return models

    @staticmethod
    def _flat(text: str) -> str:
        return " ".join(text.split())

    @classmethod
    def _sizes_in_tables(cls, text: str) -> list[tuple[str, list[int]]]:
        """Each size cell of the document's tables with the rows cited beside it."""
        found: list[tuple[str, list[int]]] = []
        column: int | None = None
        for line in text.splitlines():
            if not line.startswith("|"):
                column = None
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if column is None:
                column = cells.index("size") if "size" in cells else -1
            elif column >= 0 and cells[column].endswith(" percent"):
                numbers = [int(number) for number in re.findall(r"\d+", cells[-1])]
                found.append((cells[column].removesuffix(" percent"), numbers))
        return found

    def _larger(self) -> dict[int, float]:
        """By row, how much larger MRound's checkpoint is than the reference's, in percent."""
        weights = self._weights()
        return {
            number: 100 * (row["storage"]["disk_bytes"] / reference_size(row, weights) - 1)
            for number, row in enumerate(self._entries(), start=1)
            if number != 130 and (row["storage"] or {}).get("reference_packed_bytes") is not None
        }

    def test_the_reference_s_size_counts_its_zero_points_in_every_row(self) -> None:
        # The rows before the field hold the count without them (MEMORY.md
        # D-091). Recounted from the model's own weights each gives its
        # scheme's bytes, but for row 130, retracted because it packed the
        # dense head of the reference at 2 bits.
        weights = self._weights()
        refused, recounted = [], 0
        for number, row in enumerate(self._entries(), start=1):
            storage = row["storage"] or {}
            if storage.get("reference_packed_bytes") is None:
                continue
            try:
                size = reference_size(row, weights)
            except ValueError:
                refused.append(number)
                continue
            counted = storage.get("reference_zero_point_bytes") is not None
            assert counted == (number > 375), f"row {number}"
            model, bits = weights[row["model"]], row["scheme"]["bits"]
            groups = model["block_weights"] // row["scheme"]["group_size"]
            if bits is None:
                # Every layer sits between the narrowest and the widest width.
                widths = row["scheme"]["reference_layers_by_width"] or {"2": 1, "4": 1}
                low, high = min(map(int, widths)), max(map(int, widths))
            else:
                low = high = bits
            least, most = (
                (model["block_weights"] + groups) * width // 8
                + 2 * (groups + model["other_weights"])
                for width in (low, high)
            )
            assert least <= size <= most, f"row {number}"
            recounted += 1
        assert refused == [130]
        assert recounted >= 172
        # What auto-round 0.15.0 itself wrote when it packed this model.
        rows = self._entries()
        assert reference_size(rows[159], weights) == 374_448_896
        assert reference_size(rows[94], weights) == 465_303_296

    def test_a_row_that_counts_the_zero_points_is_answered_as_it_stands(self) -> None:
        row = {"model": "m", "scheme": {"bits": 4, "group_size": 64}}
        weights = {"m": {"block_weights": 6400, "other_weights": 100}}
        # 3,200 bytes of codes, 100 scales and 100 dense weights at 16 bits.
        old = row | {"storage": {"reference_packed_bytes": 3600}}
        assert reference_size(old, weights) == 3650
        new = {"reference_packed_bytes": 3650, "reference_zero_point_bytes": 50}
        assert reference_size(row | {"storage": new}, weights) == 3650
        with pytest.raises(ValueError, match="m at group size 64: 3,601 bytes"):
            reference_size(row | {"storage": {"reference_packed_bytes": 3601}}, weights)

    def test_results_md_prints_every_size_from_the_ledger(self) -> None:
        results, larger = self._results_md(), self._larger()
        tables = self._sizes_in_tables(results)
        assert len(tables) >= 10
        for printed, numbers in tables:
            for number in numbers:
                assert printed == f"{larger[number]:+.2f}", f"row {number}"
        said = re.findall(r"Size is (?:the same )?([-+\d., and]+?) percent", self._flat(results))
        expected = [
            " and ".join(f"{larger[number]:+.2f}" for number in numbers)
            for numbers in self.SIZES_IN_PROSE
        ]
        assert said == expected
        assert results.count("Size is") - results.count("**Size is reported") == len(said)

    def test_the_documents_give_the_range_of_sizes_the_rows_give(self) -> None:
        results, larger = self._results_md(), self._larger()
        numbers = {
            *(n for _, cited in self._sizes_in_tables(results) for n in cited),
            *(n for cited in self.SIZES_IN_PROSE for n in cited),
        }
        entries, weights = self._entries(), self._weights()
        by_group: dict[int, list[float]] = {}
        before: list[float] = []
        zero_points: list[float] = []
        for number in numbers:
            row = entries[number - 1]
            group_size = row["scheme"]["group_size"]
            by_group.setdefault(group_size, []).append(larger[number])
            packed, size = row["storage"]["reference_packed_bytes"], reference_size(row, weights)
            if packed != size:
                zero_points.append(100 * (1 - packed / size))
                if group_size == 64:
                    before.append(100 * (row["storage"]["disk_bytes"] / packed - 1))
        assert set(by_group) == {64, 128}
        low, high = min(by_group[64]), max(by_group[64])
        coarse = by_group[128][0]
        flat = self._flat(results)
        assert (
            f"MRound's checkpoints run {low:.1f} to {high:.1f} percent larger than the"
            f" reference's at the same nominal width and group size 64, and {coarse:.1f} percent"
            " larger at group size 128"
        ) in flat
        assert (
            f"({larger[159]:.2f} percent at 2 bits on Qwen2.5-0.5B-Instruct and"
            f" {larger[243]:.2f} at 8) and grows with the share of the model its block"
            f" stack holds ({larger[151]:.2f} at 2 bits on Qwen2.5-3B-Instruct)"
        ) in flat
        assert (
            f"which took {min(zero_points):.2f} to {max(zero_points):.2f} percent off the"
            f" reference's size and put MRound's excess at {min(before):.1f} to"
            f" {max(before):.1f} percent at group size 64;"
        ) in flat
        # At 4 bits MRound's coarser grouping against the reference's finer one: the
        # codes, 32 bits a group of 128 and the dense tensors, as MLX stores them.
        model = weights["Qwen/Qwen2.5-0.5B-Instruct"]
        coarser = model["block_weights"] // 2 + model["block_weights"] // 128 * 4
        coarser += 2 * model["other_weights"]
        finer = reference_size(entries[94], weights)
        assert (
            f"MRound's checkpoint at group size 128 holds {coarser:,} bytes of tensors,"
            f" {100 * (1 - coarser / finer):.2f} percent fewer than the reference's {finer:,} at 64"
        ) in flat
        three = ", ".join(f"{larger[number]:.2f}" for number in (159, 165, 151))
        assert (
            f"MRound's checkpoints are {three} and {larger[153]:.2f} percent larger than the"
            " reference's packed at the same width"
        ) in flat
        assert (
            f"MRound's checkpoints run {low:.1f} to {high:.1f} percent larger at the same nominal"
            " width and group size 64, the larger figures at the narrower widths and on the larger"
            f" models ({coarse:.1f} percent at 128)"
        ) in self._flat(self._public("README.md"))

    @staticmethod
    def _row(cells: list[str]) -> str:
        """A table's line, an empty cell printed as one space."""
        return "|" + "|".join(f" {cell} " if cell else " " for cell in cells) + "|"

    # The memory work, 2026-10-11: row 92's MRound arm produced again by the
    # tree that loads lazily, releases each finished block, keeps two streams
    # and holds the codes one byte each, and scored against row 92's
    # reference arm.
    MEMORY_REPEAT = (121, 92)

    def test_the_memory_work_writes_row_92_again_in_less_memory(self) -> None:
        # MRound's checkpoint is row 92's to the byte (both model.safetensors
        # files share one sha256, MEMORY.md 2026-10-11), so the row repeats
        # row 92 field for field, both perplexities to the last digit, in the
        # same environment and against the same reference arm. What may differ
        # is what producing MRound's arm cost: its peak, which is the point,
        # its resident set and its time. The label is the run's own.
        entries = self._entries()
        assert len(entries) >= 121
        number, original_number = self.MEMORY_REPEAT
        row, original = entries[number - 1], entries[original_number - 1]
        assert row["kind"] == original["kind"] == "parity-reference"
        ours, theirs = self._leaves(row), self._leaves(original)
        # Three fields the harness has written since row 92 was, empty here
        # because the reference arm's sidecar predates what fills them.
        later = {
            "tasks",
            "reference_environment.algorithm",
            "reference_environment.block_forward_compile",
        }
        assert set(ours) == set(theirs) | later
        assert all(ours[key] is None for key in later)
        for key, value in theirs.items():
            if key in self.OF_THE_ROW or key.startswith(("cost.mround_", "memory.mround_")):
                continue
            assert ours[key] == value, f"row {number} {key}"
        assert row["notes"] == original["notes"].replace("labelled tree0926", "labelled m1")
        assert (row["memory"]["mround_peak_bytes"], original["memory"]["mround_peak_bytes"]) == (
            19_338_070_546,
            27_265_701_016,
        )

    # M1b's A/B, 2026-10-12: row 121's configuration with every tuning step
    # run in eight pieces, scored against the same reference arm.
    MICRO_BATCH_AB = (122, 121)

    def test_the_step_in_pieces_is_row_121_but_for_the_arm_it_tuned(self) -> None:
        # The pieces change the order of the step's additions, and on Metal
        # at 2 bits that moved the checkpoint as far as a change of seed does
        # (log0153: 0.3302 from row 121's, against the reference's 0.30 to
        # 0.34 between seeds), so MRound's perplexity is the one figure of
        # substance allowed to move, with what producing its arm cost and the
        # field that says how. The reference arm, its scores and every
        # setting are row 121's.
        entries = self._entries()
        assert len(entries) >= 122
        number, original_number = self.MICRO_BATCH_AB
        row, original = entries[number - 1], entries[original_number - 1]
        assert row["kind"] == original["kind"] == "parity-reference"
        ours, theirs = self._leaves(row), self._leaves(original)
        assert set(ours) == set(theirs) | {"tuning.mround_micro_batches"}
        assert row["tuning"]["mround_micro_batches"] == 8
        moved = {"perplexity.quantized"}
        for key, value in theirs.items():
            if key in self.OF_THE_ROW | moved or key.startswith(("cost.mround_", "memory.mround_")):
                continue
            assert ours[key] == value, f"row {number} {key}"
        assert row["perplexity"]["quantized"] == 21.186325713912435
        assert row["notes"] == original["notes"].replace(
            "remainder dense, labelled m1",
            "remainder dense, mround runs each tuning step in 8 pieces, labelled m1",
        ).replace("-13.56% on perplexity", "-12.35% on perplexity")
        assert (row["memory"]["mround_peak_bytes"], original["memory"]["mround_peak_bytes"]) == (
            8_263_006_710,
            19_338_070_546,
        )
        assert (row["cost"]["mround_seconds"], original["cost"]["mround_seconds"]) == (
            16_159.0,
            11_004.8,
        )

    # Zero shot rows of the six pairs with the reference's own tuning, each
    # beside the zero shot row of its default twin. The two head to head rows
    # of a pair were scored against one MRound checkpoint, so the suite scored
    # that checkpoint twice, eight days apart.
    SUITE_SCORED_TWICE = ((111, 98), (112, 99), (113, 100), (114, 101), (115, 102), (116, 103))

    def test_a_checkpoint_scored_twice_on_the_suite_repeats_its_figures(self) -> None:
        # The documents read the task suite as deterministic on Metal: the
        # original scored identically beside every comparison, and MRound's
        # six checkpoints, scored again for rows 111 to 116, repeated rows 98
        # to 103 to the last digit, so the new rows' only new figures are the
        # reference's. That holds while these pairs agree field for field.
        entries = self._entries()
        assert len(entries) >= 116
        for number, earlier in self.SUITE_SCORED_TWICE:
            row, before = entries[number - 1], entries[earlier - 1]
            assert row["kind"] == before["kind"] == "zeroshot", f"row {number}"
            cited = row["evaluation"]["head_to_head_row"]
            twin = before["evaluation"]["head_to_head_row"]
            assert (cited, twin) in self.OWN_TUNING_TWINS, f"row {number} cites row {cited}"
            mround = entries[cited - 1]["perplexity"]["quantized"]
            assert mround == entries[twin - 1]["perplexity"]["quantized"], f"row {number}"
            assert row["evaluation"]["suite"] == before["evaluation"]["suite"]
            for arm in ("original", "quantized"):
                assert row["tasks"][arm] == before["tasks"][arm], f"row {number} {arm}"
            assert row["tasks"]["reference"] != before["tasks"]["reference"], f"row {number}"

    # Q-020's table, scored on 2026-11-18: Qwen2.5-1.5B-Instruct at 4 bits on
    # seeds 42 to 44, the reference's default tuning on the Arc graphics, and
    # MRound's seed 42 arm of tree1112 beside its seeds 43 and 44 of tree1117,
    # trees whose run path differs only in what the rule for time predicts,
    # prints and records (MEMORY.md D-055, "Rows 250 and 251").
    Q020_SEEDS = (245, 250, 251)

    def test_q020_is_one_configuration_on_three_seeds_and_reads_as_a_draw(self) -> None:
        # The rows differ in what the seed decides and in nothing else, the
        # reference's device pool among it: its peak moved by 8 MiB on seed 43,
        # where MRound's allocator peaked at the same byte on all three.
        entries = self._entries()
        assert len(entries) >= 251
        rows = [entries[number - 1] for number in self.Q020_SEEDS]
        of_the_seed = (*self.OF_THE_SEED, "memory.reference_peak_bytes")
        first = self._leaves(rows[0])
        for number, row in zip(self.Q020_SEEDS[1:], rows[1:], strict=True):
            ours = self._leaves(row)
            assert set(ours) == set(first), f"row {number}"
            for key, value in first.items():
                if key in self.OF_THE_ROW or key.startswith(of_the_seed):
                    continue
                assert ours[key] == value, f"row {number} {key}"
        assert [row["calibration"]["seed"] for row in rows] == [42, 43, 44]
        assert rows[0]["kind"] == "parity-reference"
        assert rows[0]["model"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert rows[0]["scheme"]["bits"] == 4
        assert rows[0]["reference_environment"]["device"] == "xpu"
        assert "labelled tree1112" in rows[0]["notes"]
        assert all("labelled tree1117" in row["notes"] for row in rows[1:])
        assert rows[0]["memory"]["mround_peak_bytes"] == 14_249_222_882
        mround = [row["perplexity"]["quantized"] for row in rows]
        reference = [row["perplexity"]["reference"] for row in rows]

        def spread(values: list[float]) -> float:
            return max(values) / min(values) - 1

        # The rule set before the runs (MEMORY.md Q-020): a gap only if the
        # reference's mean leads MRound's by more than the larger of the two
        # sides' spreads over the seeds. It does not lead at all: MRound is
        # 0.57 percent ahead on the means, inside the reference's own spread
        # of 0.99 percent, so the row is a draw and the ranges overlap.
        lead = sum(mround) / sum(reference) - 1
        assert lead == pytest.approx(-0.005702, abs=5e-7)
        assert spread(reference) == pytest.approx(0.009918, abs=5e-7)
        assert spread(mround) == pytest.approx(0.004704, abs=5e-7)
        assert abs(lead) < max(spread(reference), spread(mround))
        assert max(mround) > min(reference)
        # Seed 42, the one draw rows 245 to 247 rested on, was the reference's
        # best of the three and MRound's worst.
        assert reference.index(min(reference)) == mround.index(max(mround)) == 0

    # Q-021's table, scored on 2026-11-20: Qwen2.5-0.5B-Instruct at 3 bits on
    # seeds 42 to 44, the reference's default tuning on the Arc graphics, and
    # MRound's seed 42 arm of tree1113 beside its seeds 43 and 44 of tree1118,
    # trees that differ in the version string and in docstrings alone
    # (MEMORY.md, "Logs 0368 and 0369" and "Rows 252 and 253").
    Q021_SEEDS = (244, 252, 253)

    def test_q021_is_one_configuration_on_three_seeds_and_reads_as_a_win(self) -> None:
        # The rows differ in what the seed decides and in nothing else, MRound's
        # allocator peak among it: seed 42's arm spiked in two blocks to
        # 11,152,945,470 bytes, where seeds 43 and 44 peaked at the same byte.
        # The reference's device pool peaked at one figure on all three.
        entries = self._entries()
        assert len(entries) >= 253
        rows = [entries[number - 1] for number in self.Q021_SEEDS]
        of_the_seed = (*self.OF_THE_SEED, "memory.mround_peak_bytes")
        first = self._leaves(rows[0])
        for number, row in zip(self.Q021_SEEDS[1:], rows[1:], strict=True):
            ours = self._leaves(row)
            assert set(ours) == set(first), f"row {number}"
            for key, value in first.items():
                if key in self.OF_THE_ROW or key.startswith(of_the_seed):
                    continue
                assert ours[key] == value, f"row {number} {key}"
        assert [row["calibration"]["seed"] for row in rows] == [42, 43, 44]
        assert rows[0]["kind"] == "parity-reference"
        assert rows[0]["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert rows[0]["scheme"]["bits"] == 3
        assert rows[0]["reference_environment"]["device"] == "xpu"
        assert rows[0]["memory"]["reference_peak_bytes"] == 10_057_940_992
        assert "labelled tree1113" in rows[0]["notes"]
        assert all("labelled tree1118" in row["notes"] for row in rows[1:])
        assert rows[0]["memory"]["mround_peak_bytes"] == 11_152_945_470
        assert {row["memory"]["mround_peak_bytes"] for row in rows[1:]} == {10_929_575_642}
        mround = [row["perplexity"]["quantized"] for row in rows]
        reference = [row["perplexity"]["reference"] for row in rows]

        def spread(values: list[float]) -> float:
            return max(values) / min(values) - 1

        # The rule set before the runs (MEMORY.md Q-021): a win only if
        # MRound's mean leads the reference's by more than the larger of the two
        # sides' spreads over the seeds. It does: 4.57 percent ahead on the
        # means, past the reference's own spread of 3.72 percent, ahead on every
        # seed, and with the ranges apart.
        lead = sum(mround) / sum(reference) - 1
        assert lead == pytest.approx(-0.045698, abs=5e-7)
        assert spread(reference) == pytest.approx(0.037229, abs=5e-7)
        assert spread(mround) == pytest.approx(0.031908, abs=5e-7)
        assert abs(lead) > max(spread(reference), spread(mround))
        assert all(ours < theirs for ours, theirs in zip(mround, reference, strict=True))
        assert max(mround) < min(reference)
        # Seed 42, the one draw row 244 rested on, was again the reference's
        # best of the three and MRound's worst, as in Q-020's table.
        assert reference.index(min(reference)) == mround.index(max(mround)) == 0

    # Q2's task suite, run on the checkpoints of rows 237 and 238 on 2026-11-15
    # and again on 2026-11-16, when the next block repeated the chain
    # (MEMORY.md, "Rows 239 to 242"): the same three checkpoints a row, scored
    # a day apart.
    SUITE_RUN_TWICE = ((241, 239), (242, 240))

    def test_the_suite_run_twice_on_one_row_repeats_every_figure(self) -> None:
        # Only the time the arms took and the date may differ: the same
        # evaluation, and every arm's figures to the last digit, which is what
        # lets rows 241 and 242 stand as a reproduction rather than a second
        # measurement.
        entries = self._entries()
        assert len(entries) >= 242
        for number, earlier in self.SUITE_RUN_TWICE:
            row, before = entries[number - 1], entries[earlier - 1]
            assert row["kind"] == before["kind"] == "zeroshot", f"row {number}"
            assert row["evaluation"] == before["evaluation"], f"row {number}"
            assert row["tasks"] == before["tasks"], f"row {number}"
            differ = {key for key in row.keys() | before.keys() if row.get(key) != before.get(key)}
            assert differ <= {"cost", "recorded"}, f"row {number} differs in {sorted(differ)}"

    def test_every_zero_shot_row_repeats_the_head_to_head_it_cites(self) -> None:
        # A zero shot row scores the three checkpoints of one head to head row
        # and repeats its configuration, which is what lets a reader join the
        # two (RunRecord, mround/eval/results.py). Rows 1 to 96 predate the
        # tasks field and have no such key at all, hence get.
        entries = self._entries()
        retracted = {
            int(row["source"].removeprefix("row "))
            for row in entries
            if row["kind"] == "retraction"
        }
        zero_shot = [
            (number, row)
            for number, row in enumerate(entries, start=1)
            if row["kind"] == "zeroshot"
        ]
        assert len(zero_shot) >= 8, "rows 97 to 104"
        # From D-056 a zero shot row may cite a row set against round-to-nearest
        # instead, under its own key and with round-to-nearest's arm, and from
        # D-066 one set against GPTQ or AWQ, with that arm.
        cites = {
            "head_to_head_row": ("parity-reference", {"original", "reference", "quantized"}),
            "rtn_row": ("parity-rtn", {"original", "rtn", "quantized"}),
            "baseline_row": ("parity-baseline", {"original", "baseline", "quantized"}),
        }
        for number, row in zero_shot:
            named = [key for key in cites if key in row["evaluation"]]
            assert len(named) == 1, f"row {number} names {named}"
            kind, arms = cites[named[0]]
            cited = row["evaluation"][named[0]]
            assert 1 <= cited < number, f"row {number} cites a later row"
            original = entries[cited - 1]
            assert original["kind"] == kind, f"row {number} cites row {cited}"
            assert cited not in retracted, f"row {number} cites a retracted row"
            assert re.search(rf"\brow {cited}\b", row["notes"]), f"row {number}"
            for field in ("model", "scheme", "calibration", "tuning"):
                assert row[field] == original[field], f"row {number} {field} is not row {cited}'s"
            assert row["perplexity"] is None
            assert original.get("tasks") is None
            tasks = row.get("tasks") or {}
            assert set(tasks) == arms, f"row {number}"
            for arm in tasks.values():
                assert set(arm) == set(row["evaluation"]["suite"]), f"row {number}"

    def test_every_zero_shot_row_of_a_model_repeats_its_original(self) -> None:
        # The suite is deterministic on Metal: each model's original, scored
        # again beside every comparison of that model, gives the same figures
        # to the last digit, which is what lets RESULTS.md set the rows of one
        # model side by side. Rows 322 to 351 brought three models besides
        # Qwen2.5-0.5B-Instruct (MEMORY.md, "R1 scored").
        entries = self._entries()
        assert len(entries) >= 351
        first: dict[str, tuple[int, Any]] = {}
        for number, row in enumerate(entries, start=1):
            if row["kind"] != "zeroshot":
                continue
            earlier, figures = first.setdefault(row["model"], (number, row["tasks"]["original"]))
            assert row["tasks"]["original"] == figures, f"row {number} is not row {earlier}"
        assert len(first) >= 4

    # The nine MRound checkpoints scored in two rows of 330 to 351, beside the
    # reference's SignRound v2 arm and beside its default arm of one seed: the
    # 2 bit tables on Qwen2.5-1.5B-Instruct (rows 165 to 170) and on
    # Qwen2.5-3B-Instruct (rows 151, 152 and 155 to 158), and the mixed 2.5
    # one on Qwen2.5-3B-Instruct (rows 201 to 206). Then R5's two at
    # `auto-round-best`, seed 42 on Qwen2.5-0.5B-Instruct (MEMORY.md, "R5's
    # task suites"): row 48's mixed 2.5 checkpoint beside the reference's
    # SignRound v2 arm of row 352 and its default arm of row 48, and MRound's
    # 2 bit one beside those of rows 353 and 354. The last pair is the mixed
    # one again, of rows 358 and 359, on a checkpoint made three months later.
    SCORED_BESIDE_BOTH_TUNINGS = (
        (331, 330),
        (333, 332),
        (335, 334),
        (340, 339),
        (342, 341),
        (344, 343),
        (347, 346),
        (349, 348),
        (351, 350),
        (355, 327),
        (356, 357),
        (366, 367),
    )

    def test_a_checkpoint_scored_beside_both_tunings_repeats_its_figures(self) -> None:
        entries = self._entries()
        assert len(entries) >= 371
        for number, twin in self.SCORED_BESIDE_BOTH_TUNINGS:
            row, other = entries[number - 1], entries[twin - 1]
            assert row["kind"] == other["kind"] == "zeroshot", f"row {number}"
            cited = entries[row["evaluation"]["head_to_head_row"] - 1]
            cited_twin = entries[other["evaluation"]["head_to_head_row"] - 1]
            assert cited["calibration"]["seed"] == cited_twin["calibration"]["seed"]
            # One MRound checkpoint: the same perplexity in both head to head rows.
            mround = cited["perplexity"]["quantized"]
            assert mround == cited_twin["perplexity"]["quantized"], f"row {number}"
            assert row["evaluation"]["suite"] == other["evaluation"]["suite"]
            for arm in ("original", "quantized"):
                assert row["tasks"][arm] == other["tasks"][arm], f"row {number} {arm}"
            assert row["tasks"]["reference"] != other["tasks"]["reference"], f"row {number}"

    # The tables of accuracies RESULTS.md prints from zero shot rows, each
    # named by the head to head rows those rows score: three seeds against
    # both of the reference's tunings (the default arms, then the SignRound v2
    # ones), seeds against one tuning, and two single rows side by side.
    TASK_NAMES = (
        ("lambada_openai", "LAMBADA"),
        ("hellaswag", "HellaSwag"),
        ("winogrande", "Winogrande"),
        ("piqa", "PIQA"),
        ("mmlu", "MMLU"),
        ("truthfulqa_mc1", "TruthfulQA MC1"),
        ("truthfulqa_mc2", "TruthfulQA MC2"),
        ("openbookqa", "OpenBookQA"),
        ("boolq", "BoolQ"),
        ("rte", "RTE"),
        ("arc_easy", "ARC Easy"),
        ("arc_challenge", "ARC Challenge"),
    )
    BOTH_TUNINGS_TABLES = (
        ((160, 162, 164), (159, 161, 163)),  # Qwen2.5-0.5B-Instruct, 2 bits
        ((166, 168, 170), (165, 167, 169)),  # Qwen2.5-1.5B-Instruct, 2 bits
        ((152, 156, 158), (151, 155, 157)),  # Qwen2.5-3B-Instruct, 2 bits
        ((202, 204, 206), (201, 203, 205)),  # Qwen2.5-3B-Instruct, mixed 2.5
    )
    ONE_TUNING_TABLES = (
        (216, 220, 224),  # Qwen2.5-0.5B-Instruct, mixed 2.5
        (215, 219, 223),  # the same, the reference's SignRound v2 tuning
        (244, 252, 253),  # Qwen2.5-0.5B-Instruct, 3 bits
        (245, 250, 251),  # Qwen2.5-1.5B-Instruct, 4 bits
        (246,),  # Qwen2.5-3B-Instruct, 4 bits
        (49, 50, 51),  # SmolLM2-135M-Instruct, mixed 2.5
        (358, 360, 361),  # Qwen2.5-0.5B-Instruct, mixed 2.5, the strongest corner
        (353, 362, 363),  # the same corner at 2 bits
    )
    SIDE_BY_SIDE_TABLES = (
        ((54, "4 bits"), (380, "2 bits")),  # SmolLM2-135M-Instruct
        ((216, "200 steps"), (48, "1,000 steps")),  # the reference's two recipes
    )

    @staticmethod
    def _public(name: str) -> str:
        """A public document as this tree carries it: under public/ here, at the root exported."""
        for path in (REPO_ROOT / "public" / name, REPO_ROOT / name):
            if path.exists():
                return path.read_text(encoding="utf-8")
        pytest.skip(f"no {name} in this tree")

    @classmethod
    def _results_md(cls) -> str:
        return cls._public("RESULTS.md")

    @staticmethod
    def _signed(value: float) -> str:
        value = round(value, 2)
        return "0.00" if value == 0 else f"{value:+.2f}"

    @classmethod
    def _accuracy(cls, row: dict[str, Any], arm: str, task: str | None) -> float:
        """An arm's accuracy in percent on one task, or its mean over the twelve."""
        tasks = row["tasks"][arm]
        if task is None:
            return 100 * statistics.fmean(tasks[name]["acc"] for name, _ in cls.TASK_NAMES)
        return 100 * float(tasks[task]["acc"])

    @classmethod
    def _against(cls, rows: list[dict[str, Any]], task: str | None) -> list[float]:
        return [
            cls._accuracy(r, "quantized", task) - cls._accuracy(r, "reference", task) for r in rows
        ]

    @classmethod
    def _table(cls, head: str, line: Any) -> str:
        """A table whose first line is the mean and whose tasks follow by MRound's lead."""
        columns = head.count("|") - 1
        lines = [head, "|" + "---|" * columns, line(None, "mean of the twelve", " points")[0]]
        tasks = sorted((line(task, name, "") for task, name in cls.TASK_NAMES), key=lambda x: -x[1])
        return "\n".join([*lines, *(text for text, _ in tasks)])

    @classmethod
    def _both_tunings_table(cls, default: list[dict[str, Any]], own: list[dict[str, Any]]) -> str:
        def line(task: str | None, label: str, unit: str) -> tuple[str, float]:
            o = cls._accuracy(default[0], "original", task)
            m = statistics.fmean(cls._accuracy(r, "quantized", task) for r in default)
            first, second = cls._against(default, task), cls._against(own, task)
            cells = [
                label,
                f"{o:.2f}",
                f"{m:.2f}",
                f"{statistics.fmean(cls._accuracy(r, 'reference', task) for r in default):.2f}",
                cls._signed(statistics.fmean(first)) + unit,
                f"{cls._signed(min(first))} to {cls._signed(max(first))}",
                f"{statistics.fmean(cls._accuracy(r, 'reference', task) for r in own):.2f}",
                cls._signed(statistics.fmean(second)) + unit,
                f"{cls._signed(min(second))} to {cls._signed(max(second))}",
            ]
            return "| " + " | ".join(cells) + " |", statistics.fmean(first)

        head = (
            "| task | original | MRound | the reference's default | MRound against it | per seed"
            " | the reference's SignRound v2 | MRound against it | per seed |"
        )
        return cls._table(head, line)

    @classmethod
    def _one_tuning_table(cls, rows: list[dict[str, Any]]) -> str:
        seeds = len(rows) > 1

        def line(task: str | None, label: str, unit: str) -> tuple[str, float]:
            against = cls._against(rows, task)
            cells = [
                label,
                f"{cls._accuracy(rows[0], 'original', task):.2f}",
                f"{statistics.fmean(cls._accuracy(r, 'reference', task) for r in rows):.2f}",
                f"{statistics.fmean(cls._accuracy(r, 'quantized', task) for r in rows):.2f}",
                cls._signed(statistics.fmean(against)) + unit,
            ]
            if seeds:
                cells.append(f"{cls._signed(min(against))} to {cls._signed(max(against))}")
            return "| " + " | ".join(cells) + " |", statistics.fmean(against)

        head = "| task | original | reference | MRound | MRound against it |"
        return cls._table(head + (" per seed |" if seeds else ""), line)

    @classmethod
    def _side_by_side_table(
        cls, first: tuple[dict[str, Any], str], second: tuple[dict[str, Any], str]
    ) -> str:
        (a, of_a), (b, of_b) = first, second

        def line(task: str | None, label: str, unit: str) -> tuple[str, float]:
            cells = [label, f"{cls._accuracy(a, 'original', task):.2f}"]
            for row in (a, b):
                reference = cls._accuracy(row, "reference", task)
                mround = cls._accuracy(row, "quantized", task)
                cells += [
                    f"{reference:.2f}",
                    f"{mround:.2f}",
                    cls._signed(mround - reference) + unit,
                ]
            return "| " + " | ".join(cells) + " |", cls._against([b], task)[0]

        head = (
            f"| task | original | reference, {of_a} | MRound, {of_a} | MRound against it"
            f" | reference, {of_b} | MRound, {of_b} | MRound against it |"
        )
        return cls._table(head, line)

    def _scored(self) -> dict[int, dict[str, Any]]:
        """The zero shot rows by the head to head row each scores."""
        return {
            row["evaluation"]["head_to_head_row"]: row
            for row in self._entries()
            if row["kind"] == "zeroshot" and "head_to_head_row" in row["evaluation"]
        }

    # The mixed arm's twin is row 227, whose reference arm row 216 scored as
    # well: the suite on row 216 is its 0.15.0 side.
    SUITE_OF_THE_SAME_ARM = (227, 216)

    def test_results_md_reads_the_later_release_on_the_suite(self) -> None:
        entries, scored = self._entries(), self._scored()
        assert len(entries) >= 392
        twin_row, suite = self.SUITE_OF_THE_SAME_ARM
        one, other = (entries[number - 1]["perplexity"] for number in (twin_row, suite))
        assert one["reference"] == other["reference"]
        leads, moved, means = [], [], []
        for _, _, pairs in self.LATER_RELEASE:
            rows = [scored[number] for number, *_ in pairs]
            twins = [scored[suite if twin == twin_row else twin] for _, twin, _ in pairs]
            theirs = [self._accuracy(row, "reference", None) for row in rows]
            before = [self._accuracy(row, "reference", None) for row in twins]
            ours = [self._accuracy(row, "quantized", None) for row in rows]
            assert ours == [self._accuracy(row, "quantized", None) for row in twins]
            leads.append([mine - other for mine, other in zip(ours, theirs, strict=True)])
            moved.append([now - then for now, then in zip(theirs, before, strict=True)])
            means.append(tuple(statistics.fmean(side) for side in (ours, theirs, before)))
        (mround, default, default_before), (_, own, own_before), of_the_mixed_arm = means
        mixed, against, mixed_before = of_the_mixed_arm
        flat = self._flat(self._results_md())
        a, b, c = leads[0]
        d, e, f = leads[1]
        assert (
            f"Against the default ones at 2 bits it leads by {a:.2f}, {b:.2f} and {c:.2f} points,"
            f" {mround - default:.2f} on the mean ({mround:.2f} against {default:.2f}), the ranges"
            f" apart; against the SignRound v2 ones by {d:.2f}, {e:.2f} and {f:.2f},"
            f" {mround - own:.2f} on the mean (against {own:.2f}), the ranges overlapping; and at"
            f" mixed 2.5 by {leads[2][0]:.2f} ({mixed:.2f} against {against:.2f}). Against the"
            f" 0.15.0 arms those leads are {mround - default_before:.2f}, {mround - own_before:.2f}"
            f" and {mixed - mixed_before:.2f}."
        ) in flat
        a, b, c = moved[0]
        d, e, f = moved[1]
        assert (
            f"moved by {a:.2f}, {b:.2f} and {c:.2f} points, and its SignRound v2 arms by"
            f" {d:.2f}, {e:.2f} and {f:.2f}."
        ) in flat

    def test_results_md_prints_its_task_tables_from_the_ledger(self) -> None:
        # Each such table is its rows put through one computation, the
        # differences taken before rounding and the tasks in order of
        # MRound's lead, so a figure copied or rounded by hand shows here.
        assert len(self._entries()) >= 388
        results, scored = self._results_md(), self._scored()
        tables = [
            *(
                self._both_tunings_table([scored[n] for n in default], [scored[n] for n in own])
                for default, own in self.BOTH_TUNINGS_TABLES
            ),
            *(self._one_tuning_table([scored[n] for n in rows]) for rows in self.ONE_TUNING_TABLES),
            *(
                self._side_by_side_table((scored[a], of_a), (scored[b], of_b))
                for (a, of_a), (b, of_b) in self.SIDE_BY_SIDE_TABLES
            ),
        ]
        for table in tables:
            assert table in results, table.splitlines()[2]
