# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""A1's support matrix: a small member of each common dense family, probed, then run.

ROAD-TO-1.0.md A1 asks for the coverage, a 4 bit quantization and an ``mlx-lm``
generation on a small member of each common dense family, sliding window models
included, published as a table. MEMORY.md D-067 sets its scope: the twenty
families of :data:`FAMILIES`, each from its official repository (two of them
gated, which needs a Hub token of the maintainer's own on the Mac), each
quantized at MRound's default recipe; D-073 records what the first probe changed
in it, Phi-2 in OpenELM's place and Gemma 4 after the others.

The default recipe costs hours a model, so nothing is tuned before every
member has been probed, and the probe asks what would stop a run or spoil it
without tuning anything::

    python -u scripts/support_matrix.py --stage probe
    python -u scripts/support_matrix.py --stage probe --family gemma3 llama
    python -u scripts/support_matrix.py --list

For each member, in this order, each step recorded whatever happens:

1. **The configuration.** Its architecture, depth, positions, sliding window,
   tied embeddings, stored precision, a quantization it already carries, and
   custom modeling code (``auto_map``), whose Python a checkpoint now carries
   along (D-072).
2. **The load,** through MRound's own loader, which is ``mlx-lm``'s, and the
   snapshot it read.
3. **What quantize would refuse:** a quantization predicate that acts on one of
   the model's layers (D-068), a block stack discovery cannot find or that
   contradicts the configuration's depth, the coverage at group sizes 64 and
   128, and a model the block loop's recording of every block's arguments
   refuses (D-070).
4. **What each block is handed,** at the member's own sequence length, the
   default recipe's 2,048 tokens or fewer where the model has fewer positions:
   a sliding window shows only in sequences longer than the window, which the
   first probe's 256 tokens were not for Gemma 3's 512 (log0385). Every block
   is captured on its own and set against block zero, the blocks that differ
   are named, and the block loop's recording of all of them in one pass is set
   against those captures, block by block.
5. **Propagation and determinism:** every block's output, computed with its
   own arguments, against what the model hands the next block, and two
   captures of block zero against each other.
6. **The original's generation** through ``mlx-lm``'s own ``generate``: a fixed
   prompt, its chat template where it has one, 32 tokens, greedy.

Every member's report goes to ``benchmarks/support/probe/<family>.json`` and one
line of it to the table printed at the end. A member that fails at a step is
reported at that step and the run moves on; the probe writes nothing to the
ledger, since nothing in it is a measurement of quality.

The second stage runs the cells, the shortest predicted first, each member in a
process of its own so that one that fails, or exhausts the memory, leaves the
others to run::

    caffeinate -i python -u scripts/support_matrix.py --stage cells
    python -u scripts/support_matrix.py --stage cell --family gpt_neox

A cell (D-067) is, in this order, each step recorded whatever happens
(MEMORY.md D-074):

1. **The plan:** the member's sequence length, 2,048 tokens or its positions
   where fewer, and the memory and time the rules of ``mround/planner`` predict
   for its run. A run predicted past the budget runs in the fewest pieces that
   fit, which the cell says, and one that no number of pieces fits is left to
   ``quantize`` to refuse.
2. **MRound,** by ``quantize``'s own defaults, which are ``mround quantize``'s:
   4 bits, group size 64, symmetric, from the observed range, the tensors
   outside the blocks kept at the model's own precision, at the default recipe
   of 128 sequences and 200 steps. Until 2026-12-03 the default rounded those
   tensors too, and every cell run before then did (D-080). The sequences are
   the reference's, every one a document's opening tokens, asked for by name:
   since 2026-12-06 ``quantize`` staggers them by default where the tokenizer
   begins every text with its beginning of sequence token (D-082), so that
   such a member's cell at ``quantize``'s defaults is its ``staggered`` one
   (:func:`at_default`) and its base cell the reference's data.
3. **Round-to-nearest** at the same scheme and coverage, nothing learned.
4. **The perplexity** of the original, of round-to-nearest and of MRound, each
   at float32 on 65,536 tokens of WikiText-2 in windows of the member's length.
5. **The generations** of the original and of MRound's checkpoint, each loaded
   by stock ``mlx-lm`` itself, as the probe's.
6. **The ledger row,** a ``support`` row.

Its report goes to ``benchmarks/support/cells/<family>.json`` and its two
checkpoints to ``outputs/support/<family>/``. A cell already done is skipped, so
the queue can be stopped and started again. A cell that stopped after its
tuning keeps the checkpoint the tuning made, once the run record beside it says
it is this cell's, and anything else starts over, its checkpoints cleared
first. ``--again`` runs a done cell again from the start, which adds a second
row and leaves the first. ``--variant`` runs a cell at a change to the default
recipe, a cell of its own named ``<family>+<variant>`` with a row of its own
(D-076); ``outliers`` turns the outlier suppressed loss on at 4 bits, and
``staggered`` starts every other calibration sequence inside its document,
without the beginning of sequence token (D-079).

A cell done with the tensors outside its blocks rounded, as every cell before
2026-12-03 was, is not done at today's default, and the queue runs it again
without tuning anything: its blocks do not depend on those tensors, so its
checkpoint is written again with them kept dense (``keep_remainder_dense``),
round-to-nearest is built at the same coverage, and the two are scored and
generated from again, a row of its own (D-080). The report it replaces names
that cell's row.

Two stages read what the cells left (MEMORY.md D-076, D-077, D-078)::

    python -u scripts/support_matrix.py --stage diagnose --family llama qwen2
    python -u scripts/support_matrix.py --stage diagnose --family llama --views bos
    python -u scripts/support_matrix.py --stage recurrence --family qwen3.5

The diagnosis takes a cell's two checkpoints apart from the original and from
each other without tuning anything. It always scores the three again, on fewer
tokens, with each arm's divergence from the original, window by window and
position by position; then the views ``--views`` names, all four unless it
names some: the tensors outside the blocks replaced in both arms by the
original's own, rounded at 6 and at 8 bits and kept, so that the remainder's
share is apart and what a wider one would store beside it (D-078); windows
begun with the tokenizer's beginning of sequence, as every calibration sequence
is; MRound's blocks put into round-to-nearest's checkpoint one after another;
and each block's error against the original's own, at a window's first
position and elsewhere. A member with no checkpoints is passed over. Its report
goes to ``benchmarks/support/diagnose/<family>.json``, a view run again
replacing what the report held of it and leaving the others; the reports are
evidence for a decision, not figures to quote, and write no row. The recurrence
stage compares a model's logits with its gated delta rule run as ``mlx-lm``'s
kernel, as the chunked form MRound tunes through, and as that form with its
matrix products on the CPU, so that the GPU's products are apart from the
rule's arithmetic (D-078), a report in
``benchmarks/support/recurrence/<family>.json``.

One more stage reads each member's tokenizer and nothing else::

    python -u scripts/support_matrix.py --stage packing

It loads each member as ``quantize`` does, its weights left on disk, and says
which packing ``quantize``'s default makes of its tokenizer: staggered where
the tokenizer begins every text with its beginning of sequence token, the
reference's elsewhere (D-082), and so which cell is the member's at
``quantize``'s defaults. A member the matrix records otherwise
(:data:`OPENS_WITH_BOS`) fails it; nothing is written.

And one reads the ledger alone::

    python -u scripts/support_matrix.py --stage table

It prints the table RESULTS.md publishes: each member's row at ``quantize``'s
defaults, the latest of its cell at the defaults with the tensors outside the
blocks kept dense and none a retraction names (:func:`default_rows`), in the
matrix's order, and a test holds the published copy to it.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

REPORTS = REPO_ROOT / "benchmarks" / "support" / "probe"
CELLS = REPO_ROOT / "benchmarks" / "support" / "cells"
OUTPUTS = REPO_ROOT / "outputs" / "support"
LEDGER = REPO_ROOT / "benchmarks" / "ledger.jsonl"
ENVIRONMENTS = REPO_ROOT / "benchmarks" / "environments"
RULE = "=" * 78

# A cell's scheme: quantize's own defaults, which the command line's are (D-074).
BITS = 4
GROUP_SIZE = 64
# And what a uniform run does with the tensors outside its blocks by default:
# keeps them at the model's own precision from 2026-12-03, as the reference
# keeps a tied head, where every cell before then rounded them (D-080).
DENSE_REMAINDER = True
# Where a cell is scored, as the rows set against round-to-nearest are (D-054):
# all three models at float32, on one token set, in windows of the default
# recipe's length or of the model's positions where it has fewer (D-071).
EVAL_DATASET = "wikitext2"
EVAL_TOKENS = 65536
EVAL_SEQ_LEN = 2048

# Two sequences, at the length the member will be calibrated at: what a block
# is handed can depend on the length, a sliding window showing only past it.
SAMPLES = 2
DEFAULT_SEQ_LEN = 2048
PROMPT = "Explain in two sentences why the sky is blue."
GENERATED_TOKENS = 32


@dataclasses.dataclass(frozen=True)
class Member:
    """One family's representative in the matrix.

    Attributes:
        family: The name the matrix gives the family.
        architecture: ``mlx-lm``'s ``model_type`` for it, checked against the
            configuration the Hub serves.
        model: The repository, its official one (D-067).
        gated: Whether the Hub asks for a license to be accepted first.
        seq_len: Tokens per calibration sequence at its default recipe, which
            is 2,048 but for a model with fewer positions (D-071).
        deferred: Why the member is run after the others, or ``None``.
        variant: The change to the default recipe a cell runs, one of
            :data:`VARIANTS`, or ``None`` for the default itself. A varied
            member's ``family`` carries it after a ``+``, so that its report
            and its checkpoints sit apart from the default cell's.
    """

    family: str
    architecture: str
    model: str
    gated: bool = False
    seq_len: int = DEFAULT_SEQ_LEN
    deferred: str | None = None
    variant: str | None = None

    @property
    def base(self) -> str:
        """The family's own name, without the variant."""
        return self.family.split("+", 1)[0]


# MEMORY.md D-067: the maintainer's broad scope, twenty families, each by its
# smallest current dense member that ships unquantized weights. Qwen2.5 has
# been measured at every width since September and is probed with the rest so
# that the table covers it the same way; SmolLM2, the other Llama style model
# measured so far, stands behind Llama 3.2 here. D-073: Phi-2 in place of
# OpenELM, whose repositories ship no tokenizer, GPT-2 at its 1,024 positions,
# and Gemma 4 after the others.
GEMMA4_DEFERRED = (
    "after the others (D-073): its blocks hand keys and values on to later "
    "blocks, which the block loop cannot carry yet, and it loads only from "
    "mlx-lm 0.32"
)
FAMILIES: tuple[Member, ...] = (
    Member("llama", "llama", "meta-llama/Llama-3.2-1B-Instruct", gated=True),
    Member("qwen2", "qwen2", "Qwen/Qwen2.5-0.5B-Instruct"),
    Member("qwen3", "qwen3", "Qwen/Qwen3-0.6B"),
    Member("qwen3.5", "qwen3_5", "Qwen/Qwen3.5-0.8B"),
    Member("gemma3", "gemma3_text", "google/gemma-3-1b-it", gated=True),
    Member("gemma4", "gemma4", "google/gemma-4-E2B-it", deferred=GEMMA4_DEFERRED),
    Member("phi3", "phi3", "microsoft/Phi-4-mini-instruct"),
    Member("ministral3", "mistral3", "mistralai/Ministral-3-3B-Instruct-2512-BF16"),
    Member("smollm3", "smollm3", "HuggingFaceTB/SmolLM3-3B"),
    Member("olmo2", "olmo2", "allenai/OLMo-2-0425-1B-Instruct"),
    Member("granite", "granite", "ibm-granite/granite-3.3-2b-instruct"),
    Member("exaone4", "exaone4", "LGAI-EXAONE/EXAONE-4.0-1.2B"),
    Member("ernie4.5", "ernie4_5", "baidu/ERNIE-4.5-0.3B-PT"),
    Member("hunyuan", "hunyuan_v1_dense", "tencent/Hunyuan-0.5B-Instruct"),
    Member("internlm2", "internlm2", "internlm/internlm2_5-1_8b-chat"),
    Member("stablelm", "stablelm", "stabilityai/stablelm-2-1_6b-chat"),
    Member("phi", "phi", "microsoft/phi-2"),
    Member("lfm2", "lfm2", "LiquidAI/LFM2.5-350M"),
    Member("gpt2", "gpt2", "openai-community/gpt2", seq_len=1024),
    Member("gpt_neox", "gpt_neox", "EleutherAI/pythia-160m"),
)


# A cell run at something other than the default recipe, to test a reading of
# a default cell's result (MEMORY.md D-076): the settings each changes, the
# tuning's fields and the calibration's packing. ``outliers`` turns on the
# outlier suppressed loss at 4 bits, which quantize applies below 4 bits only:
# the reconstruction loss without the largest thousandth of its errors.
# ``staggered`` starts every other calibration sequence a few tokens into its
# document without the beginning of sequence token, as the evaluator's windows
# but the first start (D-079).
VARIANTS: dict[str, dict[str, Any]] = {
    "outliers": {"suppress_outliers": True},
    "staggered": {"packing": "staggered"},
}
# The base cells' packing, the reference's, which a variant that names none
# keeps. It is asked for by name, so that a base cell is one recipe whatever
# quantize's own default makes of the member's tokenizer: since D-082 that is
# "staggered" where the tokenizer begins every text with its beginning of
# sequence token, which makes such a member's cell at the default its
# staggered one (:func:`at_default`).
BASE_PACKING = "filter"
# The members whose tokenizer begins every text with its beginning of sequence
# token, as each one's diagnosis found (``benchmarks/support/diagnose``, the
# view of the windows begun; logs 0397 and 0400): the ones quantize calibrates
# staggered by default (D-082). Gemma 4 is not among them until it has loaded.
OPENS_WITH_BOS = frozenset({"gemma3", "internlm2", "lfm2", "llama", "ministral3"})


def varied(member: Member, variant: str | None) -> Member:
    """``member`` at ``variant``, or as it is for ``None``."""
    if variant is None:
        return member
    if variant not in VARIANTS:
        msg = f"no variant {variant!r}; there are {', '.join(sorted(VARIANTS))}"
        raise SystemExit(msg)
    return dataclasses.replace(member, family=f"{member.base}+{variant}", variant=variant)


def at_default(member: Member) -> Member:
    """The cell of ``member`` that ``quantize``'s defaults make (D-082).

    Its ``staggered`` cell where the tokenizer begins every text with its
    beginning of sequence token, which ``quantize`` calibrates staggered by
    default; the member itself for any other, its base cell being the
    reference's sequences, which ``quantize`` keeps for that tokenizer.
    """
    if member.variant is not None:
        msg = f"{member.family} is a variant; at_default reads a member as the matrix lists it"
        raise ValueError(msg)
    return varied(member, "staggered") if member.base in OPENS_WITH_BOS else member


# The table RESULTS.md publishes of A1 (ROAD-TO-1.0.md): each member's cell at
# quantize's defaults, read from the ledger alone, so that a test holds the
# published copy to the ledger, which ships beside it.
TABLE_COLUMNS = (
    "model",
    "architecture",
    "sequences",
    "original",
    "round-to-nearest",
    "MRound",
    "MRound against round-to-nearest",
    "bits per weight",
    "hours",
    "peak GB",
    "row",
)


def default_rows(ledger: list[dict[str, Any]]) -> dict[str, tuple[int, dict[str, Any]]]:
    """Each member's latest row at ``quantize``'s defaults, by family, with its number.

    The row of the cell :func:`at_default` names, written with the tensors
    outside the blocks kept dense (D-080), and never one a retraction names;
    a member with no such row, as Gemma 4 until it runs, is left out. In the
    matrix's order.
    """
    retracted = {
        int(str(row.get("source", "")).removeprefix("row "))
        for row in ledger
        if row.get("kind") == "retraction"
    }
    found: dict[str, tuple[int, dict[str, Any]]] = {}
    for member in FAMILIES:
        cell = at_default(member)
        for number, row in enumerate(ledger, start=1):
            evaluation = row.get("evaluation") or {}
            if (
                row.get("kind") == "support"
                and number not in retracted
                and evaluation.get("family") == member.base
                and evaluation.get("variant") == cell.variant
                and (row.get("scheme") or {}).get("dense_remainder") is True
            ):
                found[member.family] = (number, row)
    return found


# Past this a perplexity prints with two decimals and a thousands separator.
_THOUSAND = 1000


def _figure(value: float) -> str:
    """A perplexity as the tables print one: three decimals, or two past a thousand."""
    return f"{value:,.2f}" if value >= _THOUSAND else f"{value:.3f}"


def support_table(ledger: list[dict[str, Any]]) -> str:
    """The table of the members at ``quantize``'s defaults, one line a member."""
    lines = [
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "|" + "|".join(["---"] * 3 + ["---:"] * (len(TABLE_COLUMNS) - 3)) + "|",
    ]
    for number, row in default_rows(ledger).values():
        perplexity = row["perplexity"]
        against = 100 * (perplexity["quantized"] / perplexity["rtn"] - 1)
        lines.append(
            f"| `{row['model']}` | {row['evaluation']['architecture']} "
            f"| {row['calibration']['packing']} | {_figure(perplexity['original'])} "
            f"| {_figure(perplexity['rtn'])} | {_figure(perplexity['quantized'])} "
            f"| {against:+.2f}% | {row['storage']['bits_per_weight']:.2f} "
            f"| {row['cost']['mround_seconds'] / 3600:.2f} "
            f"| {row['memory']['mround_peak_bytes'] / 1e9:.1f} | {number} |"
        )
    return "\n".join(lines)


def _recipe(member: Member, seq_len: int, micro_batches: int = 1) -> Any:
    """The tuning recipe of a member's cell: the default, changed by its variant."""
    from mround.schemes import TuningConfig  # noqa: PLC0415

    changes = VARIANTS[member.variant] if member.variant is not None else {}
    tuned = {key: value for key, value in changes.items() if key != "packing"}
    return TuningConfig(seq_len=seq_len, micro_batches=micro_batches, **tuned)


def _packing(member: Member) -> str:
    """How a member's cell turns its calibration documents into sequences."""
    changes = VARIANTS[member.variant] if member.variant is not None else {}
    return str(changes.get("packing", BASE_PACKING))


def select(names: Iterable[str] | None) -> list[Member]:
    """The members asked for, in the matrix's order, every name checked.

    Raises:
        SystemExit: Naming a family the matrix does not have.
    """
    if not names:
        return list(FAMILIES)
    wanted = list(names)
    known = {member.family for member in FAMILIES}
    unknown = [name for name in wanted if name not in known]
    if unknown:
        msg = f"no family {', '.join(unknown)} in the matrix; --list names them"
        raise SystemExit(msg)
    return [member for member in FAMILIES if member.family in wanted]


def config_facts(config: dict[str, Any]) -> dict[str, Any]:
    """What a configuration says that bears on a run, its text model's where nested.

    A multimodal configuration keeps its language model under ``text_config``,
    which is read for anything the top level does not say.
    """
    text = config.get("text_config") or {}

    def read(*keys: str) -> Any:
        for key in keys:
            for source in (config, text):
                if source.get(key) is not None:
                    return source[key]
        return None

    from mround.pipeline.loader import model_positions  # noqa: PLC0415

    quantization = config.get("quantization_config") or config.get("quantization")
    quantized = (
        quantization.get("quant_method", True) if isinstance(quantization, dict) else quantization
    )
    return {
        "model_type": config.get("model_type"),
        "text_model_type": text.get("model_type"),
        "layers": read("num_hidden_layers", "n_layer", "num_transformer_layers"),
        "context": model_positions(config),
        "sliding_window": read("sliding_window"),
        "tied_embeddings": read("tie_word_embeddings"),
        "dtype": read("torch_dtype", "dtype"),
        "quantized": quantized,
        "custom_code": bool(config.get("auto_map")),
    }


def describe(mx: Any, value: Any, depth: int = 0) -> str:
    """A short, comparable description of one argument a block was handed."""
    if isinstance(value, mx.array):
        return f"array {value.dtype} {tuple(value.shape)}"
    if value is None or isinstance(value, bool | int | float | str):
        return repr(value)
    if isinstance(value, list | tuple) and depth < 2:  # noqa: PLR2004
        inner = ", ".join(describe(mx, item, depth + 1) for item in value[:4])
        return f"{type(value).__name__}[{len(value)}]({inner})"
    if isinstance(value, dict) and depth < 2:  # noqa: PLR2004
        inner = ", ".join(f"{k}={describe(mx, v, depth + 1)}" for k, v in sorted(value.items()))
        return f"dict({inner})"
    return type(value).__name__


def arguments_differ(mx: Any, one: Any, other: Any) -> str | None:
    """How the arguments two blocks were handed differ, besides the hidden state.

    Compared by description first, so that a mask and no mask, or two masks of
    different shapes, are told apart without arithmetic; then arrays by value.
    """
    for first, second in zip(one.args, other.args, strict=True):
        left = [describe(mx, value) for value in first]
        right = [describe(mx, value) for value in second]
        if left != right:
            return f"positional {left} against {right}"
        for a, b in zip(first, second, strict=True):
            if isinstance(a, mx.array) and isinstance(b, mx.array):
                gap = _max_difference(mx, a, b)
                if gap != 0.0:
                    return f"an array differs by up to {gap:.3e}"
    for first_kw, second_kw in zip(one.kwargs, other.kwargs, strict=True):
        named = {k: describe(mx, v) for k, v in first_kw.items()}
        other_named = {k: describe(mx, v) for k, v in second_kw.items()}
        if named != other_named:
            return f"keywords {named} against {other_named}"
        for key, a in first_kw.items():
            b = second_kw[key]
            if isinstance(a, mx.array) and isinstance(b, mx.array):
                gap = _max_difference(mx, a, b)
                if gap != 0.0:
                    return f"keyword {key} differs by up to {gap:.3e}"
    return None


def _max_difference(mx: Any, left: Any, right: Any) -> float:
    """The largest absolute difference between two arrays, as a float."""
    if left.shape != right.shape:
        return float("inf")
    if left.dtype == mx.bool_:
        return float(mx.sum(left != right).item())
    return float(mx.max(mx.abs(left.astype(mx.float32) - right.astype(mx.float32))).item())


def _batches(mx: Any, bundle: Any, seq_len: int) -> tuple[list[Any], str]:
    """Two sequences of ``seq_len`` tokens from the calibration corpus, or random ids."""
    from mround.exceptions import CalibrationError  # noqa: PLC0415
    from mround.pipeline.calibration import build_calibration_set  # noqa: PLC0415

    try:
        calibration = build_calibration_set(
            bundle.tokenizer,
            source="pile-10k",
            n_samples=SAMPLES,
            seq_len=seq_len,
            batch_size=SAMPLES,
        )
    except CalibrationError:
        vocab = int(bundle.config.get("vocab_size") or 32000)
        return [mx.random.randint(0, vocab, (SAMPLES, seq_len))], "random ids"
    return list(calibration.batches), calibration.content_hash


def probe_seq_len(member: Member, positions: int | None) -> int:
    """The member's own sequence length, within the positions its model declares."""
    return member.seq_len if positions is None else min(member.seq_len, positions)


def _recording(bundle: Any, blocks: list[Any], batches: list[Any]) -> tuple[Any, Any]:
    """The block loop's recording of every block's arguments, or why it refuses."""
    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.pipeline.blocks import capture_stack_arguments  # noqa: PLC0415

    try:
        return capture_stack_arguments(bundle.model, blocks, batches), None
    except ArchitectureError as exc:
        return None, str(exc)


def probe_blocks(mx: Any, bundle: Any, layers: int | None, seq_len: int) -> dict[str, Any]:
    """Discovery, coverage, every block's arguments, propagation and determinism."""
    from mround.api import block_coverage  # noqa: PLC0415
    from mround.pipeline.blocks import (  # noqa: PLC0415
        apply_block,
        capture_block_inputs,
        discover_blocks,
        iter_quantizable_linears,
        same_argument,
    )

    found: dict[str, Any] = {}
    blocks = discover_blocks(bundle.model, expected=layers)
    found["blocks"] = len(blocks)
    found["stack"] = blocks[0].name.rsplit(".", 1)[0]
    found["linears_in_block_0"] = [name for name, _ in iter_quantizable_linears(blocks[0].module)]
    counts = {len(list(iter_quantizable_linears(block.module))) for block in blocks}
    found["linears_per_block"] = sorted(counts)
    for group_size in (64, 128):
        coverage = block_coverage(bundle.model, group_size, expected_blocks=layers)
        found[f"coverage_g{group_size}"] = {
            "total": coverage.total,
            "blocked": [f"{path} ({width})" for path, width in coverage.blocked][:8],
            "blocked_count": len(coverage.blocked),
        }

    batches, provenance = _batches(mx, bundle, seq_len)
    found["tokens"] = provenance
    found["seq_len"] = seq_len
    stack, refused = _recording(bundle, blocks, batches)

    first = capture_block_inputs(bundle.model, blocks[0], batches, with_outputs=False)
    differing: dict[str, str] = {}
    disagreeing: list[str] = []
    propagation = 0.0
    previous = first
    for block in blocks:
        captured = first if block.index == 0 else None
        if captured is None:
            captured = capture_block_inputs(bundle.model, block, batches, with_outputs=False)
            difference = arguments_differ(mx, first, captured)
            if difference is not None:
                differing[block.name] = difference
            # The block before, run on what it was handed with its own
            # arguments, against what the model hands this one.
            produced = apply_block(blocks[block.index - 1].module, previous)
            propagation = max(
                propagation,
                *(
                    _max_difference(mx, out, received)
                    for out, received in zip(produced, captured.inputs, strict=True)
                ),
            )
        if stack is not None and not all(
            same_argument(
                mx,
                (captured.args[batch], captured.kwargs[batch]),
                (stack.args[block.index][batch], stack.kwargs[block.index][batch]),
            )
            for batch in range(len(batches))
        ):
            disagreeing.append(block.name)
        previous = captured
    found["arguments_differ"] = differing
    found["propagation_gap"] = propagation
    found["recording"] = (
        {"refused": refused}
        if stack is None
        else {"own": [blocks[index].name for index in stack.own()], "disagree": disagreeing}
    )
    again = capture_block_inputs(bundle.model, blocks[0], batches, with_outputs=False)
    found["determinism_gap"] = max(
        _max_difference(mx, a, b) for a, b in zip(first.inputs, again.inputs, strict=True)
    )
    return found


def _continue(model: Any, tokenizer: Any) -> dict[str, Any]:
    """A greedy continuation of :data:`PROMPT`, in its chat template where it has one."""
    from mlx_lm import generate  # noqa: PLC0415

    templated = bool(getattr(tokenizer, "chat_template", None))
    if templated:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT}], add_generation_prompt=True, tokenize=False
        )
    else:
        prompt = PROMPT
    started = time.perf_counter()
    text = generate(model, tokenizer, prompt=prompt, max_tokens=GENERATED_TOKENS)
    return {
        "chat_template": templated,
        "text": text,
        "seconds": round(time.perf_counter() - started, 2),
    }


def generate_original(bundle: Any) -> dict[str, Any]:
    """The original's greedy continuation of :data:`PROMPT` through ``mlx-lm``."""
    return _continue(bundle.model, bundle.tokenizer)


def generate_stock(source: str | Path) -> dict[str, Any]:
    """The same continuation from a model stock ``mlx-lm`` loads itself.

    Not through MRound's loader: a checkpoint that only MRound could read would
    not be a checkpoint ``mlx-lm`` supports. The tokenizer is refused remote
    code, as MRound's loader refuses it, so that no prompt waits for an answer
    (MEMORY.md D-069).
    """
    import mlx.core as mx  # noqa: PLC0415
    from mlx_lm import load  # noqa: PLC0415

    model, tokenizer = load(str(source), tokenizer_config={"trust_remote_code": False})
    try:
        return _continue(model, tokenizer)
    finally:
        del model, tokenizer
        gc.collect()
        mx.clear_cache()


def probe(member: Member) -> dict[str, Any]:
    """Every step for one member, each recorded whatever it ends in."""
    import mlx.core as mx  # noqa: PLC0415

    from mround.pipeline.blocks import predicate_action  # noqa: PLC0415
    from mround.pipeline.loader import load_model, read_config  # noqa: PLC0415

    report: dict[str, Any] = {
        "family": member.family,
        "model": member.model,
        "architecture": member.architecture,
        "gated": member.gated,
        "deferred": member.deferred,
        "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    started = time.perf_counter()
    step = "configuration"
    bundle: Any = None
    try:
        facts = config_facts(read_config(member.model))
        report["config"] = facts
        if member.architecture not in (facts["model_type"], facts["text_model_type"]):
            report["architecture_mismatch"] = facts["model_type"]
        step = "load"
        bundle = load_model(member.model)
        report["revision"] = bundle.revision
        report["dtype"] = str(bundle.dtype).rsplit(".", 1)[-1]
        step = "refusals"
        acted = predicate_action(bundle.model)
        report["refusals"] = {
            "predicate": None if acted is None else f"{acted[0]}: {acted[1]!r}",
        }
        step = "blocks"
        report["blocks"] = probe_blocks(
            mx, bundle, facts["layers"], probe_seq_len(member, facts["context"])
        )
        step = "generation"
        report["generation"] = generate_original(bundle)
        step = "done"
    except Exception as exc:
        report["failed"] = {"step": step, "error": f"{type(exc).__name__}: {exc}"[:600]}
    finally:
        report["seconds"] = round(time.perf_counter() - started, 1)
        bundle = None
        gc.collect()
        mx.clear_cache()
    return report


def summary_line(report: dict[str, Any]) -> str:
    """One row of the table printed at the end."""
    family = f"{report['family']:<11}"
    deferred = "  (deferred)" if report.get("deferred") else ""
    failed = report.get("failed")
    if failed:
        return f"{family} FAILED at {failed['step']}: {failed['error'][:120]}{deferred}"
    blocks = report["blocks"]
    recording = blocks.get("recording", {})
    stops = [
        name
        for name, present in (
            ("predicate", report["refusals"].get("predicate")),
            ("recording", recording.get("refused")),
        )
        if present
    ]
    if recording.get("disagree"):
        stops.append(f"recording disagrees at {len(recording['disagree'])} blocks")
    differ = blocks["arguments_differ"]
    masks = "uniform" if not differ else f"{len(differ)} of {blocks['blocks'] - 1} differ"
    coverage = blocks["coverage_g64"]
    reached = coverage["total"] - coverage["blocked_count"]
    return (
        f"{family} {blocks['blocks']:>3} blocks  g64 {reached}/{coverage['total']}"
        f"  arguments {masks}  propagation {blocks['propagation_gap']:.1e}"
        f"  {'refused: ' + ', '.join(stops) if stops else 'quantize would run'}{deferred}"
    )


def run_probe(members: list[Member], reports: Path) -> int:
    """Probe each member, write its report, and print the table."""
    reports.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for member in members:
        print(f"\n{RULE}\n {member.family}: {member.model}\n{RULE}", flush=True)
        report = probe(member)
        target = reports / f"{member.family}.json"
        target.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        line = summary_line(report)
        print(f"  {line}\n  {report['seconds']} s; report in {target}", flush=True)
        if "generation" in report:
            print(f"  generated: {report['generation']['text'][:200]!r}", flush=True)
        lines.append(line)
    print(f"\n{RULE}\n support matrix probe, {len(members)} member(s)\n{RULE}")
    for line in lines:
        print(f" {line}")
    return 0


# ---------------------------------------------------------------------------
# The cells (MEMORY.md D-074).
# ---------------------------------------------------------------------------


def plan_cell(member: Member, *, budget: int | None = None) -> dict[str, Any]:
    """What a member's cell will run: its length, its pieces, and what is predicted.

    Read from the configuration alone, as ``quantize`` reads it before the
    load, and against ``quantize``'s own budget, 85 percent of this Mac's
    memory, unless one is given.

    Returns:
        ``seq_len`` and ``micro_batches``, the predicted peak and the budget in
        bytes, the predicted seconds of the tuning, and a ``note`` saying why
        the run is in pieces or why nothing was predicted; a number is
        ``None`` where the rules cannot read the configuration.
    """
    from mround import api  # noqa: PLC0415
    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.pipeline.loader import model_positions, read_config  # noqa: PLC0415
    from mround.planner.memory import RunShape  # noqa: PLC0415
    from mround.planner.timing import predict_run_time  # noqa: PLC0415
    from mround.schemes import QuantScheme, Symmetry  # noqa: PLC0415

    seq_len = probe_seq_len(member, model_positions(read_config(member.model)))
    tuning = _recipe(member, seq_len)
    plan: dict[str, Any] = {
        "seq_len": seq_len,
        "micro_batches": 1,
        "predicted_peak_bytes": None,
        "budget_bytes": None,
        "predicted_seconds": None,
        "note": None,
    }

    def predicted(recipe: Any) -> Any:
        return api.predict_memory(
            member.model,
            bits=BITS,
            group_size=GROUP_SIZE,
            tuning=recipe,
            memory_budget=budget,
        )

    try:
        check = predicted(tuning)
    except ArchitectureError as exc:
        plan["note"] = f"nothing predicted: {exc}"
        return plan
    if not check.fits and check.micro_batches is not None:
        whole = check.prediction.peak
        tuning = dataclasses.replace(tuning, micro_batches=check.micro_batches)
        check = predicted(tuning)
        plan["note"] = (
            f"in {tuning.micro_batches} pieces, since whole it is predicted at "
            f"{whole / 1e9:.1f} GB, over the budget of {(check.budget or 0) / 1e9:.1f} GB"
        )
    elif not check.fits:
        plan["note"] = "no number of pieces is predicted to fit, so quantize will refuse it"
    scheme = QuantScheme(
        bits=BITS,
        group_size=GROUP_SIZE,
        scale_init=api.default_scale_init(BITS, Symmetry.SYMMETRIC),
    )
    timing = predict_run_time(check.prediction.model, RunShape.of(scheme, tuning), tuning, BITS)
    plan.update(
        micro_batches=tuning.micro_batches,
        predicted_peak_bytes=check.prediction.peak,
        budget_bytes=check.budget,
        predicted_seconds=round(sum(timing.stages.values())),
    )
    return plan


def _release(mx: Any) -> None:
    """Hand back what the last model held before the next one loads."""
    gc.collect()
    mx.clear_cache()


def _disk(directory: Path) -> int:
    """Bytes of a checkpoint's weight files."""
    return sum(path.stat().st_size for path in directory.glob("*.safetensors"))


def _run_facts(run: dict[str, Any]) -> dict[str, Any]:
    """What a cell keeps of the run file ``quantize`` wrote beside its checkpoint."""
    result = run.get("result") or {}
    return {
        "seconds": result.get("total_seconds"),
        "peak_memory_bytes": result.get("peak_memory_bytes"),
        "bits_per_weight": result.get("bits_per_weight"),
        "blocks": result.get("blocks"),
        "reverted": result.get("reverted"),
        "mean_improvement": result.get("mean_improvement"),
        "own_arguments": result.get("own_arguments"),
        "skipped": len(result.get("skipped") or []),
        "scale_init": (run.get("scheme") or {}).get("scale_init"),
        "micro_batches": (run.get("tuning") or {}).get("micro_batches"),
        "calibration_hash": (run.get("calibration") or {}).get("content_hash"),
        "packing": (run.get("calibration") or {}).get("packing"),
        # What the run did with the tensors outside its blocks (D-080).
        "dense_remainder": run.get("dense_remainder"),
        # Made by a cell that stopped after it, and kept (run_cell).
        "kept": bool(run.get("kept")),
        # Its blocks an earlier cell's, the tensors outside them kept dense
        # afterwards, nothing tuned (keep_remainder_dense, D-080).
        "kept_remainder": run.get("kept_remainder") is not None,
    }


def score_three(
    model: str, rtn_dir: Path, mround_dir: Path, *, eval_tokens: int = EVAL_TOKENS
) -> dict[str, Any]:
    """The original, round-to-nearest and MRound, scored by one evaluator at float32.

    Each model at float32, as the rows set against round-to-nearest are
    scored (D-054): the original's own width against two checkpoints at
    theirs would put a difference of precision inside the comparison. The
    windows are the default recipe's 2,048 tokens or the model's positions
    where it has fewer, since MLX reads past a table of positions without a
    word (D-071).
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.eval.perplexity import evaluate_perplexity  # noqa: PLC0415
    from mround.pipeline.loader import load_model, model_positions  # noqa: PLC0415

    scores: dict[str, float] = {}
    seconds: dict[str, float] = {}
    evaluation: dict[str, Any] = {}
    for label, source in (
        ("original", model),
        ("rtn", str(rtn_dir)),
        ("quantized", str(mround_dir)),
    ):
        clock = time.perf_counter()
        bundle = load_model(source, dtype="float32", allow_quantized=True)
        positions = model_positions(bundle.config)
        window = EVAL_SEQ_LEN if positions is None else min(EVAL_SEQ_LEN, positions)
        measured = evaluate_perplexity(
            bundle.model,
            bundle.tokenizer,
            dataset=EVAL_DATASET,
            seq_len=window,
            max_tokens=eval_tokens,
        )
        del bundle
        _release(mx)
        scores[label] = measured.perplexity
        seconds[label] = round(time.perf_counter() - clock, 1)
        evaluation = {
            "dataset": measured.dataset,
            "tokens": measured.n_tokens,
            "requested_tokens": eval_tokens,
            "seq_len": measured.seq_len,
            "stride": measured.stride,
            "dtype": "float32",
        }
        print(f"  {label:>9}  {measured.describe()}", flush=True)
    return {"scores": scores, "seconds": seconds, "evaluation": evaluation}


def _against(value: float, other: float) -> str:
    """``value`` against ``other`` as a signed percentage, or a question mark."""
    if math.isfinite(value) and math.isfinite(other) and other:
        return f"{value / other - 1:+.2%}"
    return "?"


def _cell_notes(
    member: Member, run: dict[str, Any], scores: dict[str, float], mlx_lm: str | None
) -> str:
    """What a ``support`` row's fields cannot say, in its own words."""
    scheme = run.get("scheme") or {}
    recipe = run.get("tuning") or {}
    pieces = recipe.get("micro_batches") or 1
    start = {"observed_range": "the observed range", "searched": "searched scales"}.get(
        str(scheme.get("scale_init")), str(scheme.get("scale_init"))
    )
    unfinite = sorted(label for label, value in scores.items() if not math.isfinite(value))
    symmetry = "symmetric" if scheme.get("symmetry") == "sym" else "asymmetric"
    changed = {
        "outliers": (
            ", with the outlier suppressed loss on, which quantize applies below 4 bits only, "
            "its largest thousandth of errors left out (variant outliers, D-076)"
        ),
        "staggered": (
            ", with every other calibration sequence started a seeded 1 to 64 tokens into "
            "its document without the beginning of sequence token (variant staggered, D-079)"
        ),
    }.get(str(member.variant), "")
    derived = (
        "; its blocks those an earlier run of the same recipe tuned with the remainder "
        "rounded, the remainder kept dense afterwards by keep_remainder_dense, nothing "
        "tuned again (D-080)"
        if run.get("kept_remainder") is not None
        else ""
    )
    return (
        f"A1's support matrix under D-067 and D-074: {member.base} ({member.architecture}), "
        f"quantized by quantize's own defaults{changed}, {scheme.get('bits')} bits, group size "
        f"{scheme.get('group_size')}, {symmetry}, from {start}, the remainder "
        f"{'left dense' if run.get('dense_remainder') else 'rounded too'}, "
        f"{recipe.get('n_samples')} sequences of {recipe.get('seq_len')} tokens and "
        f"{recipe.get('iters')} steps"
        + (
            f", each step's batch in {pieces} pieces since whole it was predicted past the budget"
            if pieces > 1
            else ""
        )
        + derived
        + "; round-to-nearest at the same scheme and coverage, nothing learned. MRound against "
        f"round-to-nearest {_against(scores['quantized'], scores['rtn'])} on perplexity; against "
        f"the original MRound {_against(scores['quantized'], scores['original'])} and "
        f"round-to-nearest {_against(scores['rtn'], scores['original'])}. Both generations by "
        f"stock mlx-lm {mlx_lm}, each loading its model itself, in full under "
        "evaluation.generation; no bar is stated."
        + (f" Not finite, so stored as None: {', '.join(unfinite)}." if unfinite else "")
    )


def cell_record(
    member: Member,
    report: dict[str, Any],
    run: dict[str, Any],
    *,
    disk: dict[str, int],
    environment: dict[str, Any] | None,
) -> Any:
    """The ``support`` row of a cell whose every step has ended (D-074).

    Args:
        member: The member.
        report: The cell's report so far: its plan, round-to-nearest, the
            three perplexities and the two generations.
        run: The run file ``quantize`` wrote beside MRound's checkpoint.
        disk: Bytes on disk of the checkpoints, keyed ``quantized`` and ``rtn``.
        environment: Where the row is written, with the snapshot read.

    Returns:
        The :class:`~mround.eval.results.RunRecord`, its perplexities keyed
        ``original``, ``rtn`` and ``quantized``, one that was not finite stored
        as ``None``, which JSON can hold, and named in the notes.
    """
    import platform  # noqa: PLC0415

    from mround.eval.results import RunRecord  # noqa: PLC0415

    scheme = run.get("scheme") or {}
    recipe = run.get("tuning") or {}
    calibration = run.get("calibration") or {}
    result = run.get("result") or {}
    plan = report["plan"]
    scored = report["perplexity"]
    scores = scored["scores"]
    generation = report["generation"]
    # JSON holds no number that is not finite, so such a one is None here.
    perplexity: dict[str, Any] = {
        label: value if math.isfinite(value) else None for label, value in scores.items()
    }
    return RunRecord(
        kind="support",
        model=member.model,
        scheme={
            "bits": scheme.get("bits"),
            "group_size": scheme.get("group_size"),
            "symmetry": scheme.get("symmetry"),
            "scale_init": scheme.get("scale_init"),
            "dense_remainder": run.get("dense_remainder"),
        },
        tuning={
            key: recipe.get(key)
            for key in ("iters", "n_samples", "seq_len", "batch_size", "micro_batches")
        }
        | (
            {}
            if recipe.get("suppress_outliers") is None
            else {"suppress_outliers": recipe["suppress_outliers"]}
        ),
        calibration={
            "source": calibration.get("source"),
            "packing": calibration.get("packing"),
            "seed": calibration.get("seed"),
            "content_hash": calibration.get("content_hash"),
        },
        evaluation={
            **scored["evaluation"],
            "family": member.base,
            "architecture": member.architecture,
            **({} if member.variant is None else {"variant": member.variant}),
            "generation": {
                "prompt": PROMPT,
                "max_tokens": GENERATED_TOKENS,
                "original": {key: generation["original"][key] for key in ("text", "chat_template")},
                "quantized": {
                    key: generation["quantized"][key] for key in ("text", "chat_template")
                },
            },
        },
        perplexity=perplexity,
        storage={
            "disk_bytes": disk["quantized"],
            "bits_per_weight": result.get("bits_per_weight"),
            "rtn_disk_bytes": disk["rtn"],
            "rtn_bits_per_weight": report["rtn"]["bits_per_weight"],
        },
        cost={
            "scoring_host": f"{platform.system()} {platform.machine()}",
            "mround_seconds": result.get("total_seconds"),
            "predicted_seconds": plan.get("predicted_seconds"),
            "rtn_seconds": report["rtn"]["seconds"],
            "seconds": scored["seconds"],
        },
        environment=environment,
        memory={
            "mround_peak_bytes": result.get("peak_memory_bytes"),
            "mround_predicted_peak_bytes": plan.get("predicted_peak_bytes"),
            "rtn_peak_bytes": report["rtn"]["peak_memory_bytes"],
        },
        notes=_cell_notes(member, run, scores, (environment or {}).get("mlx_lm")),
    )


def _finished(
    run_file: Path, member: Member, recipe: Any, *, dense: bool = DENSE_REMAINDER
) -> bool:
    """Whether a run record on disk is this cell's: model, snapshot, scheme, recipe.

    ``quantize`` writes the record after the checkpoint, so one that exists
    belongs to a finished checkpoint; whether it is this cell's is what the
    record says of the run that made it, the packing of its calibration and
    what it did with the tensors outside its blocks included. ``dense`` is
    the cell's, today's default unless asked of an older one (D-080).
    """
    from mround.pipeline.loader import source_directory  # noqa: PLC0415

    if not run_file.is_file():
        return False
    run = json.loads(run_file.read_text(encoding="utf-8"))
    scheme = run.get("scheme") or {}
    tuned = run.get("tuning") or {}
    calibration = run.get("calibration") or {}
    snapshot = source_directory(member.model)
    revision = (
        snapshot.name if snapshot is not None and snapshot.parent.name == "snapshots" else None
    )
    return (
        run.get("model") == member.model
        and run.get("model_revision") == revision
        and (scheme.get("bits"), scheme.get("group_size")) == (BITS, GROUP_SIZE)
        and run.get("dense_remainder") is dense
        and not run.get("mixed")
        and calibration.get("packing", BASE_PACKING) == _packing(member)
        and tuned == dataclasses.asdict(recipe)
    )


def _derivable(run_file: Path, member: Member, recipe: Any) -> bool:
    """Whether a checkpoint is this cell's but for its remainder, rounded where it is kept.

    Then the cell keeps its blocks and writes the checkpoint again with the
    tensors outside them dense, tuning nothing (:func:`_tune`, D-080).
    """
    return DENSE_REMAINDER and _finished(run_file, member, recipe, dense=False)


def _tune(member: Member, recipe: Any, directory: Path, *, fresh: bool) -> dict[str, Any]:
    """MRound's checkpoint at ``recipe``, made or kept, and its run record.

    Kept when a cell that stopped after it left it finished (:func:`_finished`)
    and ``fresh`` is off; written again with the tensors outside its blocks
    kept dense when it is this cell's but for those (:func:`_derivable`),
    nothing tuned (D-080); otherwise the cell's directory is cleared and the
    checkpoint made.

    The checkpoint written again goes beside the one it is read from, which
    is removed only once the new one is whole, so that a cell stopped on the
    way loses neither: at the next start the new one is taken up if it is all
    that is left (:func:`_take_up`).
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround import api  # noqa: PLC0415

    target = directory / "mround"
    _take_up(member, recipe, directory)
    run_file = target / "mround_run.json"
    kept = not fresh and _finished(run_file, member, recipe)
    derived = not fresh and not kept and _derivable(run_file, member, recipe)
    if kept:
        print(f"  {run_file} is this cell's, finished: kept, not tuned again", flush=True)
    elif derived:
        print(
            f"  {run_file} is this cell's but for its remainder: kept dense, nothing tuned",
            flush=True,
        )
        pending = directory / KEPT_DENSE
        if pending.exists():
            shutil.rmtree(pending)
        written = api.keep_remainder_dense(target, output_dir=pending, model=member.model)
        print(f"  {written.describe()}", flush=True)
        del written
        shutil.rmtree(target)
        pending.rename(target)
        _release(mx)
    else:
        if directory.exists():
            shutil.rmtree(directory)
        result = api.quantize(
            member.model,
            output_dir=target,
            bits=BITS,
            group_size=GROUP_SIZE,
            tuning=recipe,
            packing=_packing(member),
            dense_remainder=DENSE_REMAINDER,
        )
        run_file = result.config_path
        del result
        _release(mx)
    run: dict[str, Any] = json.loads(run_file.read_text(encoding="utf-8"))
    run["kept"] = kept
    return run


# Where a cell writes its checkpoint again with the remainder dense, beside the
# one it reads, until the new one is whole.
KEPT_DENSE = "mround.dense"


def _take_up(member: Member, recipe: Any, directory: Path) -> None:
    """Put a checkpoint written again in its place, when a stopped cell left it alone.

    Only a whole one, which its run record says is this cell's, and only
    where the checkpoint it was read from is already gone.
    """
    pending, target = directory / KEPT_DENSE, directory / "mround"
    if not target.exists() and _finished(pending / "mround_run.json", member, recipe):
        pending.rename(target)


def _round(member: Member, rtn_dir: Path, *, dense: bool = DENSE_REMAINDER) -> dict[str, Any]:
    """Round-to-nearest at the cell's scheme and coverage, built afresh, and what it cost.

    ``dense`` keeps the tensors outside the blocks at the model's own
    precision, as MRound's checkpoint of the cell does or does not.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround import api  # noqa: PLC0415
    from mround.pipeline.device import peak_memory, reset_peak_memory  # noqa: PLC0415

    if rtn_dir.exists():
        shutil.rmtree(rtn_dir)
    reset_peak_memory()
    clock = time.perf_counter()
    baseline = api.quantize_round_to_nearest(
        member.model,
        output_dir=rtn_dir,
        bits=BITS,
        group_size=GROUP_SIZE,
        dense_remainder=dense,
    )
    built = {
        "seconds": round(time.perf_counter() - clock, 1),
        "peak_memory_bytes": peak_memory(),
        "bits_per_weight": baseline.bits_per_weight,
        "quantized": len(baseline.quantized),
        "skipped": len(baseline.skipped),
    }
    del baseline
    _release(mx)
    return built


def _rows(ledger: Path) -> int:
    """How many rows the ledger holds, which is the number of the last."""
    return sum(1 for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip())


def run_cell(
    member: Member,
    plan: dict[str, Any],
    *,
    outputs: Path = OUTPUTS,
    ledger: Path = LEDGER,
    environments: Path = ENVIRONMENTS,
    tuning: Any = None,
    eval_tokens: int = EVAL_TOKENS,
    fresh: bool = False,
) -> dict[str, Any]:
    """Every step of one member's cell, each recorded whatever it ends in.

    A cell that stopped after its tuning, at a later step, keeps what the
    tuning made: a checkpoint whose run record says it is this cell's, the
    same model, snapshot, scheme and recipe, is finished, since ``quantize``
    writes that record last, and it is set against a round-to-nearest built
    again. Anything else in the cell's directory is cleared and the cell
    starts over.

    Args:
        member: The member.
        plan: Its :func:`plan_cell`.
        outputs: Where its two checkpoints go, under its family's name.
        ledger: The ledger its row is appended to.
        environments: Where the row's package manifest goes.
        tuning: The recipe, ``None`` for the default one at the plan's length
            and pieces. Anything else is for trying the steps on a small
            budget, and the row says what it ran.
        eval_tokens: Tokens each of the three is scored on.
        fresh: Tune again even where a finished checkpoint of this cell's is
            on disk, as ``--again`` asks.

    Returns:
        The report, ``done`` once every step has ended and the row is written,
        or ``failed`` naming the step that did not.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.eval.results import append_record, capture_environment  # noqa: PLC0415

    report: dict[str, Any] = {
        "family": member.family,
        "model": member.model,
        "architecture": member.architecture,
        "gated": member.gated,
        "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
        "plan": plan,
    }
    if member.variant is not None:
        report["variant"] = member.variant
    started = time.perf_counter()
    directory = outputs / member.family
    mround_dir, rtn_dir = directory / "mround", directory / "rtn"
    step = "quantize"
    try:
        recipe = tuning or _recipe(member, plan["seq_len"], plan["micro_batches"])
        run = _tune(member, recipe, directory, fresh=fresh)
        report["revision"] = run.get("model_revision")
        report["quantize"] = _run_facts(run)

        step = "rtn"
        report["rtn"] = _round(member, rtn_dir, dense=bool(run.get("dense_remainder")))

        step = "perplexity"
        report["perplexity"] = score_three(
            member.model, rtn_dir, mround_dir, eval_tokens=eval_tokens
        )

        step = "generation"
        report["generation"] = {
            "original": generate_stock(member.model),
            "quantized": generate_stock(mround_dir),
        }

        step = "ledger"
        environment = capture_environment(directory=environments)
        environment["model_revision"] = report["revision"]
        record = cell_record(
            member,
            report,
            run,
            disk={"quantized": _disk(mround_dir), "rtn": _disk(rtn_dir)},
            environment=environment,
        )
        append_record(record, ledger)
        report["ledger_row"] = _rows(ledger)
        report["done"] = True
    except Exception as exc:
        report["failed"] = {"step": step, "error": f"{type(exc).__name__}: {exc}"[:600]}
    finally:
        report["seconds"] = round(time.perf_counter() - started, 1)
        _release(mx)
    return report


def plan_line(member: Member, plan: dict[str, Any]) -> str:
    """One line of the plan the queue prints before it starts."""
    seconds = plan.get("predicted_seconds")
    peak = plan.get("predicted_peak_bytes")
    when = "time not predicted" if seconds is None else f"{seconds / 3600:5.2f} h"
    memory = "memory not predicted" if peak is None else f"peak {peak / 1e9:4.1f} GB"
    note = f"  ({plan['note']})" if plan.get("note") else ""
    return f"{member.family:<11} {plan.get('seq_len', '?')!s:>5} tokens  {memory}  {when}{note}"


def cell_line(report: dict[str, Any]) -> str:
    """One row of the table the cells end with."""
    family = f"{report['family']:<11}"
    failed = report.get("failed")
    if failed:
        return f"{family} FAILED at {failed['step']}: {failed['error'][:120]}"
    if not report.get("done"):
        return f"{family} not run"
    scores = report["perplexity"]["scores"]
    run = report["quantize"]
    pieces = run.get("micro_batches") or 1
    return (
        f"{family} perplexity {scores['original']:.3f} original, {scores['rtn']:.3f} rtn, "
        f"{scores['quantized']:.3f} mround ({_against(scores['quantized'], scores['rtn'])} "
        f"against rtn)  {run['bits_per_weight']:.2f} bits  {run['seconds'] / 3600:.2f} h"
        + (f" in {pieces} pieces" if pieces > 1 else "")
        + f"  row {report['ledger_row']}"
        # The hours are the tuning's that made its blocks, earlier (D-080).
        + ("  (remainder kept dense, nothing tuned)" if run.get("kept_remainder") else "")
    )


def _done(target: Path) -> bool:
    """Whether a cell's report says every step of it ended, at today's remainder.

    A report from before 2026-12-03 says nothing of the remainder, which every
    cell then rounded; one whose remainder is not the default's is not done
    at the default, and the queue runs it again (D-080).
    """
    if not target.is_file():
        return False
    report = json.loads(target.read_text(encoding="utf-8"))
    return bool(report.get("done")) and _kept_dense(report) is DENSE_REMAINDER


def _kept_dense(report: dict[str, Any]) -> bool:
    """Whether a cell's report says its checkpoints kept the remainder dense."""
    return bool((report.get("quantize") or {}).get("dense_remainder", False))


def _report(target: Path, member: Member) -> dict[str, Any]:
    """A cell's report, or the little a cell that never ran has."""
    if target.is_file():
        report: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        return report
    return {"family": member.family, "model": member.model}


def run_cell_stage(members: list[Member], cells: Path, *, again: bool = False) -> int:
    """Run the named members' cells in this process, one after another."""
    cells.mkdir(parents=True, exist_ok=True)
    failed = 0
    for member in members:
        target = cells / f"{member.family}.json"
        if _done(target) and not again:
            row = _report(target, member).get("ledger_row")
            print(f"  {member.family}: done, row {row}; --again runs it again", flush=True)
            continue
        previous = _report(target, member)
        try:
            plan = plan_cell(member)
        except Exception as exc:
            report: dict[str, Any] = {
                "family": member.family,
                "model": member.model,
                "failed": {"step": "plan", "error": f"{type(exc).__name__}: {exc}"[:600]},
            }
        else:
            print(f"  {plan_line(member, plan)}", flush=True)
            report = run_cell(member, plan, fresh=again)
        if previous.get("done"):
            # The report this one replaces stays in the ledger as its row.
            report["replaces"] = {
                "ledger_row": previous.get("ledger_row"),
                "dense_remainder": _kept_dense(previous),
            }
        target.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(
            f"\n  {cell_line(report)}\n  {report.get('seconds')} s; report in {target}", flush=True
        )
        for arm, generated in (report.get("generation") or {}).items():
            print(f"  {arm:>9}: {generated['text'][:200]!r}", flush=True)
        failed += not report.get("done")
    return 1 if failed else 0


def _derivable_cell(member: Member, plan: dict[str, Any], outputs: Path | None = None) -> bool:
    """Whether a member's cell will write its checkpoint again rather than tune it.

    Asked where the cell's own process will look, :data:`OUTPUTS` unless given.
    """
    if "seq_len" not in plan:
        return False
    recipe = _recipe(member, plan["seq_len"], plan.get("micro_batches") or 1)
    directory = (OUTPUTS if outputs is None else outputs) / member.family
    return _derivable(directory / "mround" / "mround_run.json", member, recipe)


def run_cells(members: list[Member], cells: Path, *, again: bool = False) -> int:
    """Plan every member, then run each cell in a process of its own, shortest first.

    A process each, so that a member that fails, or exhausts the memory and
    takes its process with it, leaves the others to run, and each starts with
    all of the memory. A cell that tunes nothing, its checkpoint written again
    with the remainder dense (D-080), takes minutes and goes before any that
    tunes; the rest go by the time their tuning is predicted to take.
    """
    cells.mkdir(parents=True, exist_ok=True)
    print(f"{RULE}\n A1's cells: {len(members)} member(s), planned\n{RULE}", flush=True)
    planned: list[tuple[Member, dict[str, Any]]] = []
    for member in members:
        try:
            plan = plan_cell(member)
        except Exception as exc:
            # The cell itself fails at its plan, and says so in its report.
            plan = {"note": f"not planned: {type(exc).__name__}: {exc}"[:300]}
        planned.append((member, plan))
    derived = {
        member.family: not again
        and not _done(cells / f"{member.family}.json")
        and _derivable_cell(member, plan)
        for member, plan in planned
    }
    order = sorted(
        planned,
        key=lambda pair: (
            not derived[pair[0].family],
            pair[1].get("predicted_seconds") or 0,
        ),
    )
    waiting = 0
    for member, plan in order:
        done = _done(cells / f"{member.family}.json") and not again
        kept = derived[member.family]
        waiting += 0 if done or kept else plan.get("predicted_seconds") or 0
        state = "  (done)" if done else "  (remainder kept dense, nothing tuned)" if kept else ""
        print(f" {plan_line(member, plan)}{state}", flush=True)
    print(f" {waiting / 3600:.1f} h of tuning predicted for the cells to run, scoring aside")
    for member, _ in order:
        if _done(cells / f"{member.family}.json") and not again:
            continue
        print(f"\n{RULE}\n cell {member.family}: {member.model}\n{RULE}", flush=True)
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--stage",
            "cell",
            "--family",
            member.base,
            *(["--variant", member.variant] if member.variant else []),
            "--cells",
            str(cells),
            *(["--again"] if again else []),
        ]
        subprocess.run(command, check=False, cwd=REPO_ROOT)
    print(f"\n{RULE}\n A1's cells, {len(order)} member(s)\n{RULE}")
    for member, _ in order:
        print(f" {cell_line(_report(cells / f'{member.family}.json', member))}")
    return 0 if all(_done(cells / f"{member.family}.json") for member, _ in order) else 1


# ---------------------------------------------------------------------------
# The diagnosis of a cell that ran (MEMORY.md D-076, D-078).
# ---------------------------------------------------------------------------

DIAGNOSES = REPO_ROOT / "benchmarks" / "support" / "diagnose"
# The views a diagnosis takes after the three, which it always scores first, in
# the order it takes them: a report holds what each view found under its own
# keys, so a view can be taken again without the others (D-078).
VIEWS = ("remainder", "bos", "prefix", "local")
# Fewer tokens than a cell is scored on: the diagnosis scores the checkpoints
# once per block, and what it compares is one arm against another on the same
# tokens, not a figure to quote.
DIAGNOSE_TOKENS = 16384
# Where in a window a scored token sits: the first target, then spans four
# times as long each.
POSITION_SPANS = ((0, 1), (1, 4), (4, 16), (16, 64), (64, 256), (256, 1024), (1024, 4096))
# Widths the remainder is rounded at besides the cell's own (D-078): what a run
# could give the tensors outside its blocks instead of the blocks' width.
REMAINDER_WIDTHS = (6, 8)
# What the view calls a remainder at the model's own precision.
KEPT = "kept"
# Rows of a table rounded at once: a 200,000 row embedding never stands whole
# in float32 beside its codes.
ROUNDED_ROWS = 8192


def _window_scores(
    models: dict[str, Any], ids: list[int], window: int, *, prefix: int | None = None
) -> dict[str, Any]:
    """Every arm's loss at every token, and its divergence from the original.

    The windows are the evaluator's, full ones only, so that a position in a
    window is the same position in every window. The divergence is the mean
    over tokens of the original's next token distribution against the arm's,
    in nats: how far an arm moved from what the original predicts, which does
    not depend on whether the text is one the original predicts well.

    With ``prefix`` every window begins with that token and holds one token of
    the text fewer, as a calibration sequence begins with the tokenizer's own
    beginning of sequence: the windows' targets are then the text's tokens
    only, the first of each predicted from the prefix alone.

    Returns:
        ``nll``, per arm, an array of windows by targets; ``kl``, per arm but
        the original, the mean divergence.
    """
    import mlx.core as mx  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from mlx import nn as nn_  # noqa: PLC0415

    nll: dict[str, list[Any]] = {name: [] for name in models}
    # Divergences only where the original is among the models, scored first.
    kl: dict[str, float] = (
        {name: 0.0 for name in models if name != "original"} if "original" in models else {}
    )
    count = 0
    step = window if prefix is None else window - 1
    for start in range(0, len(ids) - step + 1, step):
        text = ids[start : start + step]
        tokens = mx.array(text if prefix is None else [prefix, *text])[None]
        reference = None
        for name, model in models.items():
            logits = model(tokens[:, :-1]).astype(mx.float32)
            losses = nn_.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")[0]
            mx.eval(losses)
            if name in kl and reference is not None:
                kl[name] += _divergence(mx, reference, logits)
            elif name == "original" and kl:
                reference = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                mx.eval(reference)
            nll[name].append(np.array(losses))
            del logits
        count += window - 1
        del reference
        _release(mx)
    return {
        "nll": {name: np.stack(rows) for name, rows in nll.items()},
        "kl": {name: total / count for name, total in kl.items()},
    }


def _divergence(mx: Any, reference: Any, logits: Any, *, span: int = 256) -> float:
    """The summed divergence of ``logits`` from the reference log probabilities.

    A span of positions at a time, each evaluated before the next: a window's
    log probabilities over a vocabulary of 200,000 are 1.6 GB at float32, and
    three of them at once beside three models is more than a 32 GB Mac holds.
    """
    total = 0.0
    for start in range(0, logits.shape[1], span):
        part = logits[:, start : start + span]
        expected = reference[:, start : start + span]
        produced = part - mx.logsumexp(part, axis=-1, keepdims=True)
        piece = mx.sum(mx.exp(expected) * (expected - produced))
        mx.eval(piece)
        total += float(piece)
    return total


def _perplexity(nlls: Any) -> float:
    return float(math.exp(float(nlls.mean())))


def _windows(nlls: Any) -> list[float]:
    """Each window's perplexity, in the order the text runs."""
    return [float(math.exp(float(row.mean()))) for row in nlls]


def _spans(nlls: Any) -> dict[str, float]:
    """Mean loss over each span of positions in a window."""
    targets = nlls.shape[1]
    spans: dict[str, float] = {}
    for low, high in POSITION_SPANS:
        if low >= targets:
            break
        spans[f"{low}-{min(high, targets) - 1}"] = float(nlls[:, low:high].mean())
    return spans


def _modules(model: Any, names: list[str]) -> dict[str, Any]:
    found = dict(model.named_modules())
    return {name: found[name] for name in names}


def _place(model: Any, modules: dict[str, Any]) -> None:
    """Put modules into ``model`` by name: whole blocks, or a remainder's tensors."""
    from mlx.utils import tree_unflatten  # noqa: PLC0415

    model.update_modules(tree_unflatten(list(modules.items())))


def _remainder_paths(model: Any, blocks: list[Any]) -> list[str]:
    """What a run rounds after its block loop: every module it can, but the tuned ones.

    The run's own set (``mround.api._finish_checkpoint``): every linear layer
    and embedding whose rows divide into the cell's groups, less the linear
    layers the block loop tunes; on the models of the matrix, the embeddings,
    an untied output head and GPT-2's table of positions. One that does not
    divide stayed dense in both arms and stays out of this.
    """
    from mround.pipeline.blocks import (  # noqa: PLC0415
        iter_quantizable_linears,
        iter_quantizable_modules,
    )

    tuned = {
        f"{block.name}.{name}"
        for block in blocks
        for name, _ in iter_quantizable_linears(block.module)
    }
    return [
        path
        for path, _, eligible in iter_quantizable_modules(model, group_size=GROUP_SIZE)
        if eligible and path not in tuned
    ]


def _stored_dtype(directory: Path) -> Any:
    """The floating dtype a checkpoint stores its scales in, from a file's header.

    A model is diagnosed at float32 whatever it stores, so its own dtype is
    read where the checkpoint keeps it: the header of a safetensors file, eight
    bytes of length and then JSON, read without loading a tensor.

    Raises:
        ValueError: If no file in ``directory`` holds a quantized tensor.
    """
    import mlx.core as mx  # noqa: PLC0415

    dtypes = {"BF16": mx.bfloat16, "F16": mx.float16, "F32": mx.float32}
    for path in sorted(directory.glob("*.safetensors")):
        with path.open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(size))
        for name, entry in header.items():
            if name.endswith(".scales"):
                return dtypes[entry["dtype"]]
    msg = f"{directory} holds no quantized tensor"
    raise ValueError(msg)


def _rounded(module: Any, width: int, dtype: Any, *, rows: int = ROUNDED_ROWS) -> Any:
    """``module`` rounded to nearest at ``width``, as a checkpoint would hold it.

    MRound's own rounding, at the cell's scheme but for its width (symmetric,
    the cell's group size, from the observed range), and the export's own
    packing, with scales and biases at the checkpoint's ``dtype``; then widened
    to float32, as every arm is loaded for its diagnosis. A run given that
    width for its remainder writes these same tensors. Its rows a few thousand
    at a time, which is exact: every group lies within one row.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.core.quantizer import quantize_codes  # noqa: PLC0415
    from mround.formats.mlx_export import (  # noqa: PLC0415
        QuantizedLayer,
        _tensors_for_layer,
        narrow_codes,
    )
    from mround.schemes import QuantScheme  # noqa: PLC0415

    scheme = QuantScheme(bits=width, group_size=GROUP_SIZE)
    pieces: dict[str, list[Any]] = {"weight": [], "scales": [], "biases": []}
    for start in range(0, module.weight.shape[0], rows):
        part = module.weight[start : start + rows].astype(mx.float32)
        codes, scale, zero_point = quantize_codes(part, None, scheme)
        layer = QuantizedLayer(narrow_codes(codes, scheme), scale, zero_point, scheme)
        tensors = _tensors_for_layer("rows", layer, dtype)
        mx.eval(tensors)
        for name, held in pieces.items():
            held.append(tensors[f"rows.{name}"])
    # MLX's own quantized module for the layer, its arrays replaced before
    # anything evaluates the ones it was built with.
    rounded = module.to_quantized(group_size=GROUP_SIZE, bits=width)
    rounded.weight = mx.concatenate(pieces["weight"])
    rounded.scales = mx.concatenate(pieces["scales"]).astype(mx.float32)
    rounded.biases = mx.concatenate(pieces["biases"]).astype(mx.float32)
    mx.eval(rounded.parameters())
    return rounded


def _stored_bits(model: Any, dtype_bits: int) -> float:
    """Bits per weight a checkpoint of ``model`` as it stands would store.

    MRound's own accounting (``mround.api._storage``): each quantized module's
    codes at its width and a scale and a bias per group at the checkpoint's
    dtype, every other parameter at that dtype, over all the weights.
    """
    from mlx.utils import tree_flatten  # noqa: PLC0415

    code_bits = groups = quantized = 0
    held: set[str] = set()
    for path, module in model.named_modules():
        if not path or not hasattr(module, "bits") or "scales" not in module:
            continue
        count = int(module["scales"].size) * int(module.group_size)
        code_bits += count * int(module.bits)
        groups += int(module["scales"].size)
        quantized += count
        held.update(f"{path}.{name}" for name in ("weight", "scales", "biases"))
    dense = sum(
        int(array.size) for name, array in tree_flatten(model.parameters()) if name not in held
    )
    return (code_bits + 2 * groups * dtype_bits + dense * dtype_bits) / (quantized + dense)


def _dtype_bits(dtype: Any) -> int:
    """Bits a stored floating dtype takes, as MRound's accounting counts them."""
    import mlx.core as mx  # noqa: PLC0415

    return 16 if dtype in {mx.float16, mx.bfloat16} else 32


def _made_remainder(arms: dict[str, Any], paths: list[str]) -> str:
    """What both arms' checkpoints did with the remainder: its width, or :data:`KEPT`.

    Read from the modules themselves: a rounded one is MLX's quantized form,
    which carries its width. A cell's two checkpoints cover the same tensors
    (:func:`_round`), and two that do not are refused, since the view would
    compare unlike arms.

    Raises:
        ValueError: If the arms, or a remainder's modules, disagree.
    """
    made = set()
    for model in arms.values():
        widths = {getattr(module, "bits", None) for module in _modules(model, paths).values()}
        if len(widths) != 1:
            msg = f"a remainder of modules at {sorted(map(str, widths))} has no one width"
            raise ValueError(msg)
        width = widths.pop()
        made.add(KEPT if width is None else str(width))
    if len(made) != 1:
        msg = f"the two checkpoints' remainders differ: {sorted(made)}"
        raise ValueError(msg)
    return made.pop()


def _remainder_view(
    models: dict[str, Any],
    blocks: list[Any],
    ids: list[int],
    window: int,
    dtype: Any,
    three: dict[str, Any],
) -> dict[str, Any]:
    """Both arms with their remainder rounded at other widths, and kept.

    The modules a run rounds after its block loop (:func:`_remainder_paths`)
    are replaced in both arms at once, by the original's own rounded to
    nearest at the cell's width and each of :data:`REMAINDER_WIDTHS`
    (:func:`_rounded`), and then by the original's own as they are; each time
    both arms are scored against the original, which is left as it is, and
    each arm's own modules go back at the end, whatever happens. Beside each,
    the bits per weight MRound's checkpoint would store with it. What the
    checkpoints themselves hold (:func:`_made_remainder`) is not scored again
    but taken from the three's view: the cell's width for a cell run before
    2026-12-03, kept for one after (D-080).

    Args:
        models: The original, the reference of every divergence, then the two
            checkpoints, ``rtn`` and ``quantized``.
        blocks: The original's blocks, as :func:`discover_blocks` finds them.
        ids: The tokens to score.
        window: Tokens a window.
        dtype: The checkpoints' stored dtype (:func:`_stored_dtype`).
        three: The three's view: ``perplexity`` and ``kl`` of the arms as made.

    Returns:
        The modules replaced, their weights, the dtype's bits, what the
        checkpoints hold (``made``), and per width (the cell's, ``"6"``,
        ``"8"``, ``"kept"``, the one made first) the bits per weight, each
        arm's perplexity and each arm's divergence.
    """
    import mlx.core as mx  # noqa: PLC0415

    original = models["original"]
    arms = {arm: model for arm, model in models.items() if arm != "original"}
    paths = _remainder_paths(original, blocks)
    made = _made_remainder(arms, paths)
    own = {arm: _modules(model, paths) for arm, model in arms.items()}
    found = _modules(original, paths)
    dtype_bits = _dtype_bits(dtype)
    widths: dict[str, dict[str, Any]] = {
        made: {
            "bits_per_weight": _stored_bits(arms["quantized"], dtype_bits),
            "perplexity": {arm: three["perplexity"][arm] for arm in arms},
            "kl": three["kl"],
        }
    }
    others = [(str(width), width) for width in (BITS, *REMAINDER_WIDTHS)] + [(KEPT, None)]
    try:
        for name, width in [(name, width) for name, width in others if name != made]:
            modules = (
                found
                if width is None
                else {path: _rounded(module, width, dtype) for path, module in found.items()}
            )
            for model in arms.values():
                _place(model, modules)
            scored = _window_scores(models, ids, window)
            widths[name] = {
                "bits_per_weight": _stored_bits(arms["quantized"], dtype_bits),
                "perplexity": {arm: _perplexity(scored["nll"][arm]) for arm in arms},
                "kl": scored["kl"],
            }
            del modules, scored
            _release(mx)
    finally:
        for arm, model in arms.items():
            _place(model, own[arm])
    return {
        "modules": paths,
        "weights": sum(int(module.weight.size) for module in found.values()),
        "dtype_bits": dtype_bits,
        "made": made,
        "widths": widths,
    }


def _bos_view(
    models: dict[str, Any], ids: list[int], window: int, tokenizer: Any
) -> dict[str, Any] | None:
    """The three again, every window begun with the beginning of sequence.

    Only for a tokenizer that begins every text it encodes with one, which
    every calibration sequence then begins with; the evaluator's windows after
    the first begin wherever the text is. ``None`` for any other.
    """
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None or not ids or ids[0] != bos:
        return None
    begun = _window_scores(models, ids[1:], window, prefix=bos)
    return {
        "token": bos,
        "perplexity": {arm: _perplexity(nll) for arm, nll in begun["nll"].items()},
        "kl": begun["kl"],
        "windows": {arm: _windows(nll) for arm, nll in begun["nll"].items()},
    }


def _local_errors(
    model: Any, blocks: list[Any], arms: dict[str, dict[str, Any]], batch: Any
) -> list[dict[str, Any]]:
    """Each arm's block against the original's, fed the original's own stream.

    Block by block: the squared error of each arm's output against the
    original block's, summed at the window's first position and over the
    rest, and the largest magnitude the original's output reaches at each,
    which is where a model keeps the outsized activations a reconstruction
    loss would be dominated by.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.pipeline.blocks import block_output, capture_stack_arguments  # noqa: PLC0415

    stack = capture_stack_arguments(model, blocks, [batch])
    hidden = stack.inputs[0].astype(mx.float32)
    rows: list[dict[str, Any]] = []
    for block in blocks:
        args, kwargs = stack.args[block.index][0], stack.kwargs[block.index][0]
        reference = block_output(block.module, hidden, args, kwargs)
        row: dict[str, Any] = {
            "block": block.index,
            "peak_first": None,
            "peak_rest": None,
        }
        for arm, modules in arms.items():
            produced = block_output(modules[block.name], hidden, args, kwargs)
            error = mx.square(produced.astype(mx.float32) - reference.astype(mx.float32))
            first, rest = mx.sum(error[:, :1]), mx.sum(error[:, 1:])
            mx.eval(first, rest)
            row[arm] = [float(first), float(rest)]
        peak_first, peak_rest = mx.max(mx.abs(reference[:, :1])), mx.max(mx.abs(reference[:, 1:]))
        mx.eval(reference, peak_first, peak_rest)
        row["peak_first"], row["peak_rest"] = float(peak_first), float(peak_rest)
        rows.append(row)
        hidden = reference
    return rows


def _three_view(models: dict[str, Any], ids: list[int], window: int) -> dict[str, Any]:
    """The three scored again: perplexity, divergence, by position and by window."""
    scored = _window_scores(models, ids, window)
    return {
        "perplexity": {arm: _perplexity(nll) for arm, nll in scored["nll"].items()},
        "kl": scored["kl"],
        "positions": {arm: _spans(nll) for arm, nll in scored["nll"].items()},
        "windows": {arm: _windows(nll) for arm, nll in scored["nll"].items()},
    }


def _prefix_view(
    model: Any, arms: dict[str, dict[str, Any]], names: list[str], ids: list[int], window: int
) -> list[float]:
    """MRound's blocks put into round-to-nearest's checkpoint one after another.

    In stack order, each time a perplexity: the first value has MRound's first
    block alone, the last is MRound's checkpoint itself. Round-to-nearest's
    own blocks go back at the end.
    """
    curve: list[float] = []
    for index in range(len(names)):
        mixed = {
            name: arms["quantized" if position <= index else "rtn"][name]
            for position, name in enumerate(names)
        }
        _place(model, mixed)
        curve.append(_perplexity(_window_scores({"mixed": model}, ids, window)["nll"]["mixed"]))
    _place(model, arms["rtn"])
    return curve


def diagnose_cell(
    member: Member,
    *,
    views: Iterable[str] = VIEWS,
    outputs: Path = OUTPUTS,
    tokens: int | None = None,
) -> dict[str, Any]:
    """Where a cell's two checkpoints part from the original and from each other.

    Views of a cell already run, from its checkpoints alone, nothing tuned
    again (D-076, D-078). The first is always taken, the others as ``views``
    names them (:data:`VIEWS`), in this order whatever order it names them in:

    1. **The three again,** on fewer tokens, with each arm's divergence from
       the original, which a text the original predicts badly does not move,
       each window's perplexity, and each arm's loss by where in a window a
       token sits.
    2. ``remainder``: **the remainder at other widths,** the tensors a run
       rounds outside its blocks replaced in both arms by the original's own,
       rounded at 6 and at 8 bits and kept as they are, so that what the
       remainder costs is apart from what the blocks cost, with what each width
       would store.
    3. ``bos``: **windows that begin as calibration does,** with the
       tokenizer's own beginning of sequence, for a tokenizer that begins every
       text with one: every calibration sequence starts with it, and every
       window but the first of a text the evaluator scores does not.
    4. ``prefix``: **MRound's blocks one after another,** put into
       round-to-nearest's checkpoint in stack order: where along the stack the
       tuned blocks start to help or to hurt. The last is MRound's checkpoint
       itself.
    5. ``local``: **block by block,** each arm's block against the original's
       own, fed the original's stream, at a window's first position and over
       the rest, in the first window and the second.

    Args:
        member: The cell's member, a variant's included.
        views: The views to take after the three.
        outputs: Where the cells' checkpoints are.
        tokens: Tokens of the evaluation text to score, :data:`DIAGNOSE_TOKENS`
            unless given.

    Returns:
        The report, or ``failed`` naming the view that did not end.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.eval.perplexity import _encode_prefix, load_evaluation_text  # noqa: PLC0415
    from mround.pipeline.blocks import discover_blocks  # noqa: PLC0415
    from mround.pipeline.loader import load_model, model_positions  # noqa: PLC0415

    chosen = set(views)
    tokens = DIAGNOSE_TOKENS if tokens is None else tokens
    directory = outputs / member.family
    report: dict[str, Any] = {
        "family": member.family,
        "model": member.model,
        "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    started = time.perf_counter()
    view = "load"
    try:
        original = load_model(member.model, dtype="float32", allow_quantized=True)
        rtn = load_model(str(directory / "rtn"), dtype="float32", allow_quantized=True)
        mround = load_model(str(directory / "mround"), dtype="float32", allow_quantized=True)
        positions = model_positions(original.config)
        window = EVAL_SEQ_LEN if positions is None else min(EVAL_SEQ_LEN, positions)
        ids = _encode_prefix(original.tokenizer, load_evaluation_text(EVAL_DATASET), tokens + 1)
        blocks = discover_blocks(original.model)
        names = [block.name for block in blocks]
        arms = {"rtn": _modules(rtn.model, names), "quantized": _modules(mround.model, names)}
        report.update(
            tokens=len(ids) - 1,
            window=window,
            blocks=len(blocks),
            checkpoints=_checkpoints(directory),
        )

        models = {"original": original.model, "rtn": rtn.model, "quantized": mround.model}
        view = "three"
        report.update(_three_view(models, ids, window))

        if "remainder" in chosen:
            view = "remainder"
            dtype = _stored_dtype(directory / "mround")
            report["remainder"] = _remainder_view(models, blocks, ids, window, dtype, report)
            report["remainder_kept"] = report["remainder"]["widths"][KEPT]["perplexity"]

        if "bos" in chosen:
            view = "bos"
            report["bos"] = _bos_view(models, ids, window, original.tokenizer)

        if "prefix" in chosen:
            view = "prefix"
            report["prefix"] = _prefix_view(rtn.model, arms, names, ids, window)

        if "local" in chosen:
            view = "local"
            report["local"] = {
                which: _local_errors(original.model, blocks, arms, mx.array(part)[None])
                for which, part in (
                    ("first", ids[:window]),
                    ("second", ids[window : 2 * window]),
                )
            }
        report["done"] = True
    except Exception as exc:
        report["failed"] = {"view": view, "error": f"{type(exc).__name__}: {exc}"[:600]}
    finally:
        report["seconds"] = round(time.perf_counter() - started, 1)
        _release(mx)
    return report


def diagnosis_lines(report: dict[str, Any], views: Iterable[str] = VIEWS) -> list[str]:
    """What a diagnosis found, a few lines of it: the three's, then those of ``views``.

    A view the report does not hold is left out, as is one ``views`` does not
    name, so that a report a view was added to says what that run found.
    """
    name = report["family"]
    if report.get("failed"):
        failed = report["failed"]
        return [f"{name}: FAILED at {failed['view']}: {failed['error'][:160]}"]
    chosen = set(views)
    ppl, kl = report["perplexity"], report["kl"]
    lines = [
        f"{name}: on {report['tokens']} tokens in windows of {report['window']}: perplexity "
        f"{ppl['original']:.3f} original, {ppl['rtn']:.3f} rtn, {ppl['quantized']:.3f} mround; "
        f"divergence from the original {kl['rtn']:.4f} rtn, {kl['quantized']:.4f} mround",
    ]
    # Absent from a report taken before D-078.
    if "windows" in report:
        lines.append("  window by window, mround over rtn: " + _over(report["windows"]))
    spans = report["positions"]
    lines.append(
        "  loss by position, mround less rtn: "
        + ", ".join(
            f"{span} {spans['quantized'][span] - spans['rtn'][span]:+.3f}" for span in spans["rtn"]
        )
    )
    if "remainder" in chosen and report.get("remainder"):
        lines.extend(_remainder_lines(report["remainder"]))
    elif "remainder" in chosen and "remainder_kept" in report:
        kept = report["remainder_kept"]
        lines.append(
            f"  the original's remainder kept: {kept['rtn']:.3f} rtn blocks, "
            f"{kept['quantized']:.3f} mround blocks"
        )
    if "bos" in chosen and "bos" in report:
        lines.append(_bos_line(report["bos"]))
    if "prefix" in chosen and "prefix" in report:
        lines.append(
            "  mround's blocks put in one by one: "
            + ", ".join(f"{value:.3f}" for value in report["prefix"])
        )
    if "local" in chosen and "local" in report:
        lines.extend(_local_lines(report["local"]))
    return lines


def _over(windows: dict[str, list[float]]) -> str:
    """MRound's perplexity over round-to-nearest's, window by window."""
    return ", ".join(
        _ratio(ours, theirs)
        for ours, theirs in zip(windows["quantized"], windows["rtn"], strict=True)
    )


def _local_lines(local: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The block by block view, a line a window."""
    lines = []
    for which in ("first", "second"):
        cells = []
        for row in local[which]:
            rtn_first, rtn_rest = row["rtn"]
            ours_first, ours_rest = row["quantized"]
            share = rtn_first / (rtn_first + rtn_rest) if rtn_first + rtn_rest else 0.0
            cells.append(
                f"{row['block']}:{share:.0%} "
                f"{_ratio(ours_first, rtn_first)}/{_ratio(ours_rest, rtn_rest)}"
            )
        lines.append(
            f"  {which} window, block: rtn's error at the first position, then mround's "
            f"against rtn's there/elsewhere: " + " ".join(cells)
        )
    return lines


def _remainder_lines(remainder: dict[str, Any]) -> list[str]:
    """The remainder view in two lines: perplexities, then divergences, by width."""
    widths = remainder["widths"]
    named = ", ".join("kept" if width == "kept" else f"{width} bits" for width in widths)

    def by_width(key: str, arm: str, digits: int) -> str:
        return ", ".join(f"{widths[width][key][arm]:.{digits}f}" for width in widths)

    stored = ", ".join(f"{widths[width]['bits_per_weight']:.2f}" for width in widths)
    return [
        f"  the remainder at {named}, mround storing {stored} bits per weight: perplexity "
        f"rtn {by_width('perplexity', 'rtn', 3)}; mround {by_width('perplexity', 'quantized', 3)}",
        f"  and divergence from the original rtn {by_width('kl', 'rtn', 4)}; "
        f"mround {by_width('kl', 'quantized', 4)}",
    ]


def _bos_line(bos: dict[str, Any] | None) -> str:
    """The windows begun with the beginning of sequence, or why there are none."""
    if bos is None:
        return "  windows begun as calibration's are: the tokenizer begins no text with a token"
    ppl, kl = bos["perplexity"], bos["kl"]
    line = (
        f"  windows begun as calibration's are, with token {bos['token']}: perplexity "
        f"{ppl['original']:.3f} original, {ppl['rtn']:.3f} rtn, {ppl['quantized']:.3f} mround; "
        f"divergence {kl['rtn']:.4f} rtn, {kl['quantized']:.4f} mround"
    )
    return line + (f"; mround over rtn {_over(bos['windows'])}" if "windows" in bos else "")


def _ratio(value: float, other: float) -> str:
    return f"{value / other:.2f}" if other else "?"


def run_diagnose(
    members: list[Member],
    diagnoses: Path,
    *,
    views: Iterable[str] = VIEWS,
    outputs: Path = OUTPUTS,
) -> int:
    """Diagnose each named member's cell, writing a report and a few lines each.

    A member whose cell left no two checkpoints is passed over with a line and
    no report, so that a cell not yet run, or a variant run on some members
    only, does not stand in the reports as a failure. A report already there
    keeps what this run did not take again (:func:`merged`).
    """
    chosen = tuple(views)
    diagnoses.mkdir(parents=True, exist_ok=True)
    failed = 0
    for member in members:
        directory = outputs / member.family
        if not all((directory / arm).is_dir() for arm in ("rtn", "mround")):
            print(f"{member.family}: no checkpoints in {directory}, not diagnosed", flush=True)
            continue
        print(f"{RULE}\n diagnosis of {member.family}: {member.model}\n{RULE}", flush=True)
        report = diagnose_cell(member, views=chosen, outputs=outputs)
        target = diagnoses / f"{member.family}.json"
        whole = merged(target, report)
        target.write_text(json.dumps(whole, indent=2, default=str) + "\n", encoding="utf-8")
        for line in diagnosis_lines(whole, chosen):
            print(line, flush=True)
        print(f"  {report['seconds']} s; report in {target}", flush=True)
        failed += not report.get("done")
    return 1 if failed else 0


def _checkpoints(directory: Path) -> dict[str, Any]:
    """What a diagnosis is taken of, as MRound's run record says: its remainder and data."""
    record = directory / "mround" / "mround_run.json"
    run = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    return {
        "dense_remainder": bool(run.get("dense_remainder")),
        "calibration_hash": (run.get("calibration") or {}).get("content_hash"),
    }


def merged(target: Path, report: dict[str, Any]) -> dict[str, Any]:
    """``report`` over the one at ``target``: what it took again replaces, the rest stays.

    Whether the whole is done, or where it failed, is the new run's to say, so
    the old report's word on that is dropped; a key the new run did not write,
    a view it did not take, is kept as it was, but only from a report taken
    of the same checkpoints. One taken of others, as a cell whose remainder
    was kept dense afterwards is (D-080), is replaced whole. A report from
    before 2026-12-03 does not say what it was taken of; every checkpoint then
    rounded its remainder, and its data is taken to be the same.
    """
    if not target.is_file():
        return report
    previous = json.loads(target.read_text(encoding="utf-8"))
    then = previous.get("checkpoints") or {"dense_remainder": False}
    # A run that failed before it read the checkpoints says nothing of them.
    now = report.get("checkpoints")
    if now is not None and (
        then.get("dense_remainder") != now.get("dense_remainder")
        or then.get("calibration_hash") not in {None, now.get("calibration_hash")}
    ):
        return report
    kept = {key: value for key, value in previous.items() if key not in {"done", "failed"}}
    return {**kept, **report}


RECURRENCES = REPO_ROOT / "benchmarks" / "support" / "recurrence"


def compare_recurrence(member: Member) -> dict[str, Any]:
    """The model's logits with its gated delta rule as ``mlx-lm``'s kernel and chunked.

    The chunked rule MRound tunes through (D-077) is checked against
    ``mlx-lm``'s loop over the tokens on the CPU; on the Mac's GPU the model
    runs a kernel instead, whose arithmetic is the loop's, while the chunked
    form's matrix products go through the GPU's own, which rounds its float32
    inputs (DOCUMENTATION.md section 5.1). One window of the evaluation text,
    at float32, three ways: the kernel; the chunked rule, as a run tunes
    through it; and the chunked rule with its own arithmetic on the CPU stream
    and the rest of the model where it runs (:func:`_rule_on_the_cpu`). The
    first two apart are how far the function the blocks are tuned against is
    from the one the checkpoint runs; the third, set against each, says how
    much of that is the rule's arithmetic and how much the GPU's products
    (D-078).
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.eval.perplexity import _encode_prefix, load_evaluation_text  # noqa: PLC0415
    from mround.pipeline.loader import load_model, model_positions  # noqa: PLC0415
    from mround.pipeline.recurrences import differentiable_recurrences  # noqa: PLC0415

    report: dict[str, Any] = {"family": member.family, "model": member.model}
    try:
        bundle = load_model(member.model, dtype="float32")
        positions = model_positions(bundle.config)
        window = EVAL_SEQ_LEN if positions is None else min(EVAL_SEQ_LEN, positions)
        ids = _encode_prefix(bundle.tokenizer, load_evaluation_text(EVAL_DATASET), window)
        tokens = mx.array(ids)[None]

        def logits() -> tuple[Any, float]:
            clock = time.perf_counter()
            result = bundle.model(tokens).astype(mx.float32)
            mx.eval(result)
            return result, round(time.perf_counter() - clock, 2)

        kernel, report["kernel_seconds"] = logits()
        with differentiable_recurrences(bundle.model) as chunked:
            ours, report["chunked_seconds"] = logits()
            with _rule_on_the_cpu():
                exact, report["cpu_seconds"] = logits()
        report["chunked"] = chunked
        report.update(
            tokens=len(ids),
            **_logits_against(mx, kernel, ours),
            arithmetic=_logits_against(mx, kernel, exact),
            products=_logits_against(mx, exact, ours),
            done=True,
        )
    except Exception as exc:
        report["failed"] = {"error": f"{type(exc).__name__}: {exc}"[:600]}
    return report


@contextlib.contextmanager
def _rule_on_the_cpu() -> Iterator[None]:
    """Inside, the chunked rule's own arithmetic runs on the CPU stream.

    Every operation :func:`mround.pipeline.recurrences.gated_delta_chunked`
    makes is made on the CPU stream, where a float32 matrix product is exact
    to float32 rounding; the model around it stays where it runs. Put back on
    every path.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.pipeline import recurrences  # noqa: PLC0415

    real = recurrences.gated_delta_chunked

    def on_the_cpu(*args: Any, **kwargs: Any) -> Any:
        with mx.stream(mx.cpu):
            return real(*args, **kwargs)

    recurrences.gated_delta_chunked = on_the_cpu
    try:
        yield
    finally:
        recurrences.gated_delta_chunked = real


def _logits_against(mx: Any, expected: Any, produced: Any) -> dict[str, float]:
    """How far ``produced`` logits land from ``expected``, three ways.

    The largest gap relative to the largest logit, the mean over positions of
    the divergence of ``expected``'s distribution against ``produced``'s in
    nats, and the share of positions whose top token is the same.
    """
    reference = expected - mx.logsumexp(expected, axis=-1, keepdims=True)
    other = produced - mx.logsumexp(produced, axis=-1, keepdims=True)
    divergence = mx.mean(mx.sum(mx.exp(reference) * (reference - other), axis=-1))
    gap = mx.max(mx.abs(expected - produced)) / mx.max(mx.abs(expected))
    same = mx.argmax(expected, axis=-1) == mx.argmax(produced, axis=-1)
    agree = mx.mean(same.astype(mx.float32))
    mx.eval(divergence, gap, agree)
    return {
        "logit_gap": float(gap),
        "divergence": float(divergence),
        "argmax_agreement": float(agree),
    }


def recurrence_line(report: dict[str, Any]) -> str:
    """A comparison in one line: the chunked rule against the kernel, then its parts."""
    if not report.get("done"):
        return f"{report['family']}: FAILED: {report['failed']['error'][:200]}"

    def measured(found: dict[str, Any]) -> str:
        return (
            f"gap {found['logit_gap']:.2e} of the largest logit, divergence "
            f"{found['divergence']:.2e} nats, top token the same at "
            f"{found['argmax_agreement']:.2%}"
        )

    line = (
        f"{report['family']}: chunked in {', '.join(report['chunked']) or 'nothing'}; on "
        f"{report['tokens']} tokens, chunked against the kernel: {measured(report)}"
    )
    # Absent from a report taken before D-078.
    if "arithmetic" in report:
        line += (
            f"; its arithmetic alone, chunked on the CPU stream against the kernel: "
            f"{measured(report['arithmetic'])}; the GPU's products alone, chunked against "
            f"chunked on the CPU stream: {measured(report['products'])}"
        )
    seconds = f"{report['kernel_seconds']} s with the kernel, {report['chunked_seconds']} s chunked"
    if "cpu_seconds" in report:
        seconds += f", {report['cpu_seconds']} s on the CPU stream"
    return f"{line}; {seconds}"


def run_recurrence(members: list[Member], target: Path) -> int:
    """Compare each named member's rule three ways, a report and a line each."""
    target.mkdir(parents=True, exist_ok=True)
    failed = 0
    for member in members:
        report = compare_recurrence(member)
        path = target / f"{member.family}.json"
        path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
        print(recurrence_line(report), flush=True)
        failed += not report.get("done")
    return 1 if failed else 0


def packing_line(member: Member, packing: str | None, error: str | None = None) -> str:
    """One member's line of the packing stage: what its tokenizer makes of the default."""
    if packing is None:
        return f" {member.family:<11} not loaded: {error}"
    recorded = "staggered" if member.base in OPENS_WITH_BOS else BASE_PACKING
    disagree = "" if packing == recorded else f"; the matrix says {recorded}"
    cell = at_default(member).family
    return f" {member.family:<11} {packing:<10} at quantize's defaults: {cell}{disagree}"


def run_packing(members: list[Member]) -> int:
    """The packing ``quantize``'s default makes of each member's tokenizer (D-082).

    Each member is loaded as ``quantize`` loads it, its weights left on disk,
    and its tokenizer read by :func:`~mround.pipeline.calibration.default_packing`;
    each line names the cell at ``quantize``'s defaults too. A member whose
    tokenizer :data:`OPENS_WITH_BOS` misreads, or that does not load, fails
    the stage, so that the matrix's record and ``quantize`` cannot part
    unseen when a member is added or its tokenizer changes.
    """
    from mround.pipeline.calibration import default_packing  # noqa: PLC0415
    from mround.pipeline.loader import load_model  # noqa: PLC0415

    print(RULE)
    print(" quantize's default packing, read off each member's tokenizer")
    print(RULE)
    failed = 0
    for member in members:
        packing: str | None = None
        error: str | None = None
        try:
            packing = str(default_packing(load_model(member.model, lazy=True).tokenizer))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
        line = packing_line(member, packing, error)
        failed += packing is None or "the matrix says" in line
        print(line, flush=True)
        gc.collect()
    print(f" {len(members) - failed} of {len(members)} as the matrix records them")
    return 1 if failed else 0


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--stage",
        choices=("probe", "cells", "cell", "diagnose", "recurrence", "packing", "table"),
        help=(
            "the step of A1 to run: probe, the cells as a queue of processes, "
            "the cells of the families named, here, the diagnosis of cells run, "
            "a gated delta rule as the kernel and chunked, the packing "
            "quantize's default makes of each tokenizer, or the table of the "
            "members at quantize's defaults, from the ledger"
        ),
    )
    parser.add_argument("--family", nargs="+", help="only these families, as --list names them")
    parser.add_argument("--list", action="store_true", help="name the members and stop")
    parser.add_argument("--reports", default=str(REPORTS), help="where the probe's reports go")
    parser.add_argument("--cells", default=str(CELLS), help="where the cells' reports go")
    parser.add_argument(
        "--again",
        action="store_true",
        help="run a cell that is done again, which adds a second row beside the first",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        help="run the cells at this change to the default recipe, as cells of their own",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=VIEWS,
        help="the diagnosis's views to take after the three, all of them unless named",
    )
    args = parser.parse_args(argv)
    if not args.list and args.stage is None:
        parser.error("name a --stage, or ask for --list")
    if args.views and args.stage != "diagnose":
        parser.error("--views names the diagnosis's views; it goes with --stage diagnose")
    if args.variant and args.stage in {"packing", "table"}:
        parser.error(
            f"--stage {args.stage} reads each member as the matrix lists it, with no --variant"
        )
    if args.stage in {"cell", "diagnose", "recurrence"} and not args.family:
        parser.error(
            f"--stage {args.stage} runs the families --family names; --stage cells runs them all"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    """List the members, or run a stage on them."""
    args = _parse(argv)
    members = select(args.family)
    if args.list:
        for member in members:
            default = at_default(member)
            notes = [
                *(["gated: accept its license on the Hub"] if member.gated else []),
                *([f"{member.seq_len} tokens"] if member.seq_len != DEFAULT_SEQ_LEN else []),
                *(["deferred"] if member.deferred else []),
                *([f"at quantize's defaults: {default.family}"] if default is not member else []),
            ]
            noted = f"  ({'; '.join(notes)})" if notes else ""
            print(f"{member.family:<11} {member.architecture:<17} {member.model}{noted}")
        return 0
    if args.stage == "probe":
        return run_probe(members, Path(args.reports))
    if args.stage == "table":
        from mround.eval.results import read_ledger  # noqa: PLC0415

        print(support_table(read_ledger(LEDGER)))
        return 0
    if not args.family:
        # A deferred member runs only when named (D-073).
        members = [member for member in members if member.deferred is None]
    if args.stage == "packing":
        return run_packing(members)
    return _run_on_cells(args, [varied(member, args.variant) for member in members])


def _run_on_cells(args: argparse.Namespace, members: list[Member]) -> int:
    """The stages that make cells or read them, each member at the variant asked for."""
    if args.stage == "diagnose":
        return run_diagnose(members, DIAGNOSES, views=args.views or VIEWS)
    if args.stage == "recurrence":
        return run_recurrence(members, RECURRENCES)
    if args.stage == "cells":
        return run_cells(members, Path(args.cells), again=args.again)
    return run_cell_stage(members, Path(args.cells), again=args.again)


if __name__ == "__main__":
    raise SystemExit(main())
