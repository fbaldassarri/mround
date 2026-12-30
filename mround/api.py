# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""The public Python API.

This module is the only stable surface. Everything under :mod:`mround` other
than this and :mod:`mround.schemes` is internal and may change without notice.

Typical use::

    from mround import api

    result = api.quantize(
        "Qwen/Qwen2.5-0.5B-Instruct",
        bits=4,
        output_dir="./qwen-4bit",
    )
    print(result.summary.total_seconds)

Both entry points are implemented. `quantize_round_to_nearest` applies the
observed range scale computation and the same rounding rule with nothing
learned, and exists to be the number `quantize` has to beat, measured through
the same loader and the same export path. At 4 bits and above that is
`quantize`'s own scale computation, so a difference between them is
attributable to the learning; below 4 bits `quantize` searches the grid by
default (D-046) and the difference includes the search.

Mixed precision is `average_bits`: a sensitivity scoring pass, by default one
backward per batch at the widest candidate with every width's perturbation
scored against it (DOCUMENTATION.md 1.5), an exact allocation under the size
budget the average implies, and the block loop honoring the per-layer result.
The budget is defined so that an integer average competes under exactly the
ceiling the uniform width at that number costs, which is what makes
"mixed at 3" against "uniform 3" a fair fight. MEMORY.md D-031 and D-033
record the decisions.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mround.schemes import LOW_BIT_THRESHOLD, QuantScheme, ScaleInit, Symmetry, TuningConfig

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence

    from mround.formats.mlx_export import QuantizedLayer
    from mround.pipeline.calibration import Packing
    from mround.pipeline.loader import ModelBundle
    from mround.pipeline.runner import BlockResult, RunSummary
    from mround.pipeline.scoring import ScoringProgress
    from mround.planner.memory import MemoryCheck, RunShape
    from mround.planner.timing import TimePrediction

__all__ = [
    "Coverage",
    "KeptRemainderResult",
    "QuantScheme",
    "QuantizeResult",
    "RoundToNearestResult",
    "ScaleInit",
    "Storage",
    "Symmetry",
    "TuningConfig",
    "block_coverage",
    "default_scale_init",
    "keep_remainder_dense",
    "plan_mixed_precision",
    "predict_memory",
    "quantize",
    "quantize_round_to_nearest",
]


@dataclasses.dataclass(frozen=True, slots=True)
class QuantizeResult:
    """What a quantization run produced.

    Attributes:
        output_dir: Where the checkpoint was written.
        summary: Per-block results and run-level measurements.
        scheme_by_layer: The scheme each tuned block layer ended up with,
            which is not uniform when mixed precision is in play. The tensors
            outside the block loop are not in it; those not left dense take
            the remainder width recorded under ``mixed``, or ``bits`` on a
            uniform run.
        config_path: A configuration file capturing every input to this run.
            Re-running from it reproduces the result, which is what makes a
            published number checkable.
        storage: What the checkpoint costs. Reported by the same accounting the
            baseline uses, because a quality comparison between two checkpoints
            means nothing until they are known to be the same size.
        skipped: Module paths left dense, with the reason.
        mixed: What the planner decided, when ``average_bits`` engaged it:
            target and achieved averages, layer counts per width, the budget,
            and the scoring cost. ``None`` on uniform runs.
    """

    output_dir: Path
    summary: RunSummary
    scheme_by_layer: dict[str, QuantScheme]
    config_path: Path
    storage: Storage
    skipped: tuple[tuple[str, str], ...] = ()
    mixed: dict[str, Any] | None = None

    def describe(self) -> str:
        """One line summarizing what was produced."""
        return (
            f"{len(self.scheme_by_layer)} modules tuned, "
            f"{len(self.skipped)} left dense, "
            f"{self.storage.bits_per_weight:.2f} bits per weight overall "
            f"({self.storage.compression:.2f}x smaller)"
        )


def default_scale_init(narrowest_width: int, symmetry: Symmetry) -> ScaleInit:
    """Which scale initialization a run gets when the caller does not say.

    Searched below four bits on symmetric schemes, observed range otherwise.
    That is the position D-030 measured and CLAUDE.md states, applied here
    rather than left to whoever calls, because the consequence of getting it
    wrong is not a few percent. At 2 bits the observed grid never got below 77,365 perplexity and
    the searched grid took the identical recipe to 1,361: the difference between
    a broken model and a working one. At 4 bits the search is quality neutral,
    so the cheaper initialization stays the default there, by measurement.

    The rule keys on the narrowest width the run can assign rather than on
    ``bits``, because one scale initialization covers every layer in a
    checkpoint. A mixed run over {2, 3, 4} has a base width of 4 and must still
    be searched, or its 2-bit layers get the initialization that was measured at
    77,365.

    **Asymmetric schemes always get the observed range**, at every width, and
    that is not a judgement about quality. The search has no asymmetric branch:
    ``QuantScheme`` refuses the combination, as the reference implementation
    does. Resolving to a value the scheme cannot hold would turn a default
    nobody chose into an error about a setting nobody asked for, which is what
    ``--asym --bits 2`` did before this argument existed. What it does mean is
    that D-030's result, measured on symmetric schemes, says nothing about how
    an asymmetric 2-bit run behaves, and nothing here has measured one.

    Args:
        narrowest_width: Fewest code bits any layer in this run can receive.
        symmetry: The code range this run will use. Required rather than
            defaulted, because a silent default is what this whole family of
            functions exists to stop.

    Returns:
        The initialization to use when ``scale_init`` was not given.
    """
    if Symmetry(symmetry) is not Symmetry.SYMMETRIC:
        return ScaleInit.OBSERVED_RANGE
    return ScaleInit.SEARCHED if narrowest_width < LOW_BIT_THRESHOLD else ScaleInit.OBSERVED_RANGE


# Distinct offending dimensions named in a coverage message before it gives up
# and says "and so on". Three is enough to show whether one dimension is the
# problem or several, which is the thing a reader needs.
_DIMENSIONS_SHOWN = 3

# Below this share of the block stack, a run is refused rather than producing a
# checkpoint mostly at full precision. Half is deliberately generous: one odd
# projection in an architecture leaves coverage in the high nineties, while the
# case this exists for was 14 percent.
MIN_BLOCK_COVERAGE = 0.5


@dataclasses.dataclass(frozen=True, slots=True)
class Coverage:
    """How much of a block stack a group size can actually reach.

    A layer is groupable only when its input dimension is a multiple of the
    group size, and a layer that is not groupable is left at full precision.
    One or two of those is ordinary. Most of them is a different model from the
    one that was asked for, and it is not obvious from the output: the run that
    prompted this reported "30 modules at 4 bits, 181 left dense" in one line
    and then wrote a 230 MB checkpoint for somebody who asked for 4 bits.

    Attributes:
        total: Linear layers inside the block stack.
        blocked: Each layer that cannot be grouped, with the input dimension
            that stopped it, so a message can name the number rather than
            saying the group size does not fit.
    """

    total: int
    blocked: tuple[tuple[str, int], ...] = ()

    @property
    def representable(self) -> int:
        """Layers this group size can quantize."""
        return self.total - len(self.blocked)

    @property
    def fraction(self) -> float:
        """Share of the block stack that will be quantized, 0 to 1.

        A model with no block linears at all counts as fully covered rather
        than as zero: there is nothing there to fail to quantize, and a
        division by zero here would refuse a run for the wrong reason.
        """
        return 1.0 if self.total == 0 else self.representable / self.total

    def alternatives(self, supported: Collection[int]) -> tuple[int, ...]:
        """Which of ``supported`` would divide every dimension that blocked.

        Takes the candidates rather than importing them, because the set that
        matters belongs to the export format and this layer does not depend on
        any export format.
        """
        dimensions = {dimension for _, dimension in self.blocked}
        return tuple(sorted(size for size in supported if all(d % size == 0 for d in dimensions)))

    def explain(self, group_size: int, supported: Collection[int]) -> str:
        """Why this group size does not fit, and what would."""
        dimensions = sorted({dimension for _, dimension in self.blocked})
        shown = ", ".join(str(d) for d in dimensions[:_DIMENSIONS_SHOWN])
        if len(dimensions) > _DIMENSIONS_SHOWN:
            shown += ", ..."
        works = self.alternatives(supported)
        remedy = (
            f"Group sizes that divide every one of them: {', '.join(str(s) for s in works)}."
            if works
            else "No supported group size divides all of them."
        )
        return (
            f"group size {group_size} can only quantize {self.representable} of "
            f"{self.total} layers in the block stack ({self.fraction:.0%}); the rest "
            f"would be left at full precision and the checkpoint would be far larger "
            f"than the width asked for. Input dimensions that do not divide: {shown}. "
            f"{remedy}"
        )


def _require_coverage(bundle: Any, scheme: QuantScheme, minimum: float) -> None:
    """Refuse a group size that would leave most of the block stack dense.

    Called after the model is loaded, before the calibration corpus is built,
    and long before anything is tuned. The runner already refuses a block with
    nothing quantizable in it, but that guard is per block and all or nothing,
    so it never fires when every block keeps one layer and loses the other six,
    which is exactly what a group size of 128 does to a model with a 576-wide
    hidden state.
    """
    from mround.exceptions import UnsupportedSchemeError  # noqa: PLC0415
    from mround.formats.mlx_export import MLX_GROUP_SIZES  # noqa: PLC0415

    coverage = block_coverage(
        bundle.model,
        scheme.group_size,
        expected_blocks=bundle.config.get("num_hidden_layers"),
    )
    if coverage.fraction < minimum:
        raise UnsupportedSchemeError(coverage.explain(scheme.group_size, MLX_GROUP_SIZES))


def block_coverage(model: Any, group_size: int, *, expected_blocks: int | None = None) -> Coverage:
    """Measure what a group size can reach, before anything is tuned.

    Walks the same blocks and the same layers the runner will, so the answer is
    the runner's answer rather than an estimate of it. Cheap: it reads shapes
    and touches no weights.

    Args:
        model: A loaded MLX model.
        group_size: The group size to test. Per-channel (``-1``) reaches
            everything by construction.
        expected_blocks: Passed to block discovery, which uses it to check the
            stack it found is the stack the config describes.

    Returns:
        The coverage this group size would achieve.
    """
    from mround.pipeline.blocks import (  # noqa: PLC0415
        discover_blocks,
        iter_quantizable_linears,
    )

    total = 0
    blocked: list[tuple[str, int]] = []
    for block in discover_blocks(model, expected=expected_blocks):
        for name, linear in iter_quantizable_linears(block.module):
            total += 1
            dimension = int(linear.weight.shape[-1])
            if group_size > 0 and dimension % group_size:
                blocked.append((f"{block.name}.{name}", dimension))
    return Coverage(total=total, blocked=tuple(blocked))


def _refuse_unrunnable(
    export_format: str, holdout_batches: int, packing: str | None = None
) -> None:
    """Refuse a request no run can honor, before anything is loaded.

    Raises:
        UnsupportedSchemeError: If ``export_format`` is not implemented.
        CalibrationError: If ``holdout_batches`` is negative, which would
            otherwise surface as a division by zero inside the first block,
            or ``packing`` is given and names none of :class:`Packing`'s
            values, which would otherwise surface once the model had loaded.
    """
    from mround.exceptions import CalibrationError, UnsupportedSchemeError  # noqa: PLC0415
    from mround.pipeline.calibration import Packing  # noqa: PLC0415

    if export_format != "mlx":
        msg = (
            f"export_format={export_format!r} is not implemented; only 'mlx' is. "
            f"See ROADMAP.md Phase 4."
        )
        raise UnsupportedSchemeError(msg)
    if holdout_batches < 0:
        msg = f"holdout_batches must be zero or more, got {holdout_batches}"
        raise CalibrationError(msg)
    if packing is not None and packing not in set(Packing):
        known = ", ".join(repr(str(value)) for value in Packing)
        msg = f"packing must be one of {known}, not {packing!r}"
        raise CalibrationError(msg)


def _resolve_packing(tokenizer: Any, packing: str | None) -> Packing:
    """The packing a run calibrates with, said once the tokenizer is read.

    The one asked for, or, unasked, the tokenizer's default, as the remainder
    is resolved from the run's shape: staggered where every text opens with
    the beginning of sequence token, the reference's rule elsewhere (D-082).
    """
    from mround.pipeline.calibration import Packing, default_packing  # noqa: PLC0415

    default = default_packing(tokenizer)
    used = default if packing is None else Packing(packing)
    print(f"  {_describe_packing(used, default, asked=packing is not None)}", flush=True)
    return used


def _describe_packing(used: Packing, default: Packing, *, asked: bool) -> str:
    """The line a run says its calibration sequences in, once the tokenizer is read."""
    if asked:
        here = "the default here too" if used is default else f"the default here is {default}"
        return f"calibration: {used}, as asked; {here}"
    if used == "staggered":
        return (
            "calibration: staggered, the default for a tokenizer that begins every text "
            "with its beginning of sequence token"
        )
    return (
        "calibration: filter, the reference's, the default for a tokenizer that puts "
        "no token of its own before a text"
    )


def _refuse_unusable_plan(
    plan: Mapping[str, int] | None,
    average_bits: float | None,
    candidate_bits: Sequence[int],
) -> None:
    """Refuse a given plan no mixed run can tune at, before anything is loaded.

    Whether it covers the right layers needs the model, and is checked where
    the model is (:func:`_given_plan`); what needs only the arguments is
    checked here, so that a plan missing its average or carrying a width off
    the menu costs no download.

    Raises:
        SchemeError: If ``plan`` is given without ``average_bits``, is empty,
            or assigns a width that is not on ``candidate_bits``.
    """
    from mround.exceptions import SchemeError  # noqa: PLC0415

    if plan is None:
        return
    if average_bits is None:
        msg = (
            "a given plan is a mixed run's allocation; pass average_bits too, which the "
            "plan is reported against and which sets the remainder's width"
        )
        raise SchemeError(msg)
    if not plan:
        msg = "a given plan must assign a width to every block layer; this one is empty"
        raise SchemeError(msg)
    menu = sorted({int(width) for width in candidate_bits})
    off = sorted({(path, width) for path, width in plan.items() if int(width) not in menu})
    if off:
        shown = ", ".join(f"{path} at {width}" for path, width in off[:4])
        more = f" and {len(off) - 4} more" if len(off) > 4 else ""  # noqa: PLR2004
        msg = f"a given plan may assign only widths in candidate_bits={menu}; it has {shown}{more}"
        raise SchemeError(msg)


def _require_supported_host() -> None:
    """Refuse a host that cannot run MRound, before anything imports MLX.

    Every public entry point below calls this first, and *first* is the whole
    point. The host this check is written for, a Mac whose Python is running
    under Rosetta, cannot install MLX at all, so an import placed above the
    check turns a sentence the person can act on into a ModuleNotFoundError
    traceback from somewhere in the pipeline. `mround doctor` reported that
    machine correctly while `mround quantize` did not, which is how it was
    found. `pipeline/loader.py` is MLX-free at import time so that this
    ordering is possible.
    """
    from mround.pipeline.loader import require_apple_silicon  # noqa: PLC0415

    require_apple_silicon()


def quantize(
    model: str | Path,
    *,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    symmetry: Symmetry = Symmetry.SYMMETRIC,
    average_bits: float | None = None,
    candidate_bits: Sequence[int] = (2, 3, 4),
    sensitivity_gradients: str = "auto",
    remainder_bits: int | None = None,
    dense_remainder: bool | None = None,
    scoring_samples: int | None = None,
    scoring_seq_len: int | None = None,
    scoring_batch_size: int | None = None,
    scheme: QuantScheme | None = None,
    tuning: TuningConfig | None = None,
    calibration: str = "auto",
    packing: str | None = None,
    export_format: str = "mlx",
    quantized_inputs: bool = True,
    holdout_batches: int = 0,
    per_layer_recipe: bool = False,
    plan: Mapping[str, int] | None = None,
    scale_init: ScaleInit | str | None = None,
    min_block_coverage: float = MIN_BLOCK_COVERAGE,
    seed: int | None = None,
    memory_budget: int | None = None,
    memory_check: bool = True,
) -> QuantizeResult:
    """Quantize a model and write a checkpoint.

    Args:
        model: Hugging Face repository id or local path.
        output_dir: Where to write the result.
        bits: Uniform bit width. Ignored when ``scheme`` is given.
        group_size: Weights sharing one scale. ``-1`` for per-channel. 64
            rather than the reference's 128, because a layer is groupable only
            when its input dimension is a multiple of the group size and 64
            divides strictly more models. Measured on SmolLM2-135M, whose
            hidden size is 576: at 128 only the one layer per block with a
            1536-wide input can be grouped, 181 of 211 modules stay dense, and
            the checkpoint comes out at 13.68 bits per weight instead of 4.50.
        symmetry: Signed or unsigned code range.
        average_bits: Target average code bits per weight over the block
            layers, for mixed precision. Setting this engages the planner: a
            sensitivity scoring pass (see ``sensitivity_gradients`` for where
            its gradients are taken), then an exact
            allocation under the size budget the average implies, defined so
            that an integer average competes under exactly the uniform width's
            ceiling. Must lie within the candidate range. The block layers
            then take the widths the planner assigns rather than ``bits``,
            but ``bits`` is not ignored: the block loop resolves its learning
            rate constant and its outlier suppression from it, once per
            block, for every layer in the block, unless
            ``per_layer_recipe`` is set (MEMORY.md D-043). The
            tensors outside the block loop take the supported width nearest
            the average, ties toward more bits (D-034).
        candidate_bits: Widths the planner may assign per layer. Ignored when
            ``average_bits`` is ``None``. The default covers the 2-to-4
            average band the method serves, and its granularity is a measured
            decision (MEMORY.md D-035): a menu missing the intermediate width
            forces every demotion to be extreme, and at the standard
            calibration recipe that lost to uniform where the graded menu
            wins. Scoring cost and scoring memory grow linearly with the
            count; averages outside the band need their own menu.
        sensitivity_gradients: Where the scoring gradients come from.
            ``"widest"`` takes one backward at the widest candidate and
            scores every width's perturbation against it, MRound's measured
            divergence from the reference (MEMORY.md D-034). ``"own_width"``
            is the reference's procedure, each width scored on the model
            quantized at that width. ``"auto"``, the default, takes
            ``"own_width"`` when the layers the plan scores hold at least
            :data:`~mround.planner.sensitivity.OWN_WIDTH_FROM_WEIGHTS`
            weights and ``"widest"`` below (D-053): measured at mixed 2.5,
            ``"own_width"`` scored 18.1 and 10.9 percent worse than
            ``"widest"`` on 135 million and 0.5 billion parameter models and
            5.29 percent better at 3 billion. Ignored without
            ``average_bits``.
        remainder_bits: Width for the tensors outside the block loop in a
            mixed run, overriding the default of the supported width nearest
            the average, ties toward more bits. The tie direction is a
            measurement: a tied output head at the lower width cost five
            times the perplexity (D-034). Ignored without ``average_bits``.
        dense_remainder: Whether the tensors outside the block loop, the
            embeddings and an untied output head, stay at the model's own
            precision. ``None``, the default, keeps them so in a uniform run
            and rounds them in a mixed run at the width ``remainder_bits``
            resolves to (D-034); ``True`` keeps them in a mixed run too, and
            ``False`` rounds a uniform run's at ``bits``, as ``mlx-lm``'s own
            conversion does, for a checkpoint of its size. Kept by default
            since 2026-12-03 (MEMORY.md D-080), where D-019 had rounded them:
            measured on nineteen families at 4 bits, rounding them was 89 to
            99 percent of what MRound's checkpoints of GPT-2, Pythia, SmolLM3
            and Phi-4-mini lost, on the logarithm of perplexity, and the 0.46
            to 8.5 bits per weight more that keeping them costs is the
            reference's own choice. Intel AutoRound leaves the output head
            dense on a tied model and refuses to do otherwise
            (``set_layer_config`` resets ``quant_lm_head`` to false when
            ``tie_word_embeddings`` is set, in both 0.14.2 and 0.15.0), and it
            never quantizes embeddings outside its GGUF path. A checkpoint
            made with them rounded can be given them back without tuning
            again, by :func:`keep_remainder_dense`.
        scheme: A fully specified scheme, overriding ``bits``, ``group_size``,
            ``symmetry`` and ``scale_init``.
        tuning: How the learned rounding is optimized. ``None`` uses the
            standard recipe.
        calibration: Corpus identifier, or ``"auto"`` for the project
            default, ``pile-10k`` (the reference's), whatever the model.
        packing: How the corpus's documents become the tuning's sequences,
            one of :class:`~mround.pipeline.calibration.Packing`'s values.
            ``"filter"``, the reference's, keeps documents of at least
            ``seq_len`` tokens, each cut to it, so that every sequence opens
            a document; ``"concat"`` joins documents end to end, as the
            reference's ``concat`` option does; ``"staggered"`` keeps
            ``"filter"``'s documents but starts every other sequence a few
            tokens into its document without the beginning of sequence
            token, as a window of an evaluation that does not open a text
            starts (MEMORY.md D-079). ``None`` resolves from the tokenizer:
            ``"staggered"`` where it begins every text with that token, since
            a tuning on ``"filter"`` alone was seen to fail on text that does
            not open with it, and ``"filter"`` elsewhere
            (:func:`~mround.pipeline.calibration.default_packing`, D-082).
            Recorded, resolved, with the corpus's hash. A mixed run's scoring
            pass reads the corpus by ``"filter"`` whatever this is.
        export_format: ``"mlx"``. GGUF is planned (ROADMAP.md Phase 4) and
            refused until then.
        quantized_inputs: Tune each block against the activations the already
            quantized blocks produced, rather than the original model's. On by
            default, which is MEMORY.md Q-001's answer. Exposed because turning
            it off halves activation memory, and whether that trade is worth
            making on a large model is a measurement this parameter exists to
            allow rather than a preference.
        holdout_batches: Calibration batches kept out of tuning and used only to
            judge whether tuning helped. Zero measures that judgement on the data
            being fit, which cannot see overfitting, and overfitting is the
            binding problem at low widths. See MEMORY.md D-028.
        per_layer_recipe: Under a mixed plan, give every layer the learning
            rate its own assigned width implies, and resolve the outlier rule
            from the narrowest width in each block, rather than resolving both
            once from ``bits``. Off by default, which is what every published
            mixed measurement but rows 47 and 187 to 192 was produced with; the
            last six, Qwen2.5-3B-Instruct at an average of 2.5, came out 0.43 to
            2.23 percent worse on each of three seeds, so off stays the rule.
            Ignored without ``average_bits``, since a uniform run has one width.
            MEMORY.md D-043.
        plan: A mixed run's allocation given rather than planned: the width of
            every block layer, keyed by the dotted paths the run record's
            ``assignments`` use. The scoring pass and the allocator are
            skipped, and the block loop tunes each layer at the width given,
            so that a run can be tuned at another planner's allocation, the
            reference's for one (MEMORY.md Q-016). Requires ``average_bits``,
            which the plan is reported against and which still sets the
            remainder's width; every width must be on ``candidate_bits``, and
            the plan must name every block layer a scored plan would cover
            and nothing else. Refused otherwise, the first two before the
            model loads. A diagnosis rather than a setting: nothing here
            checks that the plan is a good one, and its size is reported, not
            held to the budget.
        scale_init: How each group's scale is initialized. ``OBSERVED_RANGE``
            derives it from the group extremes; ``SEARCHED`` runs the v2 grid
            search per group, importance-weighted by the activations each
            channel actually sees, and tuning starts from the winner with the
            clipping coefficient reinterpreted as a multiplier on it. The
            search is what separates v2 from v1, and MEMORY.md D-028 is the
            evidence for why very low widths need it. Symmetric schemes only.
            ``None``, the default, resolves it from the narrowest width this run
            can assign: see :func:`default_scale_init`, and do not override it
            below 4 bits without reading D-030 first.
        min_block_coverage: Refuse before tuning when the group size can reach
            less than this share of the block stack. Zero permits any coverage,
            for the caller who really does want a mostly dense checkpoint.
        scoring_samples: Sequences drawn for the mixed precision scoring pass,
            or ``None`` for ``SENSITIVITY_SAMPLES``. Ignored without
            ``average_bits``.
        scoring_seq_len: Tokens per scoring sequence, or ``None`` for
            ``SENSITIVITY_SEQ_LEN``. Ignored without ``average_bits``. Both
            defaults are the budget of every mixed head to head from ledger
            row 38 on, not the reference's own 16 by 256, which they were
            until D-031 measured the difference at 4.70 percent (the August
            mixed results, rows 15 to 26, and row 32 were scored at it).
        scoring_batch_size: Sequences per scoring batch, or ``None`` to derive
            it from the budget at a fixed token count per batch. Overriding it
            is for reproducing a measurement taken before that derivation
            existed; raising it raises the scoring peak in proportion, and the
            run that prompted the derivation asked a 32 GB machine for 52 GB.
        seed: Calibration sampling seed, or ``None`` for the corpus default,
            which is the reference's 42. The seed is part of the corpus content
            hash, so a different one shows up in the run configuration rather
            than silently. Exposed for the repeat the results ask for: learned
            rounding's spread across seeds runs to tens of percent at low
            widths, so a single-seed gap is a reading rather than a result.
        memory_budget: Bytes the run may be predicted to reach, or ``None``
            for 85 percent of this Mac's memory
            (:data:`mround.planner.memory.BUDGET_SHARE`). The peak is
            predicted from the model's configuration before anything is
            loaded, and for a Hub model before its weights are downloaded
            (:func:`predict_memory`); a run predicted past the budget is
            refused with the figure, the stage that sets it and the fewest
            ``TuningConfig.micro_batches`` that would fit. The prediction is
            printed and recorded in ``mround_run.json`` whatever it says.
        memory_check: Refuse a run predicted past the budget. ``False`` still
            predicts and records, and runs anyway, for the caller who has
            measured the machine or is measuring the rule itself.

    Returns:
        Where the checkpoint went and what the run measured.

    Raises:
        PlatformError: If the host is not a supported Apple Silicon Mac.
        SchemeError: If the requested scheme is malformed, or ``plan`` is
            given without ``average_bits``, with a width off ``candidate_bits``
            or over layers other than the ones a scored plan would cover.
        ArchitectureError: If the model cannot be loaded or walked.
        CalibrationError: If the corpus cannot be built, ``packing`` names
            none of its values, or ``holdout_batches`` is negative.
        UnsupportedSchemeError: If ``export_format`` cannot represent the scheme
            faithfully, or if a requested feature is not implemented yet.
        MemoryBudgetError: If the run is predicted to need more memory than
            ``memory_budget`` and ``memory_check`` is on.
        ValueError: If ``memory_budget`` is not a positive number of bytes.
    """
    _require_supported_host()

    import json  # noqa: PLC0415

    from mround.formats.mlx_export import require_mlx_representable  # noqa: PLC0415
    from mround.pipeline.calibration import (  # noqa: PLC0415
        DEFAULT_CORPUS,
        DEFAULT_SEED,
        build_calibration_set,
    )
    from mround.pipeline.device import reset_peak_memory  # noqa: PLC0415
    from mround.pipeline.loader import load_model, require_positions  # noqa: PLC0415
    from mround.pipeline.runner import QuantizationRunner  # noqa: PLC0415
    from mround.planner.memory import RunShape  # noqa: PLC0415

    _refuse_unrunnable(export_format, holdout_batches, packing)
    _refuse_unusable_plan(plan, average_bits, candidate_bits)

    resolved, widths = _resolve_scheme(
        bits=bits,
        group_size=group_size,
        symmetry=symmetry,
        average_bits=average_bits,
        candidate_bits=candidate_bits,
        remainder_bits=remainder_bits,
        scheme=scheme,
        scale_init=scale_init,
    )
    tuning = tuning or TuningConfig()
    corpus = DEFAULT_CORPUS if calibration == "auto" else calibration
    destination = Path(output_dir)

    # Refused before the model is loaded, not after it is tuned. The exporter
    # applies the same check per layer at the end of the run, which is an hour
    # too late for a width or a group size MLX cannot represent.
    for width in sorted(widths):
        require_mlx_representable(dataclasses.replace(resolved, bits=width))

    # Predicted before anything is loaded, and for a Hub model before its
    # weights are downloaded: a run that would swap is refused here with what
    # would fit, rather than found out in the stage that does not fit, hours
    # in (ROAD-TO-1.0.md M5, mround/planner/memory.py).
    run_shape = RunShape.of(
        resolved,
        tuning,
        candidate_bits=candidate_bits if average_bits is not None else None,
        scoring_samples=scoring_samples,
        scoring_seq_len=scoring_seq_len,
        scoring_batch_size=scoring_batch_size,
        # Resolved by the shape, as the run resolves it, and read back from it
        # by everything below that acts on it.
        dense_remainder=dense_remainder,
    )
    if plan is not None:
        # A given plan skips the scoring pass, the stage that sets a mixed
        # run's peak, so the prediction is the block loop's at the widest
        # width the plan may assign.
        run_shape = dataclasses.replace(run_shape, mixed=False)
    config, memory = _check_memory_first(
        model, run_shape, budget=memory_budget, enforce=memory_check
    )
    # And how long it will take, on the machine the rule for time was fitted
    # on (ROAD-TO-1.0.md M2, mround/planner/timing.py), from the shape the
    # memory check read; said, never enforced.
    timing_args: dict[str, Any] = {
        "candidate_bits": candidate_bits if average_bits is not None else (),
        "per_layer_recipe": per_layer_recipe,
        "scoring_samples": scoring_samples,
        "scoring_seq_len": scoring_seq_len,
        "gradient_source": sensitivity_gradients,
    }
    timing = _predict_time(memory, run_shape, tuning, resolved.bits, **timing_args)

    reset_peak_memory()
    # Lazily: the block loop reads one block's weights at a time and releases
    # each block once it is quantized, so the model is never resident whole.
    bundle = load_model(model, lazy=True)
    _refuse_acting_predicate(bundle.model)
    require_positions(bundle.config, tuning.seq_len, what="calibration sequences")
    memory = _check_memory_loaded(
        bundle, config, memory, run_shape, budget=memory_budget, enforce=memory_check
    )
    if timing is None:
        timing = _predict_time(memory, run_shape, tuning, resolved.bits, **timing_args)

    _require_coverage(bundle, resolved, min_block_coverage)

    calibration_set = build_calibration_set(
        bundle.tokenizer,
        source=corpus,
        packing=_resolve_packing(bundle.tokenizer, packing),
        n_samples=tuning.n_samples,
        seq_len=tuning.seq_len,
        batch_size=tuning.batch_size,
        seed=DEFAULT_SEED if seed is None else seed,
    )

    # Mixed precision plans before any weight is touched: the scoring backward
    # needs the full-precision model, and the runner consumes the result as
    # per-layer overrides it already knew how to honor.
    scheme_overrides: dict[str, QuantScheme] | None = None
    plan_info: dict[str, Any] | None = None
    remainder_scheme = resolved
    if average_bits is not None and plan is not None:
        # Read off the layers' shapes alone, so the lazily loaded weights stay
        # on disk and the loop below reads them one block at a time as usual.
        scheme_overrides, plan_info = _given_plan(
            bundle,
            resolved,
            average_bits,
            candidate_bits,
            plan,
            expected_blocks=bundle.config.get("num_hidden_layers"),
            remainder_bits=remainder_bits,
        )
        remainder_scheme = dataclasses.replace(resolved, bits=int(plan_info["remainder_bits"]))
        print(f"  {plan_info['describe']}")
    elif average_bits is not None:
        scheme_overrides, plan_info = _plan_mixed(
            bundle,
            resolved,
            average_bits,
            candidate_bits,
            corpus,
            expected_blocks=bundle.config.get("num_hidden_layers"),
            gradient_source=sensitivity_gradients,
            remainder_bits=remainder_bits,
            scoring_samples=scoring_samples,
            scoring_seq_len=scoring_seq_len,
            scoring_batch_size=scoring_batch_size,
            seed=seed,
        )
        remainder_scheme = dataclasses.replace(resolved, bits=int(plan_info["remainder_bits"]))
        print(f"  {plan_info['describe']}")
        # The scoring backward read every weight, and they would stay resident
        # through the whole block loop: 5.4 GB more at a 3B model's first block
        # than a uniform run holds (log0151). A second lazy load gives the loop
        # the same weights from disk one block at a time, and the scored copy
        # goes with the first bundle.
        bundle = load_model(model, lazy=True)

    runner = QuantizationRunner(
        resolved,
        tuning,
        progress=_log_block,
        quantized_inputs=quantized_inputs,
        holdout_batches=holdout_batches,
        per_layer_recipe=per_layer_recipe,
    )
    summary, quantized = runner.run(
        bundle.model,
        calibration_set.batches,
        scheme_by_layer=scheme_overrides,
        expected_blocks=bundle.config.get("num_hidden_layers"),
    )

    dense, skipped, after_blocks, after_peak, after_seconds = _finish_checkpoint(
        bundle,
        destination,
        quantized,
        remainder_scheme,
        dense_remainder=run_shape.dense_remainder,
        model=model,
    )
    # The run's peak is the whole run's from here, the export included.
    summary = dataclasses.replace(
        summary,
        after_blocks=after_blocks,
        peak_memory_bytes=max(summary.peak_memory_bytes, after_peak),
    )
    storage = _storage(bundle, quantized, dense)
    config_path = destination / "mround_run.json"
    config_path.write_text(
        json.dumps(
            {
                "model": str(model),
                # The snapshot of a Hub repository the weights were read from,
                # from 2026-11-29; None for a local directory (D-072).
                "model_revision": bundle.revision,
                "scheme": dataclasses.asdict(resolved),
                # Resolved: what the run did, whether asked or the default.
                "dense_remainder": run_shape.dense_remainder,
                # Recorded because it changes how every block was tuned and
                # cannot be recovered from the weights (D-043).
                "per_layer_recipe": per_layer_recipe,
                # The same holds for the stream every block was tuned against
                # (Q-001), which an off run changes throughout.
                "quantized_inputs": quantized_inputs,
                "tuning": dataclasses.asdict(tuning),
                "calibration": {
                    "source": calibration_set.source,
                    # Resolved: what the run did, whether asked or the default.
                    "packing": str(calibration_set.packing),
                    "n_samples": calibration_set.n_samples,
                    "seq_len": calibration_set.seq_len,
                    "seed": calibration_set.seed,
                    "holdout_batches": holdout_batches,
                    "content_hash": calibration_set.content_hash,
                },
                "mixed": None
                if plan_info is None
                else {key: value for key, value in plan_info.items() if key != "describe"},
                # What the run was predicted to reach before it started, beside
                # what it reached under "result", so every run checks the rule.
                "memory_check": None if memory is None else memory.record(enforced=memory_check),
                # And how long it was predicted to take, beside "timing" below.
                "time_check": None if timing is None else timing.record(),
                "result": {
                    "blocks": len(summary.blocks),
                    "reverted": summary.reverted,
                    # The blocks handed a mask of their own rather than block
                    # zero's, from 2026-11-29 (D-070).
                    "own_arguments": list(summary.own_arguments),
                    # From 2026-12-01: the modules whose gated delta rule ran
                    # chunked while the blocks were tuned (MEMORY.md D-077).
                    "chunked_recurrences": list(summary.chunked_recurrences),
                    "mean_improvement": summary.mean_improvement,
                    "total_seconds": summary.total_seconds,
                    "peak_memory_bytes": summary.peak_memory_bytes,
                    # Where the peak was reached, stage by stage and block by
                    # block (runner.BlockResult.stage_peaks), from 2026-10-10.
                    "memory": summary.memory_record(),
                    # Where the time went, block by block, and the remainder
                    # and the export after the loop, which no run timed before
                    # 2026-11-13.
                    "timing": {**summary.timing_record(), "after_blocks_seconds": after_seconds},
                    "bits_per_weight": storage.bits_per_weight,
                    "stored_bytes": storage.stored_bytes,
                    "skipped": [list(entry) for entry in skipped],
                },
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return QuantizeResult(
        output_dir=destination,
        summary=summary,
        scheme_by_layer=summary.scheme_by_layer,
        config_path=config_path,
        storage=storage,
        skipped=tuple(sorted(skipped)),
        mixed=plan_info,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RoundToNearestResult:
    """What a round-to-nearest run produced.

    Attributes:
        output_dir: Where the checkpoint was written.
        scheme: The scheme applied uniformly.
        quantized: Module paths that were quantized.
        skipped: Module paths left dense, with the reason. Reported rather than
            counted, because "this model is 4-bit" is false in a way nobody can
            see if a large layer quietly opted out.
        bits_per_weight: Stored bits divided by original weights, counting
            everything the checkpoint has to hold: the packed codes, the scales
            and biases, and any tensor left dense. Always above the requested
            width, and the number that predicts the file size.
        stored_bytes: What the weights occupy on disk, as computed. Comparing it
            against the file actually written is a cheap check that the
            accounting and the writing agree.
        original_bytes: What they occupied before, for the compression ratio.
    """

    output_dir: Path
    scheme: QuantScheme
    quantized: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    bits_per_weight: float
    stored_bytes: int
    original_bytes: int

    @property
    def compression(self) -> float:
        """How much smaller the weights got."""
        return self.original_bytes / max(1, self.stored_bytes)

    def describe(self) -> str:
        """One line summarizing what actually happened."""
        return (
            f"{len(self.quantized)} modules at {self.scheme.bits} bits, "
            f"{len(self.skipped)} left dense, "
            f"{self.bits_per_weight:.2f} bits per weight overall "
            f"({self.compression:.2f}x smaller)"
        )


def quantize_round_to_nearest(
    model: str | Path,
    *,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    symmetry: Symmetry = Symmetry.SYMMETRIC,
    dense_remainder: bool = True,
) -> RoundToNearestResult:
    """Quantize a model without learning anything, and write a checkpoint.

    This is the baseline, not the method. It applies the observed range scale
    computation and the same rounding rule as the full pipeline with the
    learned quantities held at their initial values, which is exactly
    round-to-nearest. Its purpose is to be the number learned rounding has to
    beat, measured on the same model with the same export path. At 4 bits and
    above :func:`quantize`'s own default starts from the same scales, so an
    improvement is attributable to the learning; below 4 bits it starts from
    searched scales (D-046) and the gap includes the search, as it does at any
    width for a run given ``scale_init="searched"``.

    It needs no calibration data and no block loop.

    Args:
        model: Hugging Face repository id or local path.
        output_dir: Where to write the result.
        bits: Uniform bit width.
        group_size: Weights sharing one scale, along the input dimension.
        symmetry: Signed or unsigned code range.
        dense_remainder: Round only the linear layers inside the transformer
            blocks, the ones :func:`quantize`'s block loop tunes, and leave
            every tensor outside them at the model's own precision, as a
            uniform :func:`quantize` run does by default, so that this is its
            baseline, rounding the same tensors (MEMORY.md D-054, D-080).
            ``False`` rounds the tensors outside the blocks too, as a run given
            ``dense_remainder=False`` does.

    Returns:
        Where the checkpoint went, and what was and was not quantized.

    Raises:
        PlatformError: If the host is not a supported Apple Silicon Mac.
        ArchitectureError: If the model cannot be loaded, is already quantized,
            or needs handling MRound does not yet have.
        UnsupportedSchemeError: If the scheme has no MLX representation.
    """
    _require_supported_host()

    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.formats.mlx_export import require_mlx_representable  # noqa: PLC0415
    from mround.pipeline.device import reset_peak_memory  # noqa: PLC0415
    from mround.pipeline.loader import load_model  # noqa: PLC0415

    scheme = QuantScheme(bits=bits, group_size=group_size, symmetry=symmetry)
    require_mlx_representable(scheme)
    destination = Path(output_dir)
    reset_peak_memory()
    bundle = load_model(model)
    _refuse_acting_predicate(bundle.model)

    quantized: dict[str, QuantizedLayer] = {}
    skipped: list[tuple[str, str]] = []
    inside = _block_linear_paths(bundle) if dense_remainder else None
    outside: set[str] = set()
    if inside is not None:
        from mround.pipeline.blocks import iter_quantizable_modules  # noqa: PLC0415

        outside = {
            path for path, _, _ in iter_quantizable_modules(bundle.model, group_size=group_size)
        } - inside
    for path, layer, reason in _round_to_nearest_layers(bundle, scheme, skip=outside):
        if layer is None:
            skipped.append((path, reason))
        else:
            quantized[path] = layer
    if inside is not None:
        # Reported as skips with their reason, as a run with the same flag
        # reports its remainder, so the two checkpoints say the same thing.
        skipped.extend(
            (path, reason)
            for path, _, reason in _round_to_nearest_layers(bundle, scheme, skip=inside, dense=True)
        )

    if not quantized:
        msg = (
            f"nothing in {model!r} could be quantized at group_size={group_size}. "
            f"Every candidate module failed the divisibility check."
        )
        raise ArchitectureError(msg)

    dense = _write_checkpoint(bundle, destination, quantized)
    storage = _storage(bundle, quantized, dense)
    return RoundToNearestResult(
        output_dir=destination,
        scheme=scheme,
        quantized=tuple(sorted(quantized)),
        skipped=tuple(sorted(skipped)),
        bits_per_weight=storage.bits_per_weight,
        stored_bytes=storage.stored_bytes,
        original_bytes=storage.original_bytes,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class KeptRemainderResult:
    """What :func:`keep_remainder_dense` wrote.

    Attributes:
        output_dir: Where the checkpoint was written.
        source: The checkpoint its block layers were read from.
        config_path: Its run record: the source's, with what describes the
            checkpoint changed and how it was made under ``kept_remainder``.
        storage: What it costs, counting everything it holds.
        skipped: Module paths left dense, with the reason.
        blocks: The block layers carried over from the source.
    """

    output_dir: Path
    source: Path
    config_path: Path
    storage: Storage
    skipped: tuple[tuple[str, str], ...]
    blocks: int

    def describe(self) -> str:
        """One line summarizing what actually happened."""
        return (
            f"{self.blocks} block layers carried over, {len(self.skipped)} left dense, "
            f"{self.storage.bits_per_weight:.2f} bits per weight overall "
            f"({self.storage.compression:.2f}x smaller)"
        )


def keep_remainder_dense(
    checkpoint: str | Path,
    *,
    output_dir: str | Path,
    model: str | Path | None = None,
) -> KeptRemainderResult:
    """Write a checkpoint's tensors outside its blocks dense, without tuning again.

    A run's blocks do not depend on what it does with the tensors outside its
    block loop: it rounds them, or keeps them, after the loop has tuned every
    block, and the embedding the loop reads is the original's either way. So a
    uniform checkpoint made with them rounded, by ``dense_remainder=False`` or
    by any uniform run before 2026-12-03 (MEMORY.md D-019), holds every block
    layer that a run at today's default would tune. This writes the checkpoint
    that run would have written (D-080): its block layers read back out of the
    source exactly as they were stored, and everything else from the original
    model.

    Args:
        checkpoint: A directory :func:`quantize` wrote, with its
            ``mround_run.json``.
        output_dir: Where to write the result, which is not ``checkpoint``.
        model: Where to read the original model, or ``None`` for where the
            run record says the run read it. A Hub snapshot other than the one
            the run read is refused.

    Returns:
        Where the checkpoint went, and what it holds.

    Raises:
        PlatformError: If the host is not a supported Apple Silicon Mac.
        ExportError: If ``checkpoint`` has no run record, or its run was mixed,
            asymmetric or already kept these tensors dense, its weights are
            not what that run would store, ``model`` is another snapshot, or
            ``output_dir`` is ``checkpoint`` itself.
        ArchitectureError: If the model cannot be loaded or walked.
    """
    _require_supported_host()

    import json  # noqa: PLC0415
    from datetime import UTC, datetime  # noqa: PLC0415

    from mround.exceptions import ExportError  # noqa: PLC0415
    from mround.pipeline.device import reset_peak_memory  # noqa: PLC0415
    from mround.pipeline.loader import load_model  # noqa: PLC0415

    source = Path(checkpoint)
    destination = Path(output_dir)
    record_path = source / "mround_run.json"
    if not record_path.is_file():
        msg = f"{source} has no mround_run.json, so nothing says how its blocks were made"
        raise ExportError(msg)
    if destination.resolve() == source.resolve():
        msg = f"the checkpoint is read from {source} as it is written, so it cannot go there"
        raise ExportError(msg)
    run: dict[str, Any] = json.loads(record_path.read_text(encoding="utf-8"))
    scheme = _recorded_scheme(run, source)

    started = time.perf_counter()
    reset_peak_memory()
    # Lazily: the block layers come from the source, and the original's own
    # weights for them are never read.
    bundle = load_model(model if model is not None else run["model"], lazy=True)
    recorded = run.get("model_revision")
    if recorded is not None and bundle.revision is not None and bundle.revision != recorded:
        msg = (
            f"{source} was tuned from snapshot {recorded}, and {bundle.source} is "
            f"now at {bundle.revision}: its blocks would sit beside another "
            f"model's embeddings"
        )
        raise ExportError(msg)

    quantized = _stored_block_layers(bundle, source, scheme)
    dense, skipped, stages, peak, seconds = _finish_checkpoint(
        bundle,
        destination,
        quantized,
        scheme,
        dense_remainder=True,
        model=model if model is not None else run["model"],
    )
    storage = _storage(bundle, quantized, dense)
    before = run.get("result") or {}
    config_path = destination / "mround_run.json"
    config_path.write_text(
        json.dumps(
            {
                **run,
                "dense_remainder": True,
                # The tuning run's measurements stand, since they are its own;
                # what describes the checkpoint is this one's.
                "result": {
                    **before,
                    "bits_per_weight": storage.bits_per_weight,
                    "stored_bytes": storage.stored_bytes,
                    "skipped": [list(entry) for entry in skipped],
                },
                "kept_remainder": {
                    "from": str(source),
                    "model": str(model) if model is not None else None,
                    "recorded": datetime.now(UTC).isoformat(timespec="seconds"),
                    "block_layers": len(quantized),
                    "seconds": round(time.perf_counter() - started, 1),
                    "stage_seconds": seconds,
                    "peak_memory_bytes": peak,
                    "memory": stages,
                    # What the source held of the same, for the comparison.
                    "rounded": {
                        "bits_per_weight": before.get("bits_per_weight"),
                        "stored_bytes": before.get("stored_bytes"),
                        "skipped": before.get("skipped"),
                    },
                },
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return KeptRemainderResult(
        output_dir=destination,
        source=source,
        config_path=config_path,
        storage=storage,
        skipped=tuple(sorted(skipped)),
        blocks=len(quantized),
    )


def _recorded_scheme(run: Mapping[str, Any], source: Path) -> QuantScheme:
    """The one scheme a uniform run's record says every layer of it took.

    Raises:
        ExportError: If the run was mixed, asymmetric or already kept the
            tensors outside its blocks dense.
    """
    from mround.exceptions import ExportError  # noqa: PLC0415

    if run.get("mixed"):
        msg = (
            f"{source} is a mixed run's, whose tensors outside the blocks take the "
            f"width its plan gives them (D-034); only a uniform run's are kept"
        )
        raise ExportError(msg)
    if run.get("dense_remainder"):
        msg = f"{source} already keeps the tensors outside its blocks dense"
        raise ExportError(msg)
    recorded = run.get("scheme") or {}
    scheme = QuantScheme(
        bits=int(recorded["bits"]),
        group_size=int(recorded["group_size"]),
        symmetry=Symmetry(recorded["symmetry"]),
        scale_init=ScaleInit(recorded["scale_init"]),
    )
    if scheme.symmetry is not Symmetry.SYMMETRIC:
        # A stored zero point is a bias divided by a rounded scale, which
        # need not give back the bias exactly; a symmetric layer's offset is
        # fixed, so its stored tensors are read back bit for bit.
        msg = f"{source} is asymmetric, whose zero points cannot be read back exactly"
        raise ExportError(msg)
    return scheme


def _stored_block_layers(
    bundle: ModelBundle, source: Path, scheme: QuantScheme
) -> dict[str, QuantizedLayer]:
    """Every block layer ``source`` stores, as the run handed it to the export.

    The codes are unpacked and the fixed offset taken off them, and the scale
    is the stored one, which the export writes as it is: so the export writes
    each of these layers' three tensors back bit for bit. A layer whose stored
    biases are not what its scales imply under ``scheme`` is refused, since it
    would not be.

    Raises:
        ExportError: If the source stores no block layer, or one whose tensors
            are not what a symmetric export at ``scheme`` writes.
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.exceptions import ExportError  # noqa: PLC0415
    from mround.formats.mlx_export import QuantizedLayer, narrow_codes, to_affine  # noqa: PLC0415
    from mround.formats.packing import unpack_codes  # noqa: PLC0415

    stored: dict[str, Any] = {}
    for weights in sorted(source.glob("model*.safetensors")):
        stored.update(mx.load(str(weights)))
    offset = 2 ** (scheme.bits - 1)
    layers: dict[str, QuantizedLayer] = {}
    for path in sorted(_block_linear_paths(bundle)):
        if f"{path}.scales" not in stored:
            # A layer the run left dense, whose last dimension the group size
            # does not divide; the export reports it as it did.
            continue
        packed, scales = stored[f"{path}.weight"], stored[f"{path}.scales"]
        rows, groups = scales.shape
        codes = unpack_codes(packed, groups * scheme.group_size, scheme.bits).astype(mx.int32)
        codes = narrow_codes((codes - offset).reshape(rows, groups, scheme.group_size), scheme)
        scale = scales.reshape(rows, groups, 1)
        _, biases = to_affine(scale, None, scheme, dtype=scales.dtype)
        if not mx.array_equal(biases.reshape(rows, groups), stored[f"{path}.biases"]).item():
            msg = (
                f"{source}: {path}'s biases are not what a symmetric {scheme.bits} bit "
                f"export writes beside its scales"
            )
            raise ExportError(msg)
        mx.eval(codes, scale)
        layers[path] = QuantizedLayer(codes, scale, None, scheme)
    if not layers:
        msg = f"{source} stores none of the block layers of {bundle.source}"
        raise ExportError(msg)
    return layers


def plan_mixed_precision(
    model: str | Path,
    average_bits: float,
    candidate_bits: Sequence[int] = (2, 3, 4),
    *,
    bits: int = 4,
    group_size: int = 64,
    symmetry: Symmetry | str = Symmetry.SYMMETRIC,
    scale_init: ScaleInit | str | None = None,
    scheme: QuantScheme | None = None,
    calibration: str = "auto",
    sensitivity_gradients: str = "auto",
    remainder_bits: int | None = None,
    scoring_samples: int | None = None,
    scoring_seq_len: int | None = None,
    scoring_batch_size: int | None = None,
    seed: int | None = None,
    memory_budget: int | None = None,
    memory_check: bool = True,
) -> dict[str, Any]:
    """Score and allocate, and stop there. Nothing is tuned and nothing written.

    The allocation is the whole of what a scoring budget can change. Tuning
    that follows it is deterministic given the plan, the calibration set, and
    the seed, so two runs whose allocations agree produce the same checkpoint
    and cannot differ in perplexity. That makes this the cheap half of any
    experiment about scoring: plan at the new budget, compare the assignments
    against a run already on disk, and only pay for the block loop if they
    moved. On Qwen2.5-0.5B that is the scoring pass alone, 323 to 388 seconds
    (rows 39 to 47), instead of a run of 3,706 to 4,693 seconds.

    Args:
        model: Hugging Face repository id or a local checkpoint directory.
        average_bits: Target average of code bits per weight.
        candidate_bits: Widths the allocator may choose between.
        bits: Width of the base scheme, which only supplies the properties the
            candidates share; the allocator overrides the width itself.
        group_size: Weights sharing one scale.
        symmetry: Signed or unsigned code range.
        scale_init: How each group's scale starts. ``None``, the default,
            resolves it from the narrowest width the plan can assign, exactly
            as :func:`quantize` does (D-046), so a plan and the run it
            predicts score the same grid.
        scheme: A complete scheme, overriding the four fields above.
        calibration: Corpus identifier, or ``"auto"`` for the project default.
        sensitivity_gradients: ``"auto"``, the default, ``"widest"`` or
            ``"own_width"``; see :func:`quantize`.
        remainder_bits: Width for the tensors outside the block stack, or
            ``None`` for the supported width nearest the average.
        scoring_samples: Sequences drawn for scoring, or ``None`` for
            ``SENSITIVITY_SAMPLES``.
        scoring_seq_len: Tokens per scoring sequence, or ``None`` for
            ``SENSITIVITY_SEQ_LEN``. Both defaults are the budget of every
            mixed head to head from ledger row 38 on, not the reference's own,
            which they were until D-031 measured the difference at 4.70
            percent (the August mixed results, rows 15 to 26, and row 32 were
            scored at it).
        scoring_batch_size: Sequences per scoring batch, or ``None`` to derive
            it from the budget at a fixed token count per batch.
        seed: Calibration seed.
        memory_budget: As :func:`quantize` takes it, held to the scoring
            pass, which is all this runs.
        memory_check: As :func:`quantize` takes it.

    Returns:
        The same plain-data summary a mixed :func:`quantize` records under
        ``mixed``, including the per layer ``assignments``, and the scoring
        pass's predicted peak under ``memory_check``.

    Raises:
        PlatformError: If the host is not a supported Apple Silicon Mac.
        ArchitectureError: If the model cannot be loaded or planned.
        SchemeError: If the average lies outside the candidate range, or
            ``scoring_batch_size`` is below 1.
        MemoryBudgetError: If the scoring pass is predicted to need more
            memory than ``memory_budget`` and ``memory_check`` is on.
    """
    _require_supported_host()

    from mround.pipeline.calibration import DEFAULT_CORPUS  # noqa: PLC0415
    from mround.pipeline.device import reset_peak_memory  # noqa: PLC0415
    from mround.pipeline.loader import load_model  # noqa: PLC0415
    from mround.planner.memory import RunShape  # noqa: PLC0415

    # The same resolution as ``quantize``: one scale initialization covers
    # every layer, so it keys on the narrowest width the plan can assign.
    widths = {scheme.bits if scheme is not None else bits}
    widths.update(int(width) for width in candidate_bits)
    if remainder_bits is not None:
        widths.add(int(remainder_bits))
    resolved = scheme or QuantScheme(
        bits=bits,
        group_size=group_size,
        symmetry=Symmetry(symmetry),
        scale_init=(
            default_scale_init(min(widths), Symmetry(symmetry))
            if scale_init is None
            else ScaleInit(scale_init)
        ),
    )
    # The scoring pass alone, which is all of what this runs: it reads every
    # weight, so its prediction holds the whole model (mround/planner/memory.py).
    run_shape = RunShape.of(
        resolved,
        TuningConfig(),
        candidate_bits=candidate_bits,
        scoring_samples=scoring_samples,
        scoring_seq_len=scoring_seq_len,
        scoring_batch_size=scoring_batch_size,
    )
    scoring = {"scoring"}
    config, memory = _check_memory_first(
        model, run_shape, budget=memory_budget, enforce=memory_check, stages=scoring
    )
    reset_peak_memory()
    bundle = load_model(model)
    _refuse_acting_predicate(bundle.model)
    memory = _check_memory_loaded(
        bundle,
        config,
        memory,
        run_shape,
        budget=memory_budget,
        enforce=memory_check,
        stages=scoring,
    )
    _, info = _plan_mixed(
        bundle,
        resolved,
        average_bits,
        candidate_bits,
        DEFAULT_CORPUS if calibration == "auto" else calibration,
        expected_blocks=bundle.config.get("num_hidden_layers"),
        gradient_source=sensitivity_gradients,
        remainder_bits=remainder_bits,
        scoring_samples=scoring_samples,
        scoring_seq_len=scoring_seq_len,
        scoring_batch_size=scoring_batch_size,
        seed=seed,
    )
    if memory is not None:
        info["memory_check"] = memory.record(enforced=memory_check)
    return info


def predict_memory(
    model: str | Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    symmetry: Symmetry = Symmetry.SYMMETRIC,
    average_bits: float | None = None,
    candidate_bits: Sequence[int] = (2, 3, 4),
    remainder_bits: int | None = None,
    dense_remainder: bool | None = None,
    scoring_samples: int | None = None,
    scoring_seq_len: int | None = None,
    scoring_batch_size: int | None = None,
    scheme: QuantScheme | None = None,
    tuning: TuningConfig | None = None,
    scale_init: ScaleInit | str | None = None,
    memory_budget: int | None = None,
) -> MemoryCheck:
    """Predict the peak memory of the run :func:`quantize` would make, and stop.

    Reads the model's configuration and nothing else: a local directory's
    ``config.json``, or the one file fetched from the Hub, so a 7B's 15 GB
    are not downloaded to learn that its run will not fit. The arguments are
    :func:`quantize`'s and resolve as they do there, the scale initialization
    included. Nothing here needs MLX or a Mac; without one the budget is
    ``memory_budget`` or nothing, since only MLX can say how much memory this
    machine has.

    The prediction is the rule of :mod:`mround.planner.memory`, a fit to
    measured runs: exact to the megabyte for what the block loop holds between
    its stages, within a percent on the peak of every run it was fitted on,
    and checked by every run since, which records it beside what it measured.

    Args:
        model: Hugging Face repository id or local path.
        bits: As :func:`quantize` takes it.
        group_size: As :func:`quantize` takes it.
        symmetry: As :func:`quantize` takes it.
        average_bits: As :func:`quantize` takes it; a mixed run is predicted
            with its scoring pass.
        candidate_bits: As :func:`quantize` takes it.
        remainder_bits: As :func:`quantize` takes it.
        dense_remainder: As :func:`quantize` takes it, and resolved as it
            resolves it; a remainder left dense is not rounded, so it holds
            nothing of its own.
        scoring_samples: As :func:`quantize` takes it.
        scoring_seq_len: As :func:`quantize` takes it.
        scoring_batch_size: As :func:`quantize` takes it.
        scheme: As :func:`quantize` takes it.
        tuning: As :func:`quantize` takes it; ``micro_batches`` is what the
            prediction most often moves.
        scale_init: As :func:`quantize` takes it.
        memory_budget: Bytes the run may reach, or ``None`` for 85 percent of
            this Mac's memory, or for no budget where the memory is unknown.

    Returns:
        The prediction stage by stage, the budget, whether the run fits, and
        the fewest ``micro_batches`` that would make it fit when it does not.
        ``describe()`` says it in a line and ``explain()`` says what to change.

    Raises:
        ArchitectureError: If the configuration cannot be read, or describes
            something other than a dense decoder the rule can read.
        SchemeError: If the requested scheme is malformed.
        ValueError: If ``memory_budget`` is not a positive number of bytes.
    """
    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.pipeline.loader import read_config  # noqa: PLC0415
    from mround.planner.memory import ModelShape, RunShape, check_memory  # noqa: PLC0415

    resolved, _ = _resolve_scheme(
        bits=bits,
        group_size=group_size,
        symmetry=symmetry,
        average_bits=average_bits,
        candidate_bits=candidate_bits,
        remainder_bits=remainder_bits,
        scheme=scheme,
        scale_init=scale_init,
    )
    config = read_config(model)
    shape = ModelShape.from_config(config)
    if shape is None:
        msg = (
            f"{model!r} does not describe a dense decoder the memory rule can read "
            f"(model_type {config.get('model_type')!r}), so nothing can be predicted for it"
        )
        raise ArchitectureError(msg)
    run = RunShape.of(
        resolved,
        tuning or TuningConfig(),
        candidate_bits=candidate_bits if average_bits is not None else None,
        scoring_samples=scoring_samples,
        scoring_seq_len=scoring_seq_len,
        scoring_batch_size=scoring_batch_size,
        dense_remainder=dense_remainder,
    )
    return check_memory(shape, run, budget=memory_budget, device=_device_memory())


# ---------------------------------------------------------------------------
# Shared between the two entry points. Kept here rather than in the pipeline
# layer because they are about assembling a deliverable, not about quantizing.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class Storage:
    """What a checkpoint costs, counting everything it has to hold.

    Attributes:
        bits_per_weight: Stored bits divided by original weights. Always above
            the requested width, and the number that predicts the file size.
        stored_bytes: What the weights occupy, as computed. Comparing it against
            the file actually written is a cheap check that the accounting and
            the writing agree.
        original_bytes: What they occupied before.
    """

    bits_per_weight: float
    stored_bytes: int
    original_bytes: int

    @property
    def compression(self) -> float:
        """How much smaller the weights got."""
        return self.original_bytes / max(1, self.stored_bytes)


def _storage(
    bundle: ModelBundle,
    quantized: Mapping[str, QuantizedLayer],
    dense: Mapping[str, Any],
) -> Storage:
    """Account for every bit the checkpoint stores.

    The scales and biases are part of the checkpoint, not overhead to be netted
    out. One pair of them per group, at the model's dtype, and without them the
    codes are meaningless. Counting only the codes reports 4.00 for a 4-bit model
    that is really 4.50, which is the kind of number that ends up in a comparison
    table.

    Width is taken per layer rather than from one scheme, so this stays correct
    when mixed precision makes them differ.
    """
    dtype_bits = 16 if str(bundle.dtype).endswith(("float16", "bfloat16")) else 32
    code_bits = sum(int(layer.codes.size) * layer.scheme.bits for layer in quantized.values())
    groups = sum(
        int(layer.codes.shape[0]) * int(layer.codes.shape[1]) for layer in quantized.values()
    )
    quantized_weights = sum(int(layer.codes.size) for layer in quantized.values())
    dense_weights = sum(int(array.size) for array in dense.values())

    stored_bits = (
        code_bits  # packed codes
        + 2 * groups * dtype_bits  # scales and biases
        + dense_weights * dtype_bits  # whatever stayed dense
    )
    total_weights = quantized_weights + dense_weights
    return Storage(
        bits_per_weight=stored_bits / total_weights,
        stored_bytes=stored_bits // 8,
        original_bytes=total_weights * dtype_bits // 8,
    )


def _resolve_scheme(
    *,
    bits: int,
    group_size: int,
    symmetry: Symmetry,
    average_bits: float | None,
    candidate_bits: Sequence[int],
    remainder_bits: int | None,
    scheme: QuantScheme | None,
    scale_init: ScaleInit | str | None,
) -> tuple[QuantScheme, set[int]]:
    """The scheme a run resolves to, and every width it can assign.

    Every width, not just ``bits``: a mixed run reaches widths ``bits`` alone
    does not name, the candidates and the remainder included, and two things
    have to see all of them, the representability check and the scale
    initialization. Shared by :func:`quantize` and :func:`predict_memory`, so
    that a prediction is of the run that would be made.
    """
    widths = {scheme.bits if scheme is not None else bits}
    if average_bits is not None:
        widths.update(int(width) for width in candidate_bits)
        if remainder_bits is not None:
            widths.add(int(remainder_bits))

    resolved = scheme or QuantScheme(
        bits=bits,
        group_size=group_size,
        symmetry=symmetry,
        scale_init=(
            default_scale_init(min(widths), symmetry)
            if scale_init is None
            else ScaleInit(scale_init)
        ),
    )
    return resolved, widths


def _device_memory() -> int:
    """This Mac's memory in bytes, or zero where MLX is absent or will not say."""
    try:
        from mround.pipeline.device import device_memory  # noqa: PLC0415
    except ImportError:
        return 0
    return device_memory()


def _check_memory_first(
    model: str | Path,
    run: RunShape,
    *,
    budget: int | None,
    enforce: bool,
    stages: Collection[str] | None = None,
) -> tuple[dict[str, Any] | None, MemoryCheck | None]:
    """The check before the load, from the configuration alone.

    Returns:
        The configuration, or ``None`` when it cannot be read before the
        load, and the check made from it. An unreadable configuration leaves
        the check to the one the loader reads (:func:`_check_memory_loaded`),
        which costs the download the check exists to save and nothing else:
        a name the Hub does not know then fails in the loader, with the
        loader's own message.

    Raises:
        MemoryBudgetError: If the run does not fit and ``enforce`` is on.
    """
    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.pipeline.loader import read_config  # noqa: PLC0415

    try:
        config = read_config(model)
    except ArchitectureError:
        return None, None
    return config, _check_memory(config, run, budget=budget, enforce=enforce, stages=stages)


def _check_memory(
    config: Mapping[str, Any],
    run: RunShape,
    *,
    budget: int | None,
    enforce: bool,
    stages: Collection[str] | None = None,
    dtype_bytes: int | None = None,
) -> MemoryCheck | None:
    """Predict a run's peak, say it, and refuse the run when it does not fit.

    Returns:
        The check, or ``None`` when the configuration does not describe a
        model the rule can read, such as a mixture of experts: nothing is
        predicted rather than something wrong, and the run goes ahead as it
        did before the check existed.

    Raises:
        MemoryBudgetError: If the run does not fit and ``enforce`` is on.
    """
    from mround.exceptions import MemoryBudgetError  # noqa: PLC0415
    from mround.planner.memory import ModelShape, check_memory  # noqa: PLC0415

    shape = ModelShape.from_config(config)
    if shape is None:
        print("  memory: not predicted, the rule reads dense decoders only", flush=True)
        return None
    if dtype_bytes is not None:
        shape = dataclasses.replace(shape, dtype_bytes=dtype_bytes)
    check = check_memory(shape, run, budget=budget, device=_device_memory(), stages=stages)
    print(f"  {check.describe()}", flush=True)
    if enforce and not check.fits:
        raise MemoryBudgetError(check.explain())
    return check


def _check_memory_loaded(
    bundle: ModelBundle,
    config: Mapping[str, Any] | None,
    memory: MemoryCheck | None,
    run: RunShape,
    *,
    budget: int | None,
    enforce: bool,
    stages: Collection[str] | None = None,
) -> MemoryCheck | None:
    """The check again, against what was loaded, where the first could not see it.

    Done when the configuration could not be read before the load, and when
    the weights loaded at a width other than the one the configuration names,
    which moves every weight sized term. :func:`quantize` loads lazily, so
    even there a refusal comes before any weight is read and any of the run's
    hours are spent.
    """
    loaded = int(getattr(bundle.dtype, "size", 0) or 0) or None
    if config is not None and (
        memory is None or loaded is None or loaded == memory.prediction.model.dtype_bytes
    ):
        return memory
    return _check_memory(
        bundle.config, run, budget=budget, enforce=enforce, stages=stages, dtype_bytes=loaded
    )


def _predict_time(
    memory: MemoryCheck | None,
    run: RunShape,
    tuning: TuningConfig,
    bits: int,
    *,
    candidate_bits: Sequence[int],
    per_layer_recipe: bool,
    scoring_samples: int | None,
    scoring_seq_len: int | None,
    gradient_source: str,
) -> TimePrediction | None:
    """Predict the run's time from the shape the memory check read, and say it.

    Returns:
        The prediction, or ``None`` when there is no shape to read, where the
        memory check said so already.

    Raises:
        SchemeError: If a mixed run names a scoring gradient source that
            does not exist, which the planner would refuse later.
    """
    from mround.planner.timing import predict_run_time  # noqa: PLC0415

    if memory is None:
        return None
    prediction = predict_run_time(
        memory.prediction.model,
        run,
        tuning,
        bits,
        candidate_bits=candidate_bits,
        per_layer_recipe=per_layer_recipe,
        scoring_samples=scoring_samples,
        scoring_seq_len=scoring_seq_len,
        gradient_source=gradient_source,
    )
    print(f"  {prediction.describe()}", flush=True)
    return prediction


def _refuse_acting_predicate(model: Any) -> None:
    """Refuse, right after loading, a model whose own quantization predicate acts.

    The walk that rounds the remainder refuses it too, but that walk comes
    after the block loop, so a model that reached it would have spent its
    whole tuning first (MEMORY.md D-068).

    Raises:
        ArchitectureError: From
            :func:`mround.pipeline.blocks.refuse_acting_predicate`.
    """
    from mround.pipeline.blocks import refuse_acting_predicate  # noqa: PLC0415

    refuse_acting_predicate(model)


def _log_block(result: BlockResult) -> None:
    """Print one line per block, because silence during a long run reads as a hang."""
    print(result.describe())


def _log_scoring(step: ScoringProgress) -> None:
    """Print one line per scoring pass, for the same reason, flushed.

    Flushed because this one is often watched through a redirect: log0059 is a
    scoring pass that was reported as stuck while it was running, and a line
    sitting in a block buffer would have looked exactly the same.
    """
    print(step.describe(), flush=True)


def _plan_mixed(
    bundle: ModelBundle,
    base: QuantScheme,
    average_bits: float,
    candidate_bits: Sequence[int],
    corpus: str,
    *,
    expected_blocks: int | None,
    gradient_source: str = "auto",
    remainder_bits: int | None = None,
    scoring_samples: int | None = None,
    scoring_seq_len: int | None = None,
    scoring_batch_size: int | None = None,
    seed: int | None = None,
) -> tuple[dict[str, QuantScheme], dict[str, Any]]:
    """Score, allocate, and return per-layer schemes plus what was decided.

    The procedure is DOCUMENTATION.md 1.5's: the gradients from one causal-LM
    backward per batch at the widest candidate (D-034) or from one per width
    on the model quantized at that width, the reference's procedure, chosen by
    the size of what is scored unless the caller names one
    (``gradient_source``, D-053), the cancellation-free DeltaLoss per layer,
    and the exact allocator under the budget the average implies. The scoring
    draw comes from the same corpus and seed as the main calibration, so the
    plan's identity is fixed by the run configuration alone.

    **The scoring size is an argument, and its default is the measured one.**
    D-031 first took the reference's own 16 sequences of 256 tokens; the
    reference then began warning that this is too small once a 2 bit option is
    on the menu ("consider nsamples>=128 and seqlen>=1024"), and D-031 amended
    measured the difference at 4.70 percent on the same model, seed and
    reference checkpoint (ledger rows 32 and 38). The defaults are therefore
    ``SENSITIVITY_SAMPLES`` and ``SENSITIVITY_SEQ_LEN``, 128 by 1024, which is
    what every published mixed row from row 38 onwards used. The gradient
    passes are linear in the product, thirty two times the tokens of the
    reference's default, while the scale search and the perturbations are
    not: with the token constant batch below the pass is 6 to 10 percent of a
    run rather than the 41 percent the fixed batch cost.

    **The batch size follows from the budget rather than standing still.** It
    was a hard coded 8, which at 256 tokens is 2048 tokens per batch and at
    1024 tokens is four times the largest activation in a causal LM backward,
    the logits, on top of the resident model copies D-036 already accounts for.
    A 0.5B mixed run peaked at 17.14 GB at the former 16 by 256 budget and
    peaks at 19.28 GB at the current one in batches of 2 (log0061); the same
    run in batches of 8 by 1024 stopped making visible progress on a 32 GB
    machine (log0059).
    :func:`~mround.planner.sensitivity.scoring_batch_size` holds the tokens per
    batch fixed instead, which returns exactly 8 at the former 16 by 256
    default, so every measurement taken there reproduces, and 2 at the
    current 128 by 1024. It moves the allocation only slightly, because a
    finer split scales every score by nearly, not exactly, one factor: 8 of
    168 layers between batches of 8 and 2 (log0061; rows 38 and 39).
    Measured afterwards, which settled it: the run that prompted this peaked
    at 52.08 GB on a 32 GB machine.

    ``scoring_batch_size`` overrides that derivation. It exists because a
    measurement was taken at the old fixed 8 before the derivation landed, and
    a recorded number that the current code cannot reproduce is worse than an
    extra argument.

    Returns:
        Per-layer scheme overrides keyed by the runner's dotted paths, and a
        plain-data summary for the run record. The summary's
        ``remainder_bits`` is the width the tensors outside the block loop
        take: the supported width nearest the average, ties toward more bits
        (MEMORY.md D-034, which reversed D-033's tie rule on measurement),
        so an integer average treats them exactly as the uniform run at that
        width does.

    Raises:
        SchemeError: If there are no candidates, a candidate is unsupported,
            the average lies outside the candidate range, which no allocation
            can reach, ``scoring_batch_size`` is below 1, or
            ``gradient_source`` is none of ``"auto"``, ``"own_width"`` and
            ``"widest"``.
    """
    import math  # noqa: PLC0415

    from mround.exceptions import SchemeError  # noqa: PLC0415
    from mround.pipeline.calibration import (  # noqa: PLC0415
        DEFAULT_SEED,
        build_calibration_set,
    )
    from mround.pipeline.loader import require_positions  # noqa: PLC0415
    from mround.pipeline.recurrences import differentiable_recurrences  # noqa: PLC0415
    from mround.pipeline.scoring import eligible_block_layers, score_widths  # noqa: PLC0415
    from mround.planner.allocator import allocate_bits  # noqa: PLC0415
    from mround.planner.sensitivity import (  # noqa: PLC0415
        SENSITIVITY_SAMPLES,
        SENSITIVITY_SEQ_LEN,
        gradient_source_for,
        mixed_budget_bits,
        score_layer_options,
    )
    from mround.planner.sensitivity import (  # noqa: PLC0415
        scoring_batch_size as derived_batch,
    )

    widths = sorted({int(width) for width in candidate_bits})
    if not widths:
        msg = "mixed precision needs at least one candidate width"
        raise SchemeError(msg)
    for width in widths:
        # Constructing the scheme is the validation: unsupported widths and
        # illegal combinations are refused with the scheme's own message.
        dataclasses.replace(base, bits=width)
    if not widths[0] <= average_bits <= widths[-1]:
        msg = (
            f"average_bits={average_bits} is outside the achievable range "
            f"[{widths[0]}, {widths[-1]}] for candidate_bits={widths}"
        )
        raise SchemeError(msg)

    if scoring_batch_size is not None and int(scoring_batch_size) < 1:
        msg = f"scoring_batch_size must be at least 1, or None; got {scoring_batch_size}"
        raise SchemeError(msg)
    # The size rule reads the layers' shapes alone, which on a lazily loaded
    # model touches no weight.
    _, eligible, _, _ = eligible_block_layers(
        bundle.model, base.group_size, expected_blocks=expected_blocks
    )
    scored_weights = sum(
        int(layer.weight.shape[0]) * int(layer.weight.shape[1]) for layer in eligible.values()
    )
    requested_source = gradient_source
    gradient_source = gradient_source_for(requested_source, scored_weights)
    samples = SENSITIVITY_SAMPLES if scoring_samples is None else int(scoring_samples)
    sequence = SENSITIVITY_SEQ_LEN if scoring_seq_len is None else int(scoring_seq_len)
    require_positions(bundle.config, sequence, what="scoring sequences")
    batch = (
        derived_batch(samples, sequence)
        if scoring_batch_size is None
        else max(1, min(samples, int(scoring_batch_size)))
    )
    scoring_set = build_calibration_set(
        bundle.tokenizer,
        source=corpus,
        n_samples=samples,
        seq_len=sequence,
        batch_size=batch,
        seed=DEFAULT_SEED if seed is None else seed,
    )
    passes = len(scoring_set.batches) * (1 if gradient_source == "widest" else len(widths))
    print(
        f"  scoring {samples} sequences of {sequence} tokens in "
        f"{len(scoring_set.batches)} batches of {batch}, {passes} backward "
        f"{'pass' if passes == 1 else 'passes'} at {sorted(widths)} bits",
        flush=True,
    )
    # The scoring backward runs through every block, so a gated delta rule
    # runs chunked for it as for the tuning (MEMORY.md D-077).
    with differentiable_recurrences(bundle.model):
        scored = score_widths(
            bundle.model,
            scoring_set.batches,
            widths,
            base,
            expected_blocks=expected_blocks,
            gradient_source=gradient_source,
            progress=_log_scoring,
        )

    dtype_bits = 16 if str(bundle.dtype).endswith(("float16", "bfloat16")) else 32
    options = score_layer_options(scored.scores, scored.shapes, base, dtype_bits=dtype_bits)
    budget = mixed_budget_bits(scored.shapes, average_bits, base.group_size, dtype_bits=dtype_bits)
    allocation = allocate_bits(options, budget_bits=budget)

    overrides = {
        path: dataclasses.replace(base, bits=width) for path, width in allocation.by_layer.items()
    }
    elements = sum(out * inner for out, inner in scored.shapes.values())
    metadata = sum(
        2 * out * base.groups_per_row(inner) * dtype_bits for out, inner in scored.shapes.values()
    )
    achieved = (allocation.total_cost_bits - metadata) / elements
    counts = {
        width: sum(1 for chosen in allocation.by_layer.values() if chosen == width)
        for width in widths
    }
    # Nearest supported width, ties toward MORE bits: floor(average + 0.5),
    # clamped into the widths the packing supports. The tie direction is
    # D-034's measurement: ties-down put a tied output head at 2 bits at the
    # exact midpoint and cost five times the perplexity. Overridable either
    # way.
    if remainder_bits is None:
        remainder = min(8, max(2, math.floor(average_bits + 0.5)))
    else:
        remainder = int(remainder_bits)
        dataclasses.replace(base, bits=remainder)
    summary = ", ".join(f"{count} layers at {width} bits" for width, count in counts.items())
    info: dict[str, Any] = {
        "average_bits": average_bits,
        "candidate_bits": widths,
        "achieved_code_bits": achieved,
        "layers_by_width": {str(width): count for width, count in counts.items()},
        "remainder_bits": remainder,
        "budget_bits": budget,
        "allocated_cost_bits": allocation.total_cost_bits,
        "predicted_loss": allocation.predicted_loss,
        "scoring_seconds": round(scored.seconds, 1),
        "scoring_samples": samples,
        "scoring_seq_len": sequence,
        # Derived from the two above unless the caller overrode it, and
        # recorded because it is the divisor that makes predicted_loss
        # comparable: scores sum over batches, so a run at a different
        # batching is on a different scale even though its allocation is
        # unaffected.
        "scoring_batch_size": batch,
        "gradient_source": gradient_source,
        # What was asked for, and what the size rule read, so that a source
        # the rule chose is told apart from one a caller named (D-053).
        "gradient_source_requested": requested_source,
        "scored_weights": scored_weights,
        # The full per-layer map, because the first measured allocation was
        # only diagnosable by digging it back out of the checkpoint config.
        "assignments": {path: int(width) for path, width in sorted(allocation.by_layer.items())},
        "describe": (
            f"planned {summary}; {achieved:.3f} code bits per weight against a "
            f"target of {average_bits:g}, remainder at {remainder} bits, "
            f"scored {samples}x{sequence} in {scored.seconds:.1f}s with "
            f"gradients at "
            f"{'the widest width' if gradient_source == 'widest' else 'each own width'}"
            + (
                f", by size at {scored_weights / 1e9:.2f} billion weights"
                if requested_source == "auto"
                else ""
            )
        ),
    }
    return overrides, info


def _given_plan(
    bundle: ModelBundle,
    base: QuantScheme,
    average_bits: float,
    candidate_bits: Sequence[int],
    plan: Mapping[str, int],
    *,
    expected_blocks: int | None,
    remainder_bits: int | None = None,
) -> tuple[dict[str, QuantScheme], dict[str, Any]]:
    """Schemes per layer from a plan someone else made, and what it amounts to.

    The counterpart of :func:`_plan_mixed` for a run that is handed its
    allocation, the reference's for one, instead of scoring and allocating its
    own (MEMORY.md Q-016 asks whether MRound's allocation or its tuning is
    what trails the reference's own SignRound v2 at mixed 2.5 on 3B, and the
    two can only be separated by tuning at the other side's plan). The layers
    are the ones a scored plan would cover, found the same way
    (:func:`mround.pipeline.scoring.eligible_block_layers`), and the plan must
    name exactly those. Its size is computed with the planner's own cost model
    and reported against the budget the average implies, never held to it: the
    plan is the experiment's input, and refusing one a bit over would refuse
    the comparison it exists for.

    Returns:
        The same two things :func:`_plan_mixed` returns, the summary with the
        same keys, its scoring fields empty, and ``"plan": "given"``.

    Raises:
        SchemeError: If the plan names a layer the run does not plan over, or
            leaves one out.
    """
    import math  # noqa: PLC0415

    from mround.exceptions import SchemeError  # noqa: PLC0415
    from mround.pipeline.scoring import eligible_block_layers  # noqa: PLC0415
    from mround.planner.sensitivity import mixed_budget_bits, storage_bits  # noqa: PLC0415

    widths = sorted({int(width) for width in candidate_bits})
    _, eligible, _, _ = eligible_block_layers(
        bundle.model, base.group_size, expected_blocks=expected_blocks
    )
    unknown = sorted(set(plan) - set(eligible))
    missing = sorted(set(eligible) - set(plan))
    if unknown or missing:
        parts = []
        if unknown:
            parts.append(f"{len(unknown)} the run does not plan over, the first {unknown[0]}")
        if missing:
            parts.append(f"{len(missing)} left out, the first {missing[0]}")
        msg = (
            "a given plan must name exactly the block layers a scored plan would cover; "
            "this one names " + " and ".join(parts)
        )
        raise SchemeError(msg)

    shapes = {
        path: (int(layer.weight.shape[0]), int(layer.weight.shape[1]))
        for path, layer in eligible.items()
    }
    dtype_bits = 16 if str(bundle.dtype).endswith(("float16", "bfloat16")) else 32
    by_layer = {path: int(plan[path]) for path in eligible}
    cost = sum(
        storage_bits(shapes[path], width, base.group_size, dtype_bits=dtype_bits)
        for path, width in by_layer.items()
    )
    budget = mixed_budget_bits(shapes, average_bits, base.group_size, dtype_bits=dtype_bits)
    elements = sum(out * inner for out, inner in shapes.values())
    metadata = sum(
        2 * out * base.groups_per_row(inner) * dtype_bits for out, inner in shapes.values()
    )
    achieved = (cost - metadata) / elements
    counts = {width: sum(1 for chosen in by_layer.values() if chosen == width) for width in widths}
    # The remainder's width the same way a scored plan sets it: nearest the
    # average, ties toward more bits (D-034), unless overridden.
    if remainder_bits is None:
        remainder = min(8, max(2, math.floor(average_bits + 0.5)))
    else:
        remainder = int(remainder_bits)
        dataclasses.replace(base, bits=remainder)
    overrides = {path: dataclasses.replace(base, bits=width) for path, width in by_layer.items()}
    summary = ", ".join(f"{count} layers at {width} bits" for width, count in counts.items())
    over = "" if cost <= budget else f", {cost - budget} bits over the budget"
    info: dict[str, Any] = {
        "average_bits": average_bits,
        "candidate_bits": widths,
        "achieved_code_bits": achieved,
        "layers_by_width": {str(width): count for width, count in counts.items()},
        "remainder_bits": remainder,
        "budget_bits": budget,
        "allocated_cost_bits": cost,
        "predicted_loss": None,
        "scoring_seconds": 0.0,
        "scoring_samples": None,
        "scoring_seq_len": None,
        "scoring_batch_size": None,
        "gradient_source": None,
        "plan": "given",
        "assignments": dict(sorted(by_layer.items())),
        "describe": (
            f"given a plan of {summary}; {achieved:.3f} code bits per weight against a "
            f"target of {average_bits:g}{over}, remainder at {remainder} bits, no scoring pass"
        ),
    }
    return overrides, info


def _finish_checkpoint(
    bundle: ModelBundle,
    destination: Path,
    quantized: dict[str, QuantizedLayer],
    remainder_scheme: QuantScheme,
    *,
    dense_remainder: bool,
    model: str | Path,
) -> tuple[dict[str, Any], list[tuple[str, str]], dict[str, int], int, dict[str, float]]:
    """Round the tensors outside the blocks, write the checkpoint, and measure both.

    Every linear layer and embedding outside the block stack: the embeddings
    and an untied output head (normalization weights are never quantized).
    Learned rounding has nothing to optimize for a lookup table, so these take
    round-to-nearest at the model level when they are rounded, which they were
    in every run until 2026-12-03 (D-019) and are now in a mixed run and one
    given ``dense_remainder=False``; a uniform run keeps them at the model's
    own precision by default, as the reference keeps a tied head (D-080).
    Both stages are measured like the loop's, so that the run's peak is the
    whole run's and every run checks what ``mround/planner/memory.py``
    predicts for them.

    Returns:
        The tensors left dense, the skips with their reasons, the peak of each
        stage (``remainder`` and ``export``), the largest figure seen, and the
        seconds of each stage, which the run records from 2026-11-13 so that
        the rule for time can add them (``mround/planner/timing.py``).

    Raises:
        ArchitectureError: If nothing at all could be quantized.
    """
    from mround.exceptions import ArchitectureError  # noqa: PLC0415
    from mround.pipeline.device import StageMeter  # noqa: PLC0415

    meter = StageMeter()
    skipped: list[tuple[str, str]] = []
    started = time.perf_counter()
    with meter.stage("remainder"):
        for path, layer, reason in _round_to_nearest_layers(
            bundle, remainder_scheme, skip=set(quantized), dense=dense_remainder
        ):
            if layer is None:
                skipped.append((path, reason))
            else:
                quantized[path] = layer
    if not quantized:
        msg = (
            f"nothing in {model!r} could be quantized at group_size={remainder_scheme.group_size}."
        )
        raise ArchitectureError(msg)
    rounded = time.perf_counter()
    with meter.stage("export"):
        dense = _write_checkpoint(bundle, destination, quantized)
    seconds = {"remainder": rounded - started, "export": time.perf_counter() - rounded}
    return dense, skipped, meter.take(), meter.peak, seconds


def _block_linear_paths(bundle: ModelBundle) -> set[str]:
    """Every linear layer inside the transformer blocks, by dotted path.

    The block loop's view of the model, walked as :func:`block_coverage` walks
    it: what a run tunes, and so what its round-to-nearest baseline has to
    round when the run leaves everything else dense. Reads module names only.
    """
    from mround.pipeline.blocks import discover_blocks, iter_quantizable_linears  # noqa: PLC0415

    blocks = discover_blocks(bundle.model, expected=bundle.config.get("num_hidden_layers"))
    return {
        f"{block.name}.{name}"
        for block in blocks
        for name, _ in iter_quantizable_linears(block.module)
    }


def _round_to_nearest_layers(
    bundle: ModelBundle,
    scheme: QuantScheme,
    *,
    skip: Collection[str] = (),
    dense: bool = False,
) -> Iterator[tuple[str, QuantizedLayer | None, str]]:
    """Quantize every eligible module with nothing learned.

    Yields ``(path, layer, reason)`` where exactly one of ``layer`` and
    ``reason`` is meaningful. Reporting the skips rather than counting them is
    the point: "this model is 4-bit" is false in a way nobody can see if a large
    tensor quietly stayed dense.

    With ``dense`` every eligible module is reported as left dense and nothing
    is rounded. Rounding a module only to set the result aside, as
    the remainder of a run with ``dense_remainder`` did until 2026-10-18, held
    15.9 GB at once for a 7B model's head and embedding and took that stage to
    25.02 GB (log0170).
    """
    import mlx.core as mx  # noqa: PLC0415

    from mround.core.quantizer import quantize_codes  # noqa: PLC0415
    from mround.formats.mlx_export import QuantizedLayer, narrow_codes  # noqa: PLC0415
    from mround.pipeline.blocks import iter_quantizable_modules  # noqa: PLC0415

    for path, module, eligible in iter_quantizable_modules(
        bundle.model, group_size=scheme.group_size
    ):
        if path in skip:
            continue
        if not eligible:
            reason = (
                f"last dimension {module.weight.shape[-1]} is not a multiple of {scheme.group_size}"
            )
            yield path, None, reason
            continue
        if dense:
            # Left at the model's own precision on purpose, and recorded as a
            # skip so the checkpoint's own configuration says what was done to
            # it rather than leaving a reader to infer it from the file size.
            yield path, None, "dense, as the tensors outside the blocks are kept"
            continue
        # float32 for the forward, whatever the model stores. DOCUMENTATION 5.1.
        widened = module.weight.astype(mx.float32)
        init_scale = None
        if scheme.scale_init is ScaleInit.SEARCHED:
            # No importance here: these tensors sit outside the block loop, so
            # no activation stream is cached for them, and an unweighted search
            # is honest where an invented weighting would not be. The search
            # itself still applies, so a searched model is searched everywhere.
            from mround.core.scale_search import search_scales  # noqa: PLC0415

            init_scale = search_scales(widened, scheme)
        codes, scale, zero_point = quantize_codes(widened, None, scheme, init_scale=init_scale)
        # Narrowed to a byte a code and evaluated here, layer by layer. Left
        # lazy, every layer's codes would hold its float32 widening alive
        # until the export evaluated them all at once.
        codes = narrow_codes(codes, scheme)
        mx.eval(codes, scale, *(() if zero_point is None else (zero_point,)))
        yield path, QuantizedLayer(codes, scale, zero_point, scheme), ""


def _write_checkpoint(
    bundle: ModelBundle, destination: Path, quantized: Mapping[str, QuantizedLayer]
) -> dict[str, Any]:
    """Write the checkpoint and its tokenizer, and return what stayed dense."""
    from mlx.utils import tree_flatten  # noqa: PLC0415

    from mround.formats.mlx_export import export_mlx  # noqa: PLC0415

    replaced = {f"{path}.weight" for path in quantized}
    dense = {
        name: array
        for name, array in tree_flatten(bundle.model.parameters())
        if name not in replaced
    }
    export_mlx(
        destination,
        dense_weights=dense,
        quantized=quantized,
        config=bundle.config,
        dtype=str(bundle.dtype).removeprefix("mlx.core."),
    )
    # The tokenizer wrapper forwards this to the Hugging Face tokenizer beneath
    # it, which is what makes the checkpoint self-contained.
    bundle.tokenizer.save_pretrained(destination)  # type: ignore[attr-defined]
    _copy_source_files(bundle, destination)
    return dense


# What mlx-lm's own convert copies from the source beside the weights, the
# configuration and the tokenizer: a repository's Python, which its auto_map
# names for anything that loads it through transformers, and its generation
# defaults (mlx_lm.utils.save).
SOURCE_FILES = ("*.py", "generation_config.json")


def _copy_source_files(bundle: ModelBundle, destination: Path) -> list[str]:
    """Copy :data:`SOURCE_FILES` from where the model was read, as ``mlx-lm`` does.

    Until 2026-11-29 a model whose configuration names its own Python was
    refused, since the checkpoint would have gone without it; now it goes
    with it (MEMORY.md D-072). A file the export wrote is never replaced.

    Returns:
        The names of the files copied, in order.
    """
    import shutil  # noqa: PLC0415

    if bundle.path is None:
        return []
    copied = []
    for pattern in SOURCE_FILES:
        for source in sorted(bundle.path.glob(pattern)):
            target = destination / source.name
            if source.is_file() and not target.exists():
                shutil.copyfile(source, target)
                copied.append(source.name)
    return copied
