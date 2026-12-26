# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""Model loading and architecture detection.

Loading is delegated to ``mlx-lm`` rather than reimplemented. Constructing an
MLX model from a Hugging Face configuration means carrying a per-architecture
model definition for every model MRound wants to quantize, which is a large and
permanently unfinished job that ``mlx-lm`` already does and keeps current. See
MEMORY.md D-018.

The dependency is one-directional and confined to this module and the evaluation
harness. Nothing in `core/`, `reference/`, `planner/`, or `formats/` imports it,
so the quantization mathematics stays independent of whatever ``mlx-lm`` does
next.
"""

from __future__ import annotations

import dataclasses
import platform
from typing import TYPE_CHECKING, Any

from mround.exceptions import ArchitectureError, PlatformError

# MLX is imported lazily, inside the two functions that use it at runtime, and
# this is load-bearing rather than tidiness. `require_apple_silicon` below
# exists to explain the one machine where MLX cannot be installed, a Mac whose
# Python is running under Rosetta. Importing MLX at module scope put that
# explanation inside a module that could not be imported without MLX, so the
# machine it was written for got a ModuleNotFoundError traceback instead. Every
# annotation here is a string under `from __future__ import annotations`, so
# TYPE_CHECKING is enough for them.
if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import mlx.core as mx
    from mlx import nn

__all__ = [
    "MACOS_FLOOR",
    "ModelBundle",
    "load_model",
    "model_dtype",
    "model_positions",
    "read_config",
    "require_apple_silicon",
    "require_positions",
    "source_directory",
]

# The oldest macOS MRound runs on, the definition of done's (ROADMAP.md) and
# the maintainer's decision of 2026-11-19 (MEMORY.md D-063): every measurement
# was made on 26 or later, and v1.0 promises what was tested. MLX itself
# installs from 14, which is why the refusal below names the reference layer.
MACOS_FLOOR = 26

# macOS 26 is Darwin 25: Apple renumbered macOS after 15 by the year, and the
# kernel went on counting. The kernel's release is read rather than
# platform.mac_ver(), which a Python built against an older SDK may be shown as
# a compatibility version instead of the real one; the kernel's is not remapped.
_DARWIN_FLOOR = MACOS_FLOOR - 1

# How many of the names mlx-lm lists after a line ending in a colon a load's
# error keeps, such as the parameters a checkpoint has and its model does not.
_NAMED = 4

_INSTALL_HINT = (
    "Model loading needs the optional model stack. Install it with:\n    pip install -e '.[models]'"
)


@dataclasses.dataclass(frozen=True, slots=True)
class ModelBundle:
    """A loaded model with everything needed to quantize and re-export it.

    Attributes:
        model: The MLX model.
        tokenizer: Its tokenizer, needed to build calibration batches.
        config: The original model configuration, carried through to the
            exported checkpoint so the result loads like the input did.
        source: Where it came from, a Hub repository id or a local path.
        dtype: The model's floating dtype, which the export path uses for
            scales and biases. See DOCUMENTATION.md section 5.1.
        path: The directory its files were read from, the Hub cache's
            snapshot for a repository (:func:`source_directory`), or ``None``
            when it cannot be found. A checkpoint copies the source's Python
            files and generation configuration from it, as ``mlx-lm``'s own
            ``convert`` does (MEMORY.md D-072).
    """

    model: nn.Module
    tokenizer: object
    config: dict[str, Any]
    source: str
    dtype: mx.Dtype
    path: Path | None = None

    @property
    def revision(self) -> str | None:
        """The commit a Hub snapshot holds, which names its directory, else ``None``."""
        if self.path is not None and self.path.parent.name == "snapshots":
            return self.path.name
        return None


def _darwin_major() -> int | None:
    """The kernel's major version, or None when the release does not say."""
    head = platform.release().split(".", 1)[0]
    return int(head) if head.isdigit() else None


def require_apple_silicon() -> None:
    """Raise unless this host can run MRound.

    Checks for macOS 26 or later on Apple Silicon. MRound targets Apple Silicon
    only and does not fall back to a portable path, so failing early with a
    clear message is better than failing deep inside a tuning loop.

    The processor check is the one that matters in practice. A Python running
    under Rosetta reports ``arm64`` for the machine but ``i386`` for the
    processor, cannot install MLX, and produces a confusing failure much later.
    The version check reads the kernel's release, and a release it cannot read
    is let through rather than refused, since nothing is known against it.

    Raises:
        PlatformError: If the host is not a supported Apple Silicon Mac.
    """
    if platform.system() != "Darwin":
        msg = (
            f"MRound runs on macOS only, and this is {platform.system()}. "
            f"The reference implementation in mround.reference runs anywhere "
            f"and is the right tool for checking the mathematics off-platform."
        )
        raise PlatformError(msg)
    if platform.machine() != "arm64" or platform.processor() != "arm":
        msg = (
            f"MRound needs a native Apple Silicon Python. This one reports "
            f"machine={platform.machine()!r} processor={platform.processor()!r}; "
            f"a processor of 'i386' on an M-series Mac means the interpreter is "
            f"running under Rosetta, which cannot install MLX. See environment.yml."
        )
        raise PlatformError(msg)
    darwin = _darwin_major()
    if darwin is not None and darwin < _DARWIN_FLOOR:
        version = platform.mac_ver()[0] or "unknown"
        msg = (
            f"MRound needs macOS {MACOS_FLOOR} or later, and this Mac runs macOS "
            f"{version} (Darwin {platform.release()}). Every measurement behind it "
            f"was made on {MACOS_FLOOR} or later, so that is what it promises. MLX "
            f"itself installs from macOS 14, so the reference implementation in "
            f"mround.reference still runs here for checking the mathematics."
        )
        raise PlatformError(msg)


def model_dtype(model: nn.Module) -> mx.Dtype:
    """The model's floating dtype.

    Reads it off the parameters rather than the configuration, which may not
    carry it and may disagree with the arrays when it does.

    Skipping non-floating parameters is not defensive tidiness. An
    already-quantized checkpoint stores packed codes as ``uint32`` under the
    name ``weight``, so taking the first parameter's dtype returns ``uint32``
    and every downstream cast is then wrong.

    Raises:
        ArchitectureError: If the model has no floating parameters at all.
    """
    import mlx.core as mx  # noqa: PLC0415
    from mlx.utils import tree_flatten  # noqa: PLC0415

    for _, value in tree_flatten(model.parameters()):
        if mx.issubdtype(value.dtype, mx.floating):
            return value.dtype
    msg = "model has no floating-point parameters, so its dtype cannot be determined"
    raise ArchitectureError(msg)


def read_config(source: str | Path) -> dict[str, Any]:
    """A model's configuration, read without loading its weights or fetching them.

    The memory check before a run needs the model's shape before anything is
    loaded (``mround/planner/memory.py``), and for a Hub model before its
    weights are downloaded, which for a 7B is 15 GB. A local path is read
    where it is, as :func:`load_model` would; a repository id fetches
    ``config.json`` alone, into the same cache ``mlx-lm`` downloads the rest
    into, so the load that follows finds it there and the file is read once.
    Neither imports MLX.

    Args:
        source: Hub repository id or local path, as :func:`load_model` takes.

    Returns:
        The configuration as plain data.

    Raises:
        ArchitectureError: If there is no configuration to read: a local
            directory without one, a repository the Hub does not have, or no
            network and nothing cached.
    """
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    local = Path(source).expanduser()
    if local.exists():
        file = local / "config.json" if local.is_dir() else local
    else:
        try:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415
        except ImportError as exc:
            raise ArchitectureError(_INSTALL_HINT) from exc
        try:
            file = Path(hf_hub_download(str(source), "config.json"))
        except Exception as exc:
            # The Hub raises a family of its own errors, an OSError when there
            # is no network and nothing cached, and a validation error for a
            # name that cannot be a repository; the first line says which.
            text = str(exc).strip()
            first_line = text.splitlines()[0] if text else type(exc).__name__
            msg = f"could not read the configuration of {source!r}: {first_line}"
            raise ArchitectureError(msg) from exc
    try:
        config = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"could not read a model configuration from {file}: {exc}"
        raise ArchitectureError(msg) from exc
    if not isinstance(config, dict):
        msg = f"{file} is not a model configuration: it holds {type(config).__name__}"
        raise ArchitectureError(msg)
    return config


def source_directory(source: str | Path) -> Path | None:
    """The directory a model's files are read from, or ``None`` when there is none.

    A local directory is itself. A Hub repository is the snapshot the cache
    holds for it, found through ``config.json``, the one file every model
    has. Nothing is downloaded, and the cache's listing of the whole
    repository is not consulted: asked for the snapshot itself,
    ``huggingface_hub`` 1.27 and 2.4 consult it and refuse a snapshot that
    holds only some of the repository's files, which is how ``mlx-lm``
    downloads one, and that refusal is why every report of A1's first probe
    named no revision (MEMORY.md, log0385).
    """
    from pathlib import Path  # noqa: PLC0415

    local = Path(source).expanduser()
    if local.is_dir():
        return local
    try:
        from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415
    except ImportError:
        return None
    cached = try_to_load_from_cache(str(source), "config.json")
    return Path(cached).parent if isinstance(cached, str) else None


# Where a configuration says how many positions its model has: GPT-2's
# n_positions is the size of its table of learned positions, and a rotary
# model's max_position_embeddings the length it was trained to.
_POSITION_KEYS = (
    "n_positions",
    "max_position_embeddings",
    "n_ctx",
    "max_sequence_length",
    "max_context_length",
)


def model_positions(config: Mapping[str, Any]) -> int | None:
    """How many positions a model's configuration declares, or ``None``.

    A multimodal configuration is read through its text model first, whose
    positions are the ones a token sequence runs through.
    """
    text = config.get("text_config")
    for mapping in (text if isinstance(text, dict) else {}, config):
        for key in _POSITION_KEYS:
            value = mapping.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def require_positions(config: Mapping[str, Any], seq_len: int, *, what: str) -> None:
    """Refuse sequences longer than the positions the model declares.

    MLX reads past the end of an embedding table without an error, so GPT-2,
    whose 1,024 positions are such a table, would be calibrated at the default
    recipe's 2,048 tokens on positions that are whatever the memory beyond the
    table holds; a rotary model would be run past the length it was trained
    to. Neither fails, so both are refused before anything is computed
    (MEMORY.md D-071).

    Raises:
        ArchitectureError: If ``seq_len`` exceeds :func:`model_positions`.
    """
    positions = model_positions(config)
    if positions is None or seq_len <= positions:
        return
    msg = (
        f"{what} of {seq_len} tokens are longer than the {positions} positions this "
        f"model declares. MLX reads past the end of a table of positions without "
        f"an error, so they would run on garbage rather than fail; use {positions} "
        f"tokens or fewer (MEMORY.md D-071)."
    )
    raise ArchitectureError(msg)


def load_model(
    source: str | Path,
    *,
    dtype: str | None = None,
    allow_quantized: bool = False,
    lazy: bool = False,
) -> ModelBundle:
    """Load a model from the Hugging Face Hub or a local directory.

    Args:
        source: Hub repository id or local path.
        dtype: Override the stored floating dtype. ``None`` keeps what the
            checkpoint uses, which is what the export path assumes when it
            chooses a scale dtype. See DOCUMENTATION.md section 5.1.
        allow_quantized: Permit loading a checkpoint that is already quantized.
            Off by default because quantizing one again would treat its packed
            codes as weights and produce nonsense without erroring. Evaluation
            needs it on, since scoring a quantized model is the entire point of
            having made one.
        lazy: Leave the weights on disk until something reads them, which is
            ``mlx-lm``'s own ``lazy`` and reads the same bytes. The block loop
            asks for it: it reads one block at a time and releases each when it
            is done (``mround/pipeline/runner.py``), so a model larger than the
            Mac's free memory need never be resident at once. Off by default,
            since anything that runs the whole model reads every weight anyway.

    Returns:
        The loaded model and its metadata.

    Raises:
        ArchitectureError: If the architecture is unsupported, or the model is
            already quantized.
        PlatformError: If the host cannot run MRound.
    """
    require_apple_silicon()

    import mlx.core as mx  # noqa: PLC0415

    try:
        from mlx_lm import load  # noqa: PLC0415
    except ImportError as exc:
        raise ArchitectureError(_INSTALL_HINT) from exc

    # A repository whose tokenizer is its own Python is told no, as mlx-lm's
    # own convert tells it. Told nothing, transformers stops on a terminal and
    # asks for 15 seconds whether to run that code (MEMORY.md D-069).
    try:
        model, tokenizer, config = load(
            str(source),
            tokenizer_config={"trust_remote_code": False},
            return_config=True,
            lazy=lazy,
        )
    except Exception as exc:
        # mlx-lm raises a mixture of ValueError, KeyError, and its own types
        # depending on whether the repository is missing, the architecture is
        # unknown, or the weights do not match. The original is chained for
        # anyone who needs it; what goes in the message is the first line plus
        # the one piece of context the Hub's own error withholds.
        lines = [line.strip() for line in str(exc).strip().splitlines() if line.strip()]
        first_line = lines[0] if lines else type(exc).__name__
        if first_line.endswith(":") and len(lines) > 1:
            # mlx-lm names what does not fit on the lines after this one, one
            # parameter a line; the first few say which part of the model it is.
            named = [line.rstrip(",.") for line in lines[1:]]
            more = f", and {len(named) - _NAMED} more" if len(named) > _NAMED else ""
            first_line = f"{first_line} {', '.join(named[:_NAMED])}{more}"
        hint = ""
        if "401" in first_line:
            hint = (
                "\n  A 401 from the Hub usually means the repository does not "
                "exist, not that\n  a token is needed. It answers anonymous "
                "requests about missing and private\n  repositories identically, "
                "and only distinguishes them once you authenticate.\n  Check the "
                "spelling before reaching for a token."
            )
        elif "404" in first_line:
            hint = (
                "\n  The repository does not exist under that name. Model ids "
                "are exact, and\n  suffixes like -bf16 or -mlx are part of the "
                "name rather than a convention."
            )
        msg = f"could not load {source!r}: {first_line}{hint}"
        raise ArchitectureError(msg) from exc

    # Re-quantizing an already-quantized checkpoint would silently produce
    # nonsense: the packed uint32 codes would be treated as weights.
    if not allow_quantized and config.get("quantization") is not None:
        msg = (
            f"{source!r} is already quantized ({config['quantization']}). "
            f"Quantize from the full-precision model instead, or pass "
            f"allow_quantized=True if the intent is to evaluate it."
        )
        raise ArchitectureError(msg)

    if dtype is not None:
        target = getattr(mx, dtype, None)
        if target is None or not isinstance(target, mx.Dtype):
            msg = f"unknown dtype {dtype!r}"
            raise ArchitectureError(msg)
        model.set_dtype(target)

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        config=dict(config),
        source=str(source),
        dtype=model_dtype(model),
        path=source_directory(source),
    )
