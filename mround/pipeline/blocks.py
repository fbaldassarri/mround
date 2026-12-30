# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""Transformer block discovery and activation capture.

MLX has no forward-hook mechanism, so nothing here intercepts a running model.
Blocks are located structurally and then run explicitly to the boundary whose
activations are needed. That is more code than hooks would be, and it is also
easier to follow when something goes wrong.

**Discovery is structural, not a table of architecture names.** A transformer
block stack is the one thing every decoder has in common: a list of modules of
one type, indexed from zero with no gaps, each containing linear layers. Looking
for that shape covers architectures nobody has written a rule for, and a table
of names covers exactly the models someone remembered to add. Where two
candidate stacks are equally plausible this refuses rather than picking, because
quantizing the wrong stack produces a checkpoint that loads and generates
nonsense, which is the most expensive failure mode available.

**Capture works by standing in for a block.** A recording stand-in is swapped in
where the block sits, the model is run normally, and the stand-in records exactly
the arguments the block was handed before unwinding the forward. This is
deliberately incurious about what those arguments mean: the attention mask, the
rotary position information, and the cache are whatever the architecture decided
they are, and passing them back unchanged is what lets one code path serve every
model instead of one per family. The stand-in also answers attribute lookups on
behalf of the block it displaced, because a model's own loop is entitled to read
state off a block and not merely to call it. It is removed in a ``finally``, so a
failure mid-capture leaves the model as it was found.

**One block's activations are resident at a time.** The alternative, recording
every block's activations in a single pass, is one forward instead of many and
costs the depth of the model in memory. On anything past a few billion
parameters that is the difference between running and not, so the hidden states
are captured once at the entrance and then propagated: the output of block N
becomes the input of block N+1.

**What else a block is handed is each block's own.** A model that mixes kinds
of layer hands them different masks: Gemma 3's local layers a sliding window
and its global ones the causal mask, Qwen3.5's linear attention layers none and
its full attention ones the causal mask (MEMORY.md D-070). So
:func:`capture_stack_arguments` records every block's arguments in one pass of
the model's own loop, each block standing in as a pass through: nothing is
computed, nothing but the arguments is held, and no weight is read. The same
pass checks the two things propagation rests on, that the loop hands each block
what the one before it returned and that no argument changes with the hidden
states, and refuses a model on which either fails.

Specification: DOCUMENTATION.md section 7 and MEMORY.md D-023 and D-070. The
tuning loop that consumes all of this lives in ``runner.py``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
from typing import TYPE_CHECKING, Any

from mround.exceptions import ArchitectureError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping

    import mlx.core as mx
    from mlx import nn

__all__ = [
    "ActivationCache",
    "BlockRef",
    "StackArguments",
    "apply_block",
    "block_output",
    "capture_block_inputs",
    "capture_stack_arguments",
    "checkpointed_blocks",
    "discover_blocks",
    "iter_quantizable_linears",
    "iter_quantizable_modules",
    "piece_bounds",
    "predicate_action",
    "refuse_acting_predicate",
    "require_batch_free",
    "same_argument",
]

# A stack of one is a module that happens to live in a list, not a block stack.
# Every real decoder has at least two.
_MIN_STACK = 2


@dataclasses.dataclass(frozen=True, slots=True)
class BlockRef:
    """A located transformer block.

    Attributes:
        index: Position in the stack, zero-based.
        name: Dotted path from the model root, for logging and checkpoints.
        module: The block itself.
    """

    index: int
    name: str
    module: nn.Module


@dataclasses.dataclass(slots=True)
class ActivationCache:
    """Cached inputs and reference outputs for one block.

    Holding these is the dominant memory cost of a quantization run after the
    weights themselves, which is why the runner clears the cache between blocks
    rather than keeping the model's worth.

    The hidden state is separated from everything else the block was called
    with. That split is the whole point: the hidden state is what changes from
    block to block and what the loss is computed against, while the mask, the
    position information, and the cache are the block's own, as the model's
    loop handed them, and are passed back exactly as they arrived. Nothing here
    interprets them.

    Attributes:
        inputs: Hidden states entering the block, one per calibration batch.
        outputs: Corresponding full-precision outputs, the reconstruction
            target.
        args: Remaining positional arguments per batch, in order.
        kwargs: Keyword arguments per batch. Passed through unchanged.
    """

    inputs: list[mx.array]
    outputs: list[mx.array]
    args: list[tuple[Any, ...]]
    kwargs: list[dict[str, Any]]

    def __len__(self) -> int:
        """Number of cached batches."""
        return len(self.inputs)

    def clear(self) -> None:
        """Release every cached array.

        Dropping the references is all this can do. MLX keeps freed buffers in
        its own pool for reuse, so the process footprint does not fall
        immediately and that is not a leak.
        """
        self.inputs = []
        self.outputs = []
        self.args = []
        self.kwargs = []

    def nbytes(self) -> int:
        """Bytes held by the cached hidden states and targets.

        Only the hidden states are counted. The masks and position information
        are shared across the stack and are negligible beside a batch of
        activations.
        """
        return sum(int(a.nbytes) for a in (*self.inputs, *self.outputs))


@dataclasses.dataclass(slots=True)
class StackArguments:
    """What the model's own loop hands every block besides its hidden state.

    Recorded by :func:`capture_stack_arguments` in one pass of the loop, so that
    each block is tuned and propagated with its own mask rather than block
    zero's (MEMORY.md D-070).

    Attributes:
        inputs: The hidden states entering block zero, one per batch.
        args: For each block in stack order, its remaining positional arguments,
            one tuple per batch.
        kwargs: For each block in stack order, its keyword arguments, one
            mapping per batch.
    """

    inputs: list[mx.array]
    args: list[list[tuple[Any, ...]]]
    kwargs: list[list[dict[str, Any]]]

    def own(self) -> list[int]:
        """The blocks handed anything other than what block zero is, by index.

        Read on the first batch: what sets a block's arguments apart is the
        kind of layer it is, which no batch changes.
        """
        import mlx.core as mx  # noqa: PLC0415

        first = (self.args[0][0], self.kwargs[0][0])
        return [
            index
            for index in range(1, len(self.args))
            if not same_argument(mx, (self.args[index][0], self.kwargs[index][0]), first)
        ]


class _CapturedCall(Exception):  # noqa: N818
    """Control flow, not a failure: a block's arguments leaving a forward pass.

    MLX has no forward hooks, so the only way to see what a block receives is to
    stand in for it. Once the arguments are recorded there is nothing sensible
    for the stand-in to return, since the shape of a block's output is exactly
    what it does not know, so it unwinds the forward rather than inventing a
    hidden state. Raised and caught within this module and never seen elsewhere.

    The recorded call is held under names that do not collide with
    ``BaseException.args``, which is a real attribute and would otherwise be
    quietly overwritten.
    """

    def __init__(self, call_args: tuple[Any, ...], call_kwargs: dict[str, Any]) -> None:
        super().__init__("calibration capture: control flow, not a failure")
        self.call_args = call_args
        self.call_kwargs = call_kwargs


def _delegated(stand_in: Any, key: str) -> Any:
    """An attribute of a stand-in, answered as the block it displaced would.

    Both lookups go through the dictionary protocol rather than attribute
    access, so neither can recurse back through ``__getattr__``, and the
    second guards the window during ``__init__`` before there is a block to
    delegate to.
    """
    if key in stand_in:
        return stand_in[key]
    if "_wrapped" not in stand_in:
        msg = f"{type(stand_in).__name__} has no attribute {key!r} and no block to answer for it"
        raise AttributeError(msg)
    return getattr(stand_in["_wrapped"], key)


@functools.cache
def _recorder_type() -> type:
    """Build the recording stand-in class on first use.

    Deferred so that this module imports on a machine without MLX, which is what
    keeps the discovery rules below testable in continuous integration. Cached
    because the class only needs building once.
    """
    from mlx import nn as nn_  # noqa: PLC0415

    class _Recorder(nn_.Module):  # type: ignore[misc]
        """Stands where a block sits, records the call, and unwinds the forward.

        It keeps the block it displaced and forwards attribute lookups to it.
        That is not tidiness. A model's own block loop reads attributes off a
        block *before* calling it, and ``mlx-lm``'s Llama loop is one of them::

            mask = swa_mask if layer.use_sliding else fa_mask
            h = layer(h, mask, cache=cache)

        An empty stand-in fails on the first line, before it has recorded
        anything. Delegating is also the only version of this that stays generic:
        which attributes a loop reads is a per-architecture fact, and enumerating
        them would put this module back in the business of knowing about model
        families.
        """

        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self._wrapped = wrapped

        def __getattr__(self, key: str) -> Any:
            """Answer as the displaced block would.

            Reached only when normal lookup fails. See :func:`_delegated`.
            """
            return _delegated(self, key)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            """Record and abort. Never returns."""
            raise _CapturedCall(args, kwargs)

    return _Recorder


@functools.cache
def _checkpointed_type() -> type:
    """Build the checkpointing stand-in class on first use, as the recorder is."""
    from mlx import nn as nn_  # noqa: PLC0415

    class _Checkpointed(nn_.Module):  # type: ignore[misc]
        """Stands where a block sits and runs it under gradient checkpointing.

        A backward through it keeps the block's inputs from the forward pass
        and recomputes everything inside the block when the backward reaches
        it, so a backward through the whole model holds one block's
        activations rather than every block's. The recomputation is the same
        arithmetic on the same values, so the gradients are the same.
        Attribute lookups go to the block it displaced, for the reason the
        recording stand-in gives.
        """

        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self._wrapped = wrapped
            self._checkpointed = nn_.utils.checkpoint(wrapped)

        def __getattr__(self, key: str) -> Any:
            """Answer as the displaced block would. See :func:`_delegated`."""
            return _delegated(self, key)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            """Run the block, keeping only its inputs for the backward."""
            return self._checkpointed(*args, **kwargs)

    return _Checkpointed


class _Calls:
    """The calls the pass through stand ins receive, in the order they arrive.

    A plain object rather than a list, because a module keeps any list it is
    given among its children, and this has to stay outside the model's tree.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[int, tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, index: int, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.calls.append((index, args, kwargs))


@functools.cache
def _pass_through_type() -> type:
    """Build the pass through stand in class on first use, as the recorder is."""
    from mlx import nn as nn_  # noqa: PLC0415

    class _PassThrough(nn_.Module):  # type: ignore[misc]
        """Stands where a block sits, records its call, and hands the hidden state on.

        Nothing is computed: the hidden state goes on as it came, or scaled by
        ``factor`` for the pass that checks no argument depends on it. The last
        block's stand in unwinds the forward instead, before the head, so a
        pass costs the embeddings and the model's own loop. Attribute lookups
        go to the block it displaced, for the reason the recording stand in
        gives.
        """

        def __init__(
            self, wrapped: Any, index: int, calls: _Calls, *, last: bool, factor: float
        ) -> None:
            super().__init__()
            self._wrapped = wrapped
            self._index = index
            self._calls = calls
            self._last = last
            self._factor = factor

        def __getattr__(self, key: str) -> Any:
            """Answer as the displaced block would. See :func:`_delegated`."""
            return _delegated(self, key)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            """Record, then hand the hidden state on, or unwind at the last block."""
            self._calls(self._index, args, kwargs)
            if self._last:
                raise _CapturedCall(args, kwargs)
            if not args:
                return None
            hidden = args[0]
            return hidden if self._factor == 1 else hidden * self._factor

    return _PassThrough


@contextlib.contextmanager
def checkpointed_blocks(model: nn.Module, blocks: Iterable[BlockRef]) -> Iterator[None]:
    """Run every one of ``blocks`` under gradient checkpointing while inside.

    For a backward through the whole model, such as the mixed precision
    scoring pass: without it the forward keeps every block's activations for
    the backward, which at 3B parameters and 2,048 tokens is a model's worth
    of memory again. The blocks are restored on the way out, on every path.
    """
    from mlx.utils import tree_unflatten  # noqa: PLC0415

    blocks = list(blocks)
    stand_in = _checkpointed_type()
    original = tree_unflatten([(block.name, block.module) for block in blocks])
    model.update_modules(tree_unflatten([(block.name, stand_in(block.module)) for block in blocks]))
    try:
        yield
    finally:
        model.update_modules(original)


def _group_by_index(paths: Iterable[str]) -> dict[str, dict[int, str]]:
    """Group dotted module paths by their parent, keyed on a trailing integer.

    ``model.layers.0`` and ``model.layers.1`` group under ``model.layers``.
    Anything whose final segment is not an integer is not a list element and is
    skipped.
    """
    groups: dict[str, dict[int, str]] = {}
    for path in paths:
        parent, _, last = path.rpartition(".")
        if not last.isdigit():
            continue
        groups.setdefault(parent, {})[int(last)] = path
    return groups


def _is_stack(indices: Collection[int]) -> bool:
    """Whether these indices number a stack: at least two, from zero, no gaps."""
    return len(indices) >= _MIN_STACK and sorted(indices) == list(range(len(indices)))


def _select_stack(candidates: Mapping[str, int]) -> str:
    """Choose the outermost of several structurally valid block stacks.

    Depth breaks the tie because a mixture-of-experts model has a list of
    experts inside every block, and those lists are stacks by every structural
    test that matters. The outer one is the transformer.

    Args:
        candidates: Parent path to number of members.

    Returns:
        The winning parent path.

    Raises:
        ArchitectureError: If there are no candidates, or if two sit at the same
            depth. Two equally plausible stacks is not a case to guess at:
            quantizing the wrong one yields a checkpoint that loads cleanly and
            generates nonsense.
    """
    if not candidates:
        msg = (
            "no transformer block stack found. MRound looks for a list of "
            "modules of one type, indexed from zero with no gaps, each holding "
            "linear layers. A model that stores its blocks some other way needs "
            "explicit support rather than a looser rule, because a looser rule "
            "would match something else on a different model."
        )
        raise ArchitectureError(msg)

    depth = min(path.count(".") for path in candidates)
    outermost = sorted(path for path in candidates if path.count(".") == depth)
    if len(outermost) > 1:
        found = ", ".join(f"{path} ({candidates[path]} members)" for path in outermost)
        msg = (
            f"found {len(outermost)} equally plausible block stacks: {found}. "
            f"MRound will not guess between them, because quantizing the wrong "
            f"one produces a checkpoint that loads and generates nonsense. This "
            f"architecture needs explicit support."
        )
        raise ArchitectureError(msg)
    return outermost[0]


def discover_blocks(model: nn.Module, *, expected: int | None = None) -> list[BlockRef]:
    """Locate the transformer blocks in ``model``.

    Finds the block stack structurally, by looking for the repeated homogeneous
    sequence that characterizes a transformer, rather than by matching known
    architecture names. An architecture this cannot handle is refused rather
    than guessed at; there is no registry of special cases.

    Args:
        model: A loaded MLX model.
        expected: Block count from the model configuration, usually
            ``num_hidden_layers``. Checked against what was found. This is the
            cheapest guard there is against having picked the wrong stack, and
            it costs one dictionary lookup at the call site.

    Returns:
        Blocks in execution order.

    Raises:
        ArchitectureError: If no block stack is found, if the structure is
            ambiguous, or if the count contradicts ``expected``. Guessing here
            would produce a model that quantizes without error and generates
            nonsense.
    """
    from mlx import nn as nn_  # noqa: PLC0415

    modules = dict(model.named_modules())
    viable: dict[str, dict[int, str]] = {}
    for parent, members in _group_by_index(modules).items():
        if not _is_stack(members.keys()):
            continue
        kinds = {type(modules[path]) for path in members.values()}
        if len(kinds) != 1:
            continue
        first = modules[members[0]]
        if not any(isinstance(m, nn_.Linear) for _, m in first.named_modules()):
            continue
        viable[parent] = members

    chosen = _select_stack({parent: len(members) for parent, members in viable.items()})
    members = viable[chosen]

    if expected is not None and len(members) != expected:
        msg = (
            f"found {len(members)} blocks at {chosen!r} but the configuration "
            f"says {expected}. Either the wrong stack was selected or the "
            f"configuration does not describe this checkpoint, and both are "
            f"reasons to stop rather than quantize part of a model."
        )
        raise ArchitectureError(msg)

    return [
        BlockRef(index=index, name=members[index], module=modules[members[index]])
        for index in range(len(members))
    ]


def _arrays_in(mx: Any, value: Any) -> Iterator[Any]:
    """The MLX arrays inside a captured argument, in the order they appear.

    Block arguments are arrays, ``None``, or shallow containers of those: a
    cache is a list, and some architectures pass a small dictionary. MLX's own
    ``tree_flatten`` takes lists, tuples and dictionaries apart down to their
    leaves, the way MLX itself walks a module's parameters, and the arrays among
    those leaves are what is kept; ``None`` and any other leaf are passed over.
    """
    from mlx.utils import tree_flatten  # noqa: PLC0415

    return (leaf for _, leaf in tree_flatten(value) if isinstance(leaf, mx.array))


def _hidden_state(mx: Any, value: Any, *, what: str) -> Any:
    """Extract the single array a block passes along, or refuse.

    Every ``mlx-lm`` decoder block takes one hidden state and returns one. A
    block that returns several is carrying state forward that this code would be
    dropping, and dropping it silently would corrupt the calibration in a way
    that only shows up as a slightly worse model.
    """
    if isinstance(value, mx.array):
        return value
    if isinstance(value, list | tuple) and len(value) == 1 and isinstance(value[0], mx.array):
        return value[0]
    kind = type(value).__name__
    msg = (
        f"{what} is a {kind}, not a single array. MRound assumes a block takes "
        f"one hidden state and returns one, which is true of every mlx-lm "
        f"decoder block. This architecture carries something else along, and "
        f"quantizing it would drop that silently."
    )
    raise ArchitectureError(msg)


def capture_block_inputs(
    model: nn.Module,
    block: BlockRef,
    batches: Iterable[mx.array],
    *,
    with_outputs: bool = True,
) -> ActivationCache:
    """Run the model to ``block`` and cache what it sees and what it produces.

    Works by replacing the block with a recording stand-in, running the model
    forward once per batch, and unwinding as soon as the stand-in is reached.
    Everything after the block is therefore never computed. The original block
    is restored before returning, including when a batch fails.

    Capturing block zero and then propagating with :func:`apply_block` costs one
    block-forward per block. Calling this for every block instead costs a
    prefix-forward per block, which is quadratic in depth. Use it for block
    zero, and for checking that the propagation is faithful.

    Args:
        model: A loaded MLX model.
        block: The block to capture around.
        batches: Tokenized calibration batches.
        with_outputs: Also run the block on what was captured, filling the
            reconstruction targets. Off when only the inputs are wanted, such as
            when the targets will come from a different copy of the model.

    Returns:
        Cached inputs, reference outputs, and the rest of each call.

    Raises:
        ArchitectureError: If the model never reaches the block, or hands it
            something other than a hidden state first.
    """
    import mlx.core as mx  # noqa: PLC0415
    from mlx.utils import tree_unflatten  # noqa: PLC0415

    # Built before the swap, so the restore below cannot depend on anything the
    # swap did.
    original = tree_unflatten([(block.name, block.module)])
    stand_in = tree_unflatten([(block.name, _recorder_type()(block.module))])

    cache = ActivationCache(inputs=[], outputs=[], args=[], kwargs=[])
    try:
        model.update_modules(stand_in)
        for batch in batches:
            try:
                model(batch)
            except _CapturedCall as captured:
                call_args, call_kwargs = captured.call_args, captured.call_kwargs
            else:
                msg = (
                    f"the forward pass completed without reaching {block.name!r}. "
                    f"The block was found by walking the module tree but is not "
                    f"on the path the model actually executes, so nothing here "
                    f"describes what it receives."
                )
                raise ArchitectureError(msg)

            if not call_args:
                msg = (
                    f"{block.name!r} was called with keyword arguments only. "
                    f"MRound identifies the hidden state as the first positional "
                    f"argument, which every mlx-lm decoder block uses."
                )
                raise ArchitectureError(msg)

            hidden = _hidden_state(mx, call_args[0], what=f"the first argument to {block.name!r}")
            rest = tuple(call_args[1:])
            keywords = dict(call_kwargs)

            # Materialize now. These are unevaluated graph nodes reaching back
            # through the whole prefix of the model, and leaving them lazy would
            # keep every intermediate of every batch alive at once.
            mx.eval(
                [
                    *_arrays_in(mx, hidden),
                    *_arrays_in(mx, rest),
                    *_arrays_in(mx, keywords),
                ]
            )
            cache.inputs.append(hidden)
            cache.args.append(rest)
            cache.kwargs.append(keywords)
    finally:
        model.update_modules(original)

    if with_outputs:
        cache.outputs = apply_block(block.module, cache)
    return cache


def capture_stack_arguments(
    model: nn.Module, blocks: Iterable[BlockRef], batches: Iterable[mx.array]
) -> StackArguments:
    """Record what the model's own loop hands every block, in one pass a batch.

    Every block is replaced by a stand in that records its call and hands the
    hidden state on unchanged, so the loop runs as the model wrote it, builds
    every mask it builds and chooses between them per layer, while no block is
    computed, no activation but block zero's input is kept, and no weight is
    read: a lazily loaded model stays on disk. The last block's stand in
    unwinds the forward before the head. The blocks are restored on every path.

    Two things propagation rests on are checked on the way, and a model failing
    either is refused rather than tuned against the wrong inputs: the loop calls
    each block once, in stack order, handing each the hidden state the one
    before it returned; and, on the first batch run again with every stand in
    doubling the hidden state it hands on, no block's other arguments change,
    since an argument computed from the blocks before it is not one a recording
    can reproduce once those blocks are quantized (MEMORY.md D-070).

    Args:
        model: A loaded MLX model.
        blocks: Its block stack, as :func:`discover_blocks` returns it.
        batches: Tokenized calibration batches.

    Returns:
        Block zero's inputs and every block's own arguments, batch by batch.

    Raises:
        ArchitectureError: If the loop does not call every block once in order,
            hands a block something other than what the one before it returned,
            hands it an argument that changes with the hidden states, or cannot
            run with its blocks standing in.
    """
    import mlx.core as mx  # noqa: PLC0415

    blocks = list(blocks)
    stack = StackArguments(inputs=[], args=[[] for _ in blocks], kwargs=[[] for _ in blocks])
    for position, batch in enumerate(batches):
        calls = _stack_pass(mx, model, blocks, batch, factor=1)
        _require_stream(mx, calls, blocks)
        for index, args, kwargs in calls:
            if index == 0:
                stack.inputs.append(args[0])
            stack.args[index].append(tuple(args[1:]))
            stack.kwargs[index].append(dict(kwargs))
        # Materialized now, as the capture at one block does: these reach back
        # through the embeddings and the mask construction of this batch.
        mx.eval(
            [
                *_arrays_in(mx, stack.inputs[-1]),
                *_arrays_in(mx, [stack.args[index][-1] for index in range(len(blocks))]),
                *_arrays_in(mx, [stack.kwargs[index][-1] for index in range(len(blocks))]),
            ]
        )
        if position == 0:
            doubled = _stack_pass(mx, model, blocks, batch, factor=2)
            _require_independent(mx, calls, doubled, blocks)
    return stack


def _stack_pass(
    mx: Any, model: nn.Module, blocks: list[BlockRef], batch: mx.array, *, factor: float
) -> list[tuple[int, tuple[Any, ...], dict[str, Any]]]:
    """One forward with every block standing in, and the calls they received."""
    from mlx.utils import tree_unflatten  # noqa: PLC0415

    stand_in = _pass_through_type()
    calls = _Calls()
    last = len(blocks) - 1
    original = tree_unflatten([(block.name, block.module) for block in blocks])
    model.update_modules(
        tree_unflatten(
            [
                (
                    block.name,
                    stand_in(block.module, index, calls, last=index == last, factor=factor),
                )
                for index, block in enumerate(blocks)
            ]
        )
    )
    try:
        model(batch)
    except _CapturedCall:
        pass
    except ArchitectureError:
        raise
    except Exception as exc:
        msg = (
            f"the model's own loop failed with every block standing in as a pass "
            f"through ({type(exc).__name__}: {exc}). A loop that needs more from a "
            f"block than the hidden state it returns, such as keys and values "
            f"handed on to later blocks, is not one the block loop supports "
            f"(MEMORY.md D-070)."
        )
        raise ArchitectureError(msg) from exc
    else:
        msg = (
            f"the forward pass completed without reaching {blocks[last].name!r}. "
            f"The block was found by walking the module tree but is not on the "
            f"path the model actually executes."
        )
        raise ArchitectureError(msg)
    finally:
        model.update_modules(original)

    order = [index for index, _, _ in calls.calls]
    if order != list(range(len(blocks))):
        msg = (
            f"the model's loop called its blocks in the order {order[:12]} rather "
            f"than once each from 0 to {last}. The block loop propagates each "
            f"block's output into the next, which is right only for a loop that "
            f"runs the stack in order (MEMORY.md D-070)."
        )
        raise ArchitectureError(msg)
    for index, args, _ in calls.calls:
        if not args:
            msg = (
                f"{blocks[index].name!r} was called with keyword arguments only. "
                f"MRound identifies the hidden state as the first positional "
                f"argument, which every mlx-lm decoder block uses."
            )
            raise ArchitectureError(msg)
        _hidden_state(mx, args[0], what=f"the first argument to {blocks[index].name!r}")
    return calls.calls


def _require_stream(
    mx: Any, calls: list[tuple[int, tuple[Any, ...], dict[str, Any]]], blocks: list[BlockRef]
) -> None:
    """Refuse a loop that hands a block anything but what the one before returned.

    In this pass every stand in returns the hidden state it was handed, so each
    block must be handed the same array as the block before it, or one equal to
    it: anything else is the loop transforming the stream between blocks, which
    propagation would leave out.
    """
    for (_, before, _), (index, after, _) in itertools.pairwise(calls):
        handed, received = before[0], after[0]
        if received is handed:
            continue
        if (
            received.shape == handed.shape
            and received.dtype == handed.dtype
            and bool(mx.array_equal(received, handed))
        ):
            continue
        msg = (
            f"{blocks[index].name!r} is handed something other than the hidden "
            f"state {blocks[index - 1].name!r} returned: the model's loop changes "
            f"the stream between its blocks, and propagating each block's output "
            f"into the next would leave that change out (MEMORY.md D-070)."
        )
        raise ArchitectureError(msg)


def _require_independent(
    mx: Any,
    calls: list[tuple[int, tuple[Any, ...], dict[str, Any]]],
    doubled: list[tuple[int, tuple[Any, ...], dict[str, Any]]],
    blocks: list[BlockRef],
) -> None:
    """Refuse an argument that changes when the hidden states do."""
    for (index, args, kwargs), (_, args_doubled, kwargs_doubled) in zip(
        calls, doubled, strict=True
    ):
        if same_argument(mx, (args[1:], kwargs), (args_doubled[1:], kwargs_doubled)):
            continue
        msg = (
            f"{blocks[index].name!r} is handed an argument that changes with the "
            f"hidden states of the blocks before it. A recording made from the "
            f"original model cannot stand in for it once those blocks are "
            f"quantized, so the block loop does not support this architecture "
            f"yet (MEMORY.md D-070)."
        )
        raise ArchitectureError(msg)


def same_argument(mx: Any, one: Any, other: Any) -> bool:
    """Whether two arguments a block is handed are the same, value for value.

    Arrays are the same when shape, dtype and every element agree; tuples,
    lists and dictionaries when their members do, in order and by key;
    anything else when it compares equal, which ``None``, strings such as
    ``"causal"`` and numbers do by value and other objects only to
    themselves. That last is deliberate: an object made afresh by every
    forward is not one a recording can stand in for.
    """
    if isinstance(one, mx.array) or isinstance(other, mx.array):
        return (
            isinstance(one, mx.array)
            and isinstance(other, mx.array)
            and one.shape == other.shape
            and one.dtype == other.dtype
            and bool(mx.array_equal(one, other, equal_nan=True))
        )
    if isinstance(one, list | tuple):
        return (
            type(one) is type(other)
            and len(one) == len(other)
            and all(same_argument(mx, a, b) for a, b in zip(one, other, strict=True))
        )
    if isinstance(one, dict):
        return (
            isinstance(other, dict)
            and one.keys() == other.keys()
            and all(same_argument(mx, one[key], other[key]) for key in one)
        )
    try:
        return type(one) is type(other) and bool(one == other)
    except Exception:
        return False


def apply_block(
    module: nn.Module, cache: ActivationCache, *, in_place: bool = False
) -> list[mx.array]:
    """Run ``module`` over every cached input, returning the hidden states.

    This is what propagation is made of. Running the full-precision block gives
    the reconstruction targets; running the quantized block over the same inputs
    gives what the next block will actually see.

    Args:
        module: A block, quantized or not.
        cache: Inputs and the rest of each call, from
            :func:`capture_block_inputs`.
        in_place: Write each output over the input it came from, in
            ``cache.inputs`` itself, and return that list. For a stream whose
            inputs are not read again, this holds one stream and one batch
            where a fresh list holds two streams. Every list that shares the
            inputs' arrays without being ``cache.inputs`` keeps the inputs.

    Returns:
        One output per cached batch, already evaluated.

    Raises:
        ArchitectureError: If the block returns something other than a single
            hidden state.
    """
    import mlx.core as mx  # noqa: PLC0415

    outputs: list[Any] = cache.inputs if in_place else []
    batches = zip(cache.inputs, cache.args, cache.kwargs, strict=True)
    for index, (hidden, rest, keywords) in enumerate(batches):
        produced = block_output(module, hidden, rest, keywords)
        # Per batch rather than at the end: a whole corpus of unevaluated block
        # outputs is the same memory problem the capture above avoids.
        mx.eval(produced)
        if in_place:
            outputs[index] = produced
        else:
            outputs.append(produced)
    return outputs


def block_output(
    module: nn.Module,
    hidden: mx.array,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
) -> mx.array:
    """Run one block on one hidden state and return the hidden state it produces.

    Separate from :func:`apply_block` because the tuning loop calls a block
    inside a differentiated function, one batch at a time, and must not evaluate
    anything while doing so.

    Args:
        module: A block, quantized or not.
        hidden: The hidden state entering it.
        args: The remaining positional arguments the block was captured with.
        kwargs: The keyword arguments it was captured with.

    Returns:
        The hidden state the block produces, unevaluated.

    Raises:
        ArchitectureError: If the block returns something other than a single
            hidden state.
    """
    import mlx.core as mx  # noqa: PLC0415

    produced = module(hidden, *args, **(kwargs or {}))
    return _hidden_state(mx, produced, what="what the block returned")


def piece_bounds(size: int, pieces: int) -> list[tuple[int, int]]:
    """Split ``size`` sequences into contiguous runs, as even as they can be.

    At most ``pieces`` runs and never an empty one; where they cannot be equal
    the first ones are a sequence longer. This is how a step's batch is split
    into micro batches (``TuningConfig.micro_batches``).
    """
    count = max(1, min(pieces, size))
    base, extra = divmod(size, count)
    bounds = []
    start = 0
    for piece in range(count):
        stop = start + base + (1 if piece < extra else 0)
        bounds.append((start, stop))
        start = stop
    return bounds


def require_batch_free(
    hidden: mx.array, args: tuple[Any, ...], kwargs: Mapping[str, Any], *, block: str
) -> None:
    """Refuse a block call whose other arguments may carry the batch.

    A piece of a batch is given the call's other arguments as they were
    captured, which is right for what every ``mlx-lm`` decoder passes today:
    a mask that is the string ``"causal"`` or one array per position pair,
    and no cache. An array with as many dimensions as the hidden state could
    hold one row per sequence, and the piece would then be run against the
    whole batch's, so it is refused rather than guessed at.

    Raises:
        ArchitectureError: If an argument holds such an array.
    """
    import mlx.core as mx  # noqa: PLC0415

    for value in _arrays_in(mx, (args, kwargs)):
        if value.ndim >= hidden.ndim:
            msg = (
                f"{block!r} is called with an array shaped {tuple(value.shape)} beside "
                f"its hidden state {tuple(hidden.shape)}, which may hold one row per "
                f"sequence; micro batches cannot split it, so run with micro_batches=1"
            )
            raise ArchitectureError(msg)


def iter_quantizable_linears(block: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield the linear layers within a block that are candidates for tuning.

    Every ``nn.Linear`` under the block, by type; normalization layers and
    anything else are excluded by the same type test. There is no sensitivity
    rule here: a layer the scheme cannot group is reported by the runner when
    it skips it, not by this walk.

    This is the block loop's view, and it is deliberately narrower than
    :func:`iter_quantizable_modules`. Learned rounding needs activations flowing
    through a matrix product to have anything to optimize against; an embedding
    is a lookup and has none, so it is quantized by round-to-nearest at the
    model level and never appears here.

    Args:
        block: A transformer block.

    Yields:
        ``(name, module)`` pairs, with names relative to the block.
    """
    import mlx.nn as nn_  # noqa: PLC0415

    for name, module in sorted(block.named_modules()):
        if name and isinstance(module, nn_.Linear):
            yield name, module


def predicate_action(model: nn.Module) -> tuple[str, Any] | None:
    """The first of a model's own layers its quantization predicate acts on.

    Several ``mlx-lm`` architectures define ``quant_predicate``, which
    ``mlx-lm`` consults for every module it is about to quantize: ``True``
    quantizes the module as asked, ``False`` leaves it dense, and a dictionary
    quantizes it with other settings, such as a mixture of experts router kept
    at 8 bits. MRound does not honor those answers yet (MEMORY.md Q-010 and
    D-068), so what matters is whether this model has a module for which the
    answer is anything but ``True``. Gemma 4's predicate, for one, speaks only
    for routers, and a dense Gemma 4 has none, so on it the predicate does
    nothing; a property that answers ``None``, as dense Qwen3.5's does, defines
    no predicate at all.

    Every module ``mlx-lm`` could quantize is asked, by the path and with the
    module ``mlx-lm`` would pass, whatever its shape.

    Args:
        model: A loaded MLX model.

    Returns:
        The path of the first module, in path order, the predicate leaves dense
        or quantizes differently, and its answer; ``None`` when it answers
        ``True`` for every module or the model defines none.
    """
    predicate = getattr(model, "quant_predicate", None)
    if predicate is None:
        return None
    for path, module in sorted(model.named_modules()):
        if not path or not hasattr(module, "to_quantized"):
            continue
        answer = predicate(path, module)
        if answer is not True:
            return path, answer
    return None


def refuse_acting_predicate(model: nn.Module) -> None:
    """Refuse a model whose quantization predicate acts on one of its layers.

    Raises:
        ArchitectureError: Naming the first such layer and the predicate's
            answer for it.
    """
    acted = predicate_action(model)
    if acted is None:
        return
    path, answer = acted
    asked = "left dense" if answer is False else f"quantized with {answer!r}"
    msg = (
        f"this architecture's own quantization predicate asks for {path} to be "
        f"{asked}. It exists to protect layers that must not be quantized or "
        "must be quantized differently; MRound does not yet honor it, and "
        "ignoring it would produce a checkpoint that loads and generates "
        "nonsense. See MEMORY.md Q-010 and D-068."
    )
    raise ArchitectureError(msg)


def iter_quantizable_modules(
    model: nn.Module, *, group_size: int
) -> Iterator[tuple[str, nn.Module, bool]]:
    """Yield every module in ``model`` that can be quantized, and say which cannot.

    Covers linear layers and embeddings alike, which is what ``mlx-lm`` does and
    therefore what makes a size comparison against it meaningful. Tied word
    embeddings make that more than a convention: where they are tied there is no
    separate output head at all, so declining to quantize the embedding would
    leave the largest tensor in the model at full precision.

    The third element of each tuple is whether the module is *eligible*. A
    module whose last dimension is not a multiple of ``group_size`` cannot be
    grouped and stays dense. ``mlx-lm`` applies the same rule and applies it
    silently; here it is yielded so the caller can report it, because "this
    model is 4-bit" is false in a way nobody can see if a large layer quietly
    opted out.

    Args:
        model: A loaded MLX model.
        group_size: Weights sharing one scale, along the last dimension.

    Yields:
        ``(dotted_path, module, eligible)``, sorted by path.

    Raises:
        ArchitectureError: If the model's own quantization predicate acts on one
            of its layers (:func:`predicate_action`), which several
            architectures use to protect layers that must not be quantized or
            must be quantized differently. Honoring it needs a deliberate
            decision per architecture rather than a silent override.
    """
    import mlx.nn as nn_  # noqa: PLC0415

    refuse_acting_predicate(model)

    for path, module in sorted(model.named_modules()):
        if not path or not isinstance(module, nn_.Linear | nn_.Embedding):
            continue
        eligible = module.weight.shape[-1] % group_size == 0
        yield path, module, eligible
