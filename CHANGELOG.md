# Changelog

Notable changes to MRound, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow
[semantic versioning](https://semver.org/spec/v2.0.0.html), with the alpha
caveat that public interfaces may change between pre-release versions without a
major bump. Each version is dated by its release tag.

## 0.1.0a8

The release that sets MRound against the reference at its strongest and at its
newest: at the configuration its documentation recommends at 2 bits, and on the
auto-round and the torch a reader installs today, three seeds each. Two tables
move to checkpoints made on the current tree, thirty one comparisons have been
through the task suite, and a suite no longer fills the Mac's memory with what
MLX keeps. Nothing here changes how a model is quantized: tuned again on the
current tree, a 2 bit run and a mixed 2.5 one wrote their checkpoints of October
and September to the byte.

### Added

RESULTS.md and the README set MRound against the reference at the configuration
its documentation recommends at 2 bits, its own SignRound v2 tuning
(`enable_alg_ext`) together with its stronger recipe, 1,000 steps over 512
samples, with MRound at the same recipe: on Qwen2.5-0.5B-Instruct, three seeds
each, MRound is 7.21 percent ahead at mixed 2.5 bits, the two sides' ranges
apart, and 3.07 percent ahead at 2 bits, the ranges overlapping, on every seed
of both (ledger rows 352 to 363). The default recipe's margins against that
tuning are 12.13 and 9.10. On the twelve task suite the two are level at both
points, MRound 0.11 points behind and 0.11 ahead (rows 355 to 357 and 366 to
371). RESULTS.md, "The reference at its stronger recipe", has the tables and
what each of the two settings is worth alone.

RESULTS.md and the README have the zero shot task suite on thirty more rows
(ledger rows 322 to 351), every arm of every row scored: the 2 bit tables on
Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct and the mixed 2.5 one on
Qwen2.5-3B-Instruct, each against both of the reference's tunings, the 4 bit
rows at 1.5 and 3 billion parameters, the 3 bit table's seeds 43 and 44,
SmolLM2-135M-Instruct's three tables, and the reference's stronger recipe. On
the mean of twelve tasks MRound is 2.57 and 2.86 points ahead of the default
tuning at 2 bits at the two sizes, 1.76 at mixed 2.5 and 0.95 at 3 bits over
three seeds, each on every seed with the ranges apart, and 0.67, 1.40 and 0.32
ahead of the reference's own SignRound v2 tuning, the ranges overlapping. At 4
bits the suite calls ties, as the perplexity does. On SmolLM2-135M-Instruct,
whose perplexity margins are the largest of any model here, it calls ties at 4
and mixed 2.5 bits and at 2 bits puts the reference 1.46 points ahead:
unquantized, that model scores near chance on most of the suite. With the two
points above and the three of auto-round 0.17.0 below, thirty
one comparisons have now been through the
suite, on four models up to three billion parameters; every model's original,
scored again in each of the 81 zero shot rows, gives the same figures to the
last digit, and so does every checkpoint scored in more than one row.

RESULTS.md and the README say what auto-round 0.17.0, published on 2026-11-26,
computes differently on the path these comparisons take: its block loss keeps
the last position of each calibration sample, which 0.15.0 to 0.16.1 left out
and MRound always kept, its SignRound v2 tuning compiles the block forward, and
its scheme search gives the fused projections one width. It cannot write the
reference checkpoints the tables face, which stay tables of 0.15.0, 0.16.0 and
0.16.1. The 2 bit table's six reference arms on Qwen2.5-0.5B-Instruct were
produced again under it, on three seeds under each of the reference's tunings.
Its default tuning came out 13.58 percent worse on the means, worse on two seeds
and better on the third, and its SignRound v2 tuning 5.05 percent better. MRound
is ahead of both on every seed, by 38.82 percent on the means against the first,
the ranges apart, and by 4.26 against the second, the ranges overlapping, where
0.15.0's arms put it at 30.52 and 9.10 (rows 364, 365 and 376 to 379). On the
task suite it is 1.72 and 0.33 points ahead, on every seed of both (rows 373,
374 and 389 to 392). At mixed 2.5 bits seed 42's default arm went from 28.4685
to 31.0726, 9.15 percent worse (rows 372 and 375).

RESULTS.md and the README say what the reference's torch is worth at 2 bits.
auto-round leaves torch to whoever installs it, and every table's arms whose
torch is recorded ran on 2.13.0. The same six arms made again on 2.16.0 put
MRound 20.78 percent ahead of the default tuning on the means and 14.91 ahead of
the SignRound v2 one, on every seed of both with the ranges apart, where
2.13.0's arms give 30.52 and 9.10 (rows 387 and 393 to 397). With 0.17.0's arms
that is eighteen pairs of checkpoints in three environments, MRound ahead in
every one and by 4.26 to 38.82 percent on the means of three seeds, so at that
size and width the documents claim who is ahead and not by how much. The newer
torch is no faster on that CPU.

### Changed

The mixed 2.5 table on Qwen2.5-0.5B-Instruct holds MRound's checkpoints of the
current tree, in place of September's, against the same reference arms: 20.00
percent ahead of the default tuning where it said 20.68, and 12.13 ahead of the
reference's own SignRound v2 tuning where it said 12.88, on every seed of both
with the ranges apart (rows 215, 216, 219, 220, 223 and 224). Its task suites
were run again (rows 381 to 386): 0.91 and 0.32 points ahead on the mean, where
September's checkpoints gave 0.69 and 0.10. The 2 bit row of
SmolLM2-135M-Instruct was tuned again too, at the learning rate MRound has
followed since 0.1.0a6: 34.64 percent ahead where it said 32.79 (row 380), with
the task suite 1.46 points behind where the earlier checkpoint was 0.14 ahead
(row 388). RESULTS.md keeps what each of them held before.

RESULTS.md counts the reference's size with the zero point its packed formats
store beside every group's scale, as wide as the codes and there under a
symmetric scheme too. MRound's checkpoints are 0.9 to 5.4 percent larger than
the reference's at group size 64 and 0.9 at 128, where the documents said 2.4 to
6.2 and 1.2, and its checkpoint at group size 128 is 0.60 percent smaller than
the reference's at 64 and not its equal. No perplexity and no reading changes.
The count gives the tensors auto-round 0.15.0 itself writes, to the byte, when
asked to pack Qwen2.5-0.5B-Instruct in bfloat16 at 2 and at 4 bits. A ledger row
recorded from now on says how many of the reference's bytes are zero points
(`storage.reference_zero_point_bytes`); the rows before it keep the count they
were written with, and `benchmarks/model_weights.json` holds what turns one into
the other.

RESULTS.md says what moved MRound's mixed 2.5 checkpoints on
Qwen2.5-0.5B-Instruct between September and November: one float32 value, 0.5
plus one unit in the last place, which MRound's rounding on MLX took down to 0
until 2026-09-17. With that one construction put back, the current tree writes
the September checkpoint of row 43 to the byte.

The walk that finds the arrays in a block's captured arguments, which the check
before a batch is split reads, is MLX's own `tree_flatten`. Against auto-round
0.17.0 the hand written walk it replaces was the only function ever to reach
the 0.85 gate of `scripts/measure_overlap.py`, at 0.890: a nine line recursion
over lists, tuples and dictionaries, the same idiom as a helper 0.17.0 added for
its TEQ algorithm. The arrays found, and their order, are the same.

### Fixed

A zero shot suite limits the memory MLX keeps for reuse. MLX holds on to the
buffers it frees until the process comes near the memory macOS recommends for
the GPU, and a suite's batches keep changing width, so little of what it holds
can serve again and the process could end up with most of the Mac. One suite of
this project was killed from outside while it scored. `mround eval` and the
evaluator behind it now have MLX keep about 4 GB, put the earlier limit back at
the end, and give on the progress line the most it held after any batch. The
first five suites under the limit held at most 5.0 to 10.6 GB, took about a
fifth less time than those before it, and gave every figure an earlier suite had
given of the same checkpoints.

Continuous integration can pass again. In the releases 0.1.0a4 to 0.1.0a7 its
type check stopped at the import of `huggingface_hub`, which that job does not
install and mypy's settings did not list, and GitHub has since retired the macOS
14 image it asked for. On 0.1.0a7 every unit test that ran there passed. They
now run on macOS 26, the oldest system MRound supports, and on Linux, and two
tests read the workflow: no macOS image in it is older than MRound's floor, and
every package a type checked file imports is installed by the job or listed as
untyped.

`scripts/measure_overlap.py` measures each function on its own source. The
tokenizer puts the dedents that close a block on the next statement's line, so a
function's tokens opened with the dedents of the code above it, and editing one
function could move another's score: rewriting the walk above moved the
function after it, itself unchanged, from 0.788 to 0.798 against auto-round
0.14.2. Leading dedents are now dropped. Against every corpus measured nothing
reaches 0.80: 0.795 against auto-round 0.14.2, 0.750 against 0.15.0 and 0.15.1,
0.736 against 0.16.0, 0.16.1 and 0.17.0, and 0.771 against transformers 5.15.0.

### Tests

The ledger's tests hold every zero shot row's original to the first of its
model, each MRound checkpoint scored beside both of the reference's tunings in
rows 330 to 367 to its other row, and the task tables RESULTS.md prints from
three seeds, or from two rows side by side, to the ledger: each is printed again
from the rows it cites and must appear in the document as it stands. So are the
tables of the stronger recipe and of auto-round 0.17.0, and the
two tables on three seeds are held to one configuration, to their margins and to
whether their ranges are apart. Every line of every table in RESULTS.md that
sets a reference beside MRound is read back too: its perplexities and its
percentage must be those of the rows it cites, and a mean line the means of the
lines above it.

The walk's tests hold it to every array in a nested argument, in order, and to
nothing else, an object holding arrays included; the similarity check's hold a
function after a deeply nested one to the tokens it has after a flat one.

## 0.1.0a7

The release that quantizes nineteen model families at its own defaults and
generates from every checkpoint in stock `mlx-lm`, and whose defaults changed
twice on the way: a uniform run keeps the tensors outside its blocks at the
model's own precision, and where the tokenizer opens every text with its
beginning of sequence token a run calibrates on staggered sequences. Set against
round-to-nearest at 4 bits, MRound is ahead on eighteen of the nineteen, by 3.61
to 43.46 percent, and level on Granite 3.3 2B. It is set for the first time
against two other methods, GPTQ and AWQ, and is ahead of both at 4 bits on
Qwen2.5-0.5B-Instruct; against the reference the 4 bit bar now reaches seven
billion parameters, a tie at every size, and 3 bits, where MRound is ahead over
three seeds a side. Qwen3.5 can be quantized, every block is handed the
arguments the model's own loop hands it, and MRound requires macOS 26 or later.
The ledger grows from 238 rows to 321, appended and never edited, its first 238
the same to the byte. From this release on, a wheel built from the public tree
is attached to the release.

### Added

`api.keep_remainder_dense` writes a checkpoint made with the tensors outside
its blocks rounded again with them kept at the model's own precision, without
tuning anything: a run's tuned blocks do not depend on those tensors, so its
block layers are read back out of the checkpoint and written to the bit, and
everything else is read from the original model, whose snapshot must be the one
the run read. Its run record says how it was made. It refuses a mixed or
asymmetric checkpoint, one already dense, and one whose stored tensors are not
what MRound's export writes.

`api.quantize` takes `packing`, and `mround quantize` `--packing`, how the
corpus's documents become calibration sequences: `"filter"`, the reference
implementation's, `"concat"`, the reference's own option, and `"staggered"`,
which keeps the reference's documents but starts every other sequence a few
tokens into its document, without the tokenizer's beginning of sequence token,
as a window of an evaluation that does not open a text starts. Left unset, it
is read off the tokenizer (see Changed). A name it does not know is refused
before anything loads, and the packing is recorded with the corpus's hash.
`scripts/support_matrix.py --variant staggered` runs a cell calibrated so.

RESULTS.md and the README set MRound against two other methods, GPTQ and AWQ as
`mlx-lm` 0.32.2 implements them, at 4 bits on Qwen2.5-0.5B-Instruct, each tuned
on the very tokens MRound's checkpoint was tuned on and quantizing the same
layers into the same bytes (ledger rows 255 and 257 to 259): MRound 2.11 and
5.05 percent ahead on perplexity, and 0.56 and 1.26 points ahead on the task
suite's mean. GPTQ there is computed from the model in float32, since as
`mlx-lm` ships it, forming its Hessians in bfloat16, five of the model's 168
damped Hessians have no Cholesky factor (row 254, retracted).

RESULTS.md publishes the support matrix: a member of each of nineteen model
families at `quantize`'s defaults, set against round-to-nearest and the
original, MRound ahead on eighteen and level on Granite 3.3 2B, every checkpoint
generating in stock `mlx-lm`. `scripts/support_matrix.py --stage table` prints
that table from the ledger alone, each member's latest row of its cell at the
defaults, and a test holds the published copy to it, one test a member besides.
`--stage packing` loads each member as `quantize` does, its weights left on
disk, says which packing `quantize`'s default makes of its tokenizer, and fails
where the matrix records it otherwise.

`scripts/support_matrix.py --stage probe` asks of a small member of each of
twenty model families, without tuning anything, what would stop a run or spoil
it: the configuration, the load and the snapshot it read, what `quantize` would
refuse, block discovery and coverage, the mask and position information every
block is handed, at the length the member will be calibrated at, set against
block zero's and against the block loop's own recording of them, propagation
across every pair of blocks, and the original's generation in `mlx-lm`.
`--list` names the twenty, among them Phi-2 and, run after the others, Gemma 4.

`scripts/support_matrix.py --stage cells` runs the matrix itself: each member
quantized by `quantize`'s own defaults at the default recipe, set against
round-to-nearest at the same scheme and coverage and against the original on
perplexity, and generated from in stock `mlx-lm`, the original and the
checkpoint each loaded by `mlx-lm` itself, with a ledger row each. The members
run shortest predicted first, each in a process of its own; one predicted past
the memory budget runs in the fewest pieces that fit, and says so; a queue
stopped part way resumes where it stopped, a cell that stopped after its tuning
keeping the checkpoint the tuning made.

Two more stages of `scripts/support_matrix.py` read what the cells left.
`--stage diagnose` takes a cell's two checkpoints apart without tuning
anything. It always scores the three again with each arm's divergence from the
original, window by window and by position in a window, and then the views
`--views` names: the tensors outside the blocks replaced in both arms by the
original's own, rounded at 6 and at 8 bits and kept, each with the bits per
weight the checkpoint would store; every window begun with the tokenizer's
beginning of sequence, as every calibration sequence is, for a tokenizer that
begins its texts with one; MRound's blocks put into round-to-nearest's
checkpoint one after another; and each block's error at a window's first
position and elsewhere. A view taken again joins the report that was there.
`--stage recurrence` compares a model's logits with its gated delta rule run as
`mlx-lm`'s kernel, as the chunked form MRound tunes through, and as that form
with its own arithmetic on the CPU stream, which sets the GPU's rounded
products apart from the rule's arithmetic. `--variant` runs a cell at a change
to the default recipe, as a cell and a row of its own; `outliers` turns the
outlier suppressed loss on at 4 bits.

RESULTS.md has the zero shot task suite at 8 and 3 bits: Qwen2.5-0.5B-Instruct
at each width against round-to-nearest and the original, a tie at 8 bits, MRound
0.02 points ahead on the mean of twelve tasks, and MRound 5.50 points ahead at 3
bits, taking back 64.7 percent of what rounding loses on that mean, where the
perplexity says 86.0 (ledger rows 239 and 240). The suite was run twice, a day
apart, and every figure of the second run is the first's to the last digit
(rows 241 and 242).

RESULTS.md and the README have the reference's bar at 4 bits from 1.5 to 7
billion parameters and at 8 and 3 bits, its default tuning at seed 42 on the
Linux machine's integrated GPU (ledger rows 243 to 247): at 4 bits the reference
is 0.23, 0.54 and 0.25 percent ahead on Qwen2.5-1.5B, 3B and 7B Instruct, each a
tie inside the 1.17 percent its own 4 bit productions span, though all three go
its way on one seed a side; at 8 bits a tie, and at 3 bits MRound 1.52 percent
ahead. The task suite on those two rows (ledger rows 248 and 249) calls 8 bits a
tie, MRound 0.22 points ahead on the mean, and puts MRound 0.72 points ahead at
3 bits, taking back 64.7 percent of round-to-nearest's loss on the mean where
the reference takes back 56.2.

RESULTS.md sets the evaluator's accuracies for the unquantized
Qwen2.5-0.5B-Instruct against those the reference's authors publish on two
model cards: within 0.24 points of every figure on Intel's card on ten tasks,
at most 0.17 of a task's standard error, closer than the two cards are to each
other; a test holds it.

New public names: `api.keep_remainder_dense` and the `KeptRemainderResult` it
returns, and `api.SOURCE_FILES`, the files a checkpoint carries from its source;
in `mround.pipeline.calibration`, `default_packing`, `Packing.STAGGERED` and
`STAGGER_LIMIT`; the module `mround.pipeline.recurrences`, with
`gated_delta_chunked`, `differentiable_recurrences` and `CHUNK`; in
`mround.pipeline.blocks`, `StackArguments`, `capture_stack_arguments` and
`same_argument`, which record and compare what the model's loop hands each
block, and `predicate_action` and `refuse_acting_predicate`; in
`mround.pipeline.loader`, `MACOS_FLOOR`, `model_positions`, `require_positions`
and `source_directory`, and `ModelBundle`'s `path` and `revision()`; and
`RunSummary`'s `own_arguments` and `chunked_recurrences`. `dense_remainder` now
defaults to `None` in `quantize`, `predict_memory` and `RunShape.of`, which a
uniform run reads as keeping the remainder at the model's own precision and a
mixed run as rounding it at its remainder width, and to `True` in
`quantize_round_to_nearest` (see Changed).

### Changed

Where the tokenizer begins every text with its beginning of sequence token, as
Llama's, Gemma's and Mistral's do, `quantize` now staggers its calibration
sequences by default: every other one starts a few tokens into its document
without that token. Tuned only on sequences that open with it, a model can
fail on text that does not: Llama 3.2 1B ended 22.6 percent behind
round-to-nearest in perplexity on 65,536 tokens of WikiText-2, one window of
eight at 8.8 times round-to-nearest's perplexity, and staggered it is 11.2
percent ahead with that window as good as the rest. Of nineteen model families
at 4 bits, the five whose tokenizer puts that token first were all better
staggered, by 0.06 to 41 percent; the fourteen whose tokenizer puts none, which
keep the reference's sequences, moved by -4.3 to +2.5 percent, a draw on the
whole. Staggering costs no time or memory. The run says which it chose once the
tokenizer is read, and MRound's comparisons with the reference implementation
ask for `"filter"`, so that they hold the reference's data whatever the
tokenizer.

A uniform run keeps the tensors outside the block stack, the embeddings and an
untied output head, at the model's own precision by default, as the reference
implementation keeps a tied output head and never quantizes embeddings outside
its GGUF path; until now they were rounded at the run's width. Measured at 4
bits on nineteen model families, rounding them was 90 to 99 percent of what
MRound's checkpoints of GPT-2, Pythia, SmolLM3 and Phi-4-mini lost, on the
logarithm of perplexity, and keeping them costs 0.46 to 8.55 bits per weight,
so a checkpoint of a small model with a large vocabulary is now well above 4.5
bits per weight overall. `dense_remainder=False`, or
`mround quantize --round-remainder`, rounds them as `mlx-lm`'s own conversion
does, and a mixed run rounds them at its remainder width as before. `quantize_round_to_nearest`
keeps them by default too, so that built with no argument it rounds what a run
rounds. The run record states what the run did, `mround quantize` says it
before it starts, and `api.predict_memory` predicts the run the default makes.
The reason a checkpoint records for them is now "dense, as the tensors outside
the blocks are kept".

`scripts/support_matrix.py` counts a cell as done only at that default: a cell
done with the remainder rounded is run again without tuning, its checkpoint
written again with the remainder kept, round-to-nearest built at the same
coverage, and both scored and generated from again, a row of its own; such
cells go first in the queue. A diagnosis states the checkpoints it was taken
of, and keeps a view of an earlier report only when that report was taken of
the same ones.

A model whose architecture defines a quantization predicate is refused only when
the predicate acts on one of its own layers, leaving it dense or quantizing it
with other settings, and the refusal names that layer: a dense Gemma 4, whose
predicate speaks only for mixture of experts routers, is no longer refused. The
refusal now comes right after the load; it came after the whole block loop,
once the model had been tuned.

Loading a model tells `transformers` not to run a repository's own code, as
`mlx-lm`'s own `convert` does. Told nothing, it stopped any command loading a
repository whose tokenizer is its own Python, InternLM 2.5's for one, to ask on
the terminal for 15 seconds whether to run that code, and an answer of yes ran
it.

A model whose configuration names its own Python (`auto_map`) is no longer
refused: its checkpoint carries the source's `*.py` files and its
`generation_config.json`, as `mlx-lm`'s own `convert` copies them. Phi-4-mini
and InternLM 2.5 were refused for this alone.

Calibration and scoring sequences longer than the positions a model declares are
refused right after the load. MLX reads past the end of a table of positions
without an error, so GPT-2, whose 1,024 positions are such a table, would have
been calibrated at the default 2,048 tokens on garbage. `mround evaluate` scores
a window no longer than the model's positions, and the line it prints says
which.

When `mlx-lm` refuses a checkpoint for parameters its model lacks, the error
names the first four of them and how many more, where it named none.

The run record beside a checkpoint, `mround_run.json`, names the snapshot of a
Hub repository the weights were read from, `model_revision`, so that a
repository updated since says so, and the modules whose gated delta rule ran
chunked while the blocks were tuned, `chunked_recurrences`.

The 4 bit Qwen2.5-1.5B-Instruct row of RESULTS.md and the README is the mean of
three calibration seeds a side (ledger rows 245, 250 and 251), where it was seed
42 alone. On that seed the reference was 0.23 percent ahead, and at 3 and 7
billion parameters it is ahead too, on one seed a side; over three seeds MRound
is 0.57 percent ahead on the means and ahead on two seeds of three, inside the
reference's own spread over them, 0.99 percent, so the row is a tie, as it was,
and at the one size measured again the sign the three sizes shared was a draw. A
test holds the three rows to one configuration and to that reading.

The 3 bit row of RESULTS.md and the README is the mean of three calibration
seeds a side as well (ledger rows 244, 252 and 253), where it was seed 42 alone,
on which MRound was 1.52 percent ahead. Over three seeds MRound is 4.57 percent
ahead on the means and ahead on every seed, past the reference's own spread over
them, 3.72 percent, and its worst draw is better than the reference's best: at 3
bits MRound beats the reference, on the one model measured there. A test holds
the three rows to one configuration and to that reading.

MRound requires macOS 26 or later, as the definition of a stable release says,
and checks it: the loader, the API and `mround doctor` refuse an older macOS
with the version they found, where before they checked only for macOS on arm64.
The version is read from the kernel's release, Darwin 25 being macOS 26, since a
Python built against an older SDK may be shown a compatibility version instead
of the real one. Every measurement here was made on macOS 26 or later; MLX
itself installs from macOS 14, and the reference implementation still runs
there. The README and the guide state the floor.

The run ledger refuses a record holding a number that is not finite:
`append_record` raises before it opens the ledger, since NaN and infinity are
not JSON and a line once written is never edited. One line written before this,
a GPTQ arm's perplexity that was not a number, is retracted in the ledger, and
a test holds every other line to strict JSON.

### Fixed

Qwen3.5 can be quantized. `mlx-lm` runs its linear attention layers' gated delta
rule as a Metal kernel, which MLX cannot differentiate, so the first step of
tuning stopped with `[Primitive::vjp] Not implemented for CustomKernel`; and the
loop over the tokens `mlx-lm` falls back to would keep every step's state for
the backward, tens of gigabytes a layer. While the blocks are tuned, and while
a mixed run's scoring differentiates the model, the rule runs in a chunked form
that is the same arithmetic rearranged, its outputs, state and gradients held
to `mlx-lm`'s loop to float32 rounding; the checkpoint runs `mlx-lm`'s kernel as
before.

The block loop hands every block the mask and position information the model's
own loop hands it, where it handed every block what block zero is handed. On a
model that mixes kinds of layer that is wrong: Qwen3.5's full attention layers
and LFM2's attention layers were handed block zero's arguments, which carry no
mask, and so were tuned and propagated attending in both directions, and Gemma
3's global layers, past its 512 token window, would have been tuned under the
window. The
arguments are recorded for every block in one pass of the model's loop that
computes no block and reads no weight; a model whose loop changes the stream
between blocks, or hands one an argument computed from the blocks before it, is
refused before any tuning. The run record names the blocks handed arguments of
their own.

The published test suite passes with the package installed from a wheel. One
test failed there: the check that the license header walk covers every authored
directory, which in site-packages finds the package alone. It skips outside a
checkout now.

The tree carries the two manifests of the reference's auto-round 0.16.1
environment, `benchmarks/environments/1bac39834659eaf4.json` and
`bb8f57ebeb21c400.json`, which 0.1.0a6 left out although ledger rows 193 and 194
cite the first. A test now holds every manifest a ledger row cites to being
present beside the ledger.

## 0.1.0a6

The release that matches the reference's learning rate at 2 bits and scores a
mixed precision run's layers by the size of what it scores, and in which every
run says how long it will take before it starts. At the reference's rate
MRound's 2 bit result on Qwen2.5-7B-Instruct moved from about six percent behind
both of the reference's tunings to about two percent ahead of each, on every
seed; scoring as the reference does from 2.5 billion weights in the scored
layers up, MRound's own allocation at mixed 2.5 bits on Qwen2.5-3B-Instruct
leads both of the reference's tunings on every seed, where it trailed the
reference's own SignRound v2. The ledger grows from 129 rows to 238, appended
and never edited: every 2 bit table measured again at the new rate on one tree,
the task suite on the new 0.5B checkpoints, mixed 2.5 bits at three billion
parameters and the gradient comparison behind the new default, the controls for
auto-round 0.16.1, and MRound against round-to-nearest at 4 bits from 0.5 to 7
billion parameters and at 8 and 3 bits, with the memory and time of every size.

### Added

New public names, every new argument and field defaulting to what the code did
before: `mround.planner.timing` with `predict_time`, `predict_run_time` and the
`TimePrediction` they return; `mround.planner.sensitivity.gradient_source_for`,
the rule `sensitivity_gradients="auto"` applies; `RunSummary.timing_record`, the
loop's time for the run record; and `ScoringProgress`'s `preparations_left` and
`preparation_seconds`, which the corrected estimate below reads.

RESULTS.md has a section on 8 and 3 bits: Qwen2.5-0.5B-Instruct at each width
against round-to-nearest, level at 8 bits, where round-to-nearest is already
within 0.02 percent of the original, and 56.33 percent ahead at 3 bits, taking
back 86.0 percent of what rounding loses (ledger rows 237 and 238).

Every run says how long it will take before it starts, beside its predicted
memory, and `mround quantize --dry-run` says it too: the seconds the run records
at the pace of the 32 GB M5 MacBook Pro that MRound's measured runs were made
on, by a rule fitted on fifty five of them (`mround/planner/timing.py`), which
took 0.91 to 1.35 times what it predicts. On another Mac the figure is that
machine's, a reference point. `mround_run.json` records the prediction as
`time_check`, and under `result.timing` each block's seconds and search seconds,
the time between the blocks, and the seconds of the remainder and the export,
which no run timed before.

RESULTS.md sets Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct at 4 bits against
round-to-nearest too: MRound 5.65 and 7.17 percent ahead, taking back 57.9 and
68.0 percent of what rounding loses, so across the four sizes the share follows
round-to-nearest's own loss rather than the size (ledger rows 234 to 236). The
Qwen2.5-0.5B-Instruct row at 4 bits is the current tree's: it writes the
published checkpoint again to the byte (row 233). The README states peak memory
and time from 0.5 to 7 billion parameters for the first time.

RESULTS.md sets Qwen2.5-7B-Instruct at 4 bits against round-to-nearest at the
same width, group size and coverage, where no reference arm exists: 7.5829
against 7.6402, the original 7.3308, MRound 0.75 percent ahead and taking back
18.5 percent of what rounding loses, where on Qwen2.5-0.5B-Instruct it takes
back 74.3 percent; it states no bar. The run took 57,008 s on a 32 GB Mac and
peaked at 28.84 GB, its checkpoint the first written in two shards. At 2 bits
round-to-nearest scores 3,306.87 on the same model (ledger rows 230 to 232).

`quantize_round_to_nearest` takes `dense_remainder`: it then rounds only the
linear layers inside the transformer blocks, the ones `quantize`'s block loop
tunes, and leaves every tensor outside them at the model's own precision, as
`quantize` does with the same flag, so that a run made with it has a
round-to-nearest baseline that rounds the same tensors. Off by default, as in
`quantize`.

RESULTS.md and the README state, for the first time, the Qwen2.5-1.5B-Instruct
table at 2 bits against the reference's own SignRound v2 tuning and the
Qwen2.5-7B-Instruct table at 2 bits against both of the reference's tunings.

RESULTS.md and the README say what auto-round 0.16.1, the reference's patch
release of 2026-10-15, changes on the path the comparisons take: nothing that
computes a number, by a reading of every file it changed and by the two
releases run side by side at toy budgets, and at the published recipe its two
arms are the 0.16.0 checkpoints to the bit.

RESULTS.md and the README state the Qwen2.5-3B-Instruct table at mixed 2.5 bits
against both of the reference's tunings, with MRound tuned at its own
allocation, which trails the reference's SignRound v2 tuning, and at the
reference's, which leads both tunings on the means: there the allocator is what
MRound loses on.

They state a third such table, MRound's own allocation scored with `quantize`'s
`sensitivity_gradients="own_width"`, a gradient at each width's own quantized
point as the reference scores, which leads both of the reference's tunings on
every seed: the default's gradients, taken once at the widest width, were what
MRound lost on there. It is now what MRound produces at that size by default
(Changed, below), and the first table is what it produced before.

RESULTS.md states both gradient sources at mixed 2.5 bits on
SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, three seeds each on one tree
(ledger rows 207 to 224), which decided the change below. It says that the
widest width's gradients, run again on the current tree, reproduce the published
SmolLM2-135M-Instruct table exactly and score 0.85 percent higher than the
published Qwen2.5-0.5B-Instruct table on its mean, MRound's lead there moving
from 20.68 to 20.00 percent against the reference's default tuning and from
12.88 to 12.13 against its own SignRound v2. It no longer calls the reference's
leaving its widest option unused a property of the two allocators: given the
reference's gradients, MRound's allocator leaves it almost unused too.

`quantize` takes a mixed run's allocation as `plan`, a width per block layer,
with `average_bits`: the run skips its scoring pass and the allocator and tunes
each layer at the width given, refusing a plan that leaves out a layer a scored
plan would cover, names one it would not, or uses a width off the menu, and it
reports the plan's size against the budget rather than holding it there.
`mround.pipeline.scoring.eligible_block_layers` names those layers. Tuning at
another planner's allocation, the reference's for one, tells the two planners
apart from the two tunings.

### Changed

A block whose tuning did not lower its loss now says it "reverted to its untuned
rounding" where it said "reverted to round-to-nearest": a run that searched its
scales, as every run below 4 bits does by default, keeps nearest rounding at the
searched scales, which is not round-to-nearest.

A mixed precision run takes its scoring gradients by the size of what it scores.
`quantize` and `plan_mixed_precision` default to `sensitivity_gradients="auto"`:
from 2.5 billion weights in the scored layers up, a gradient at each width's own
quantized point, as the reference scores (`"own_width"`), and below, one
gradient per batch at the widest width with every width's perturbation scored
against it (`"widest"`), the default until now; either can still be named, and
anything else is refused. Measured at mixed 2.5 bits on three seeds, each
width's own gradients score 18.1 percent worse than the widest width's on
SmolLM2-135M-Instruct and 10.9 on Qwen2.5-0.5B-Instruct, on every seed, and 5.29
percent better on Qwen2.5-3B-Instruct, whose scored layers hold 2.77 billion
weights (ledger rows 207 to 224, and 181 to 186 against 201 to 206). Every
published mixed table at 135 million and half a billion parameters is unchanged,
and at 3 billion the table of MRound as it ships is the one that leads both of
the reference's tunings on every seed. Qwen2.5-1.5B-Instruct, at 1.31 billion,
takes the widest gradients and Qwen2.5-7B-Instruct the other, neither measured
at mixed precision. A plan's record names the source it took, the one asked for
and the weights it counted (`gradient_source`, `gradient_source_requested`,
`scored_weights`), and `examples/tune_model.py`'s `--scoring-gradients` takes
`auto`, its default.

Below 4 bits the learning rate follows the reference's rule: the constant in
`lr = c / iters` doubles to 2.0 only at a budget of 1000 steps or more, where
MRound doubled it at every budget. At the standard 200 steps a 2 or 3 bit run
now starts at 0.005, the reference's rate, where it started at 0.01; at 1000
steps or more, at 4 bits and above, and in a mixed precision run at its default
reading, which takes the rate from its 4 bit base, nothing changes. Measured
with the outlier suppressed loss on, the reference's rate is the better one: on
Qwen2.5-7B-Instruct at seed 43 it scores 12.7227, ahead of both of the
reference's tunings (13.0874 and 12.9913), where the earlier rate scored 13.6403
(ledger rows 153, 154 and 137), and on Qwen2.5-3B-Instruct it is 2.20 percent
better on the mean of three seeds (rows 151 to 158 against rows 124 to 126). The
uniform 2 bit tables were measured again at the new rate, every seed of every
size on one tree (rows 151 to 174), and RESULTS.md and the README lead with
them: MRound is ahead of the reference's default tuning by 30.52, 17.21, 15.42
and 1.96 percent from Qwen2.5-0.5B-Instruct to Qwen2.5-7B-Instruct and of its
own SignRound v2 tuning by 9.10, 6.38, 3.43 and 2.05, on every seed; the earlier
rate's tables stay in RESULTS.md as its record. `examples/first_quantization.py`
prints 28.8 and 18.6 percent at 2 and 3 bits where it printed 41.0 and 22.2: on
its one synthetic layer the doubled rate learned more, and GETTING-STARTED.md
shows the new table.

RESULTS.md names the basis of the longer recipe's effect: it helps the reference
about three times as much as it helps MRound in relative terms, 9.30 percent
against 2.93, and about four times as much in absolute perplexity, 2.65 points
against 0.67, where it had said "three times" without saying on which.

RESULTS.md and the README state the zero shot task suite on MRound's current 2
bit checkpoints of Qwen2.5-0.5B-Instruct (ledger rows 175 to 180): on the mean
of twelve tasks MRound is 1.70 points ahead of the reference's default tuning,
on every seed, and 0.13 ahead of its own SignRound v2 tuning, behind on two
seeds of three, which the suite calls a tie. The checkpoints of the earlier rate
scored 2.05 and 0.49 points ahead, both on every seed, and their tables stay as
their record.

### Fixed

The scoring pass's estimate of the time left under `own_width` counted each
width's quantized copy as backward time, so its first line read 102,194 s left
on a Qwen2.5-3B-Instruct pass that took 4,009, and 3,851 to 14,993 s on
SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct passes of 263 to 694. It now
projects the backwards alone and adds the copies still to come at the rate the
built ones took, and the log says when each copy is ready.

## 0.1.0a5

The release that fixes what took the first full run of a 7 billion parameter
model past a 32 GB Mac's memory once its block loop was done. That run,
Qwen2.5-7B-Instruct at 2 bits in four pieces under 0.1.0a4, held its block loop
to 28.84 GB, where the memory check had predicted 28.71, and then went past the
Mac's memory writing its checkpoint. The export now packs one layer at a time
and writes the same bytes, a remainder left dense is no longer rounded first,
and the memory check predicts the two stages after the block loop from what they
hold now. A checkpoint past five binary gigabytes, as a 7 billion parameter
model at 4 bits is, is written in shards, as `mlx-lm` writes its own. The ledger
is unchanged at 129 rows.

### Added

A checkpoint past five binary gigabytes is written in shards, as mlx-lm writes
its own: consecutive runs of tensors of at most 5,368,709,120 bytes each, in
`model-00001-of-0000N.safetensors` and on, with `model.safetensors.index.json`
naming the file each tensor is in, where MRound wrote one `model.safetensors`
whatever the size. A smaller checkpoint is one file, byte for byte as before.
Because mlx-lm loads every `model*.safetensors` in a directory, an export over
an earlier one removes the earlier weight files it does not overwrite. The first
checkpoint to need it is a 7 billion parameter model at 4 bits with its head
kept dense, about 5.8 GB.

`scripts/compare_checkpoints.py` reads a checkpoint across its shards, each
tensor from the file that holds it, and refuses a directory in which a tensor is
in two files or the index disagrees with the files.

### Fixed

The export packs one layer at a time. It built every layer's packed codes
lazily and evaluated them all as it saved, which held about four bytes a weight
above the codes at once: the first full run of a 7B model, Qwen2.5-7B-Instruct
at 2 bits in four pieces, peaked at 28.84 GB in its block loop and at 35.95 GB
in its export, past the 32 GB Mac it ran on. Packed a layer at a time, the
export holds the packed checkpoint beside the one layer being packed, and
writes the same bytes.

A run with `dense_remainder` no longer rounds the tensors outside the blocks
before leaving them dense. It rounded each one and set the result aside, which
held 15.9 GB at once for that 7B model's embedding and head and spent two scale
searches over them.

The memory check predicts both stages from what they hold now, rule
`2026-10-18`: a remainder left dense holds the codes and the tensors and
nothing more, a rounded one 7.4 float32 copies of the tensor being rounded and
the scale search's slices over it, and the export the packed checkpoint beside
eight bytes a weight of the layer being packed. `api.predict_memory` takes
`dense_remainder`, as `api.quantize` does. On that 7B run the rule had
predicted the block loop's peak to half a percent, 28.71 GB against 28.84, and
the two stages after it at 17.83 and 11.15 GB, where they reached 25.02 and
35.95.

### Tests

`tests/unit/test_runner_memory.py` holds the export to one layer's widened
codes and to the bytes each layer packs to alone, and a dense remainder to
rounding nothing; each test fails with its fix removed.
`tests/unit/test_memory_rule.py` holds the rule to the 7B run as well, six runs
and the probe's eleven configurations, and to that run's discarded rounding,
and `tests/unit/test_memory_check.py` and `tests/unit/test_api_run_record.py`
hold the dense remainder to staying dense and to reaching the prediction. 68 of
69 mutations of the rule and 18 of 18 of its wiring fail them.

`tests/unit/test_mlx_formats.py` holds the shards to mlx-lm's limit, names and
index, a tensor past the limit to a shard of its own, and an export over earlier
ones to leaving none of their weight files, and has mlx-lm's own loader read a
tiny model from five shards as from one file, the first test in which mlx-lm
loads an MRound checkpoint. `tests/unit/test_compare_checkpoints.py` reads
sharded checkpoints, MRound's among them, and refuses the inconsistent ones.
Thirteen mutations of the new code all fail them. The published suite collects
1,364 tests where MLX is installed, against 1,329 at 0.1.0a4.

## 0.1.0a4

The release that makes memory something a run predicts rather than discovers. A
uniform run no longer holds the whole model, a tuning step can run its batch in
pieces, and every run predicts its peak memory from the model's configuration
before it loads anything, refusing a run that would not fit and naming the
number of pieces that would: four for Qwen2.5-7B-Instruct on a 32 GB Mac, by
that prediction, though no 7 billion parameter model has been quantized end to
end yet. The ledger grows from 116 rows to 129, appended and never edited: the
2 bit table on Qwen2.5-3B-Instruct under each of the reference's two tunings,
the fourth model and the first above two billion parameters; controls showing
that the reference repeats its checkpoints to the bit across a reinstalled
system, another release of a GPU's compute runtime and a later release of its
own, auto-round 0.16.0; and two rows showing that the memory work moved no
checkpoint, and what running a step in pieces does move.

### Changed

`mround_run.json` measures the two stages after the block loop, `remainder`,
the tensors outside the blocks rounded to nearest, and `export`, and the run's
peak is the whole run's, the export included, where it was the block loop's.

The block loop holds less memory and computes the same numbers. A quantization
run loads the model lazily and reads each block's weights when it reaches the
block, releasing the block's quantized layers once the quantized stream has
passed through them, so a uniform run no longer holds the whole model. The
reconstruction targets are written over the reference inputs they are computed
from and the quantized stream advances in place, so two activation streams are
resident while a block is tuned rather than three. The codes wait for the
export at one byte each rather than in float32, in the block loop and on the
round-to-nearest path alike, and the export widens them before adding the
storage offset. On a three block model on MLX's CPU backend every exported
tensor is the same to the bit as before, in four runs: 2 bit searched with and
without quantized inputs, 4 bit with a holdout, and 8 bit asymmetric. On Metal,
row 92's configuration, Qwen2.5-1.5B-Instruct at 2 bits, wrote the same
`model.safetensors` to the byte and peaked at 19.34 GB where it had peaked at
27.27 (row 121). Each
block's progress line now gives its peak and the stage that reached it, and
`mround_run.json` records the peak of every stage of every block under
`result.memory`; the losses measured at both ends of a block's tuning are now
a stage of their own, `score`, apart from the steps, `tune`.

The mixed precision scoring pass holds less memory and computes the same
scores. It held the quantized copy of the block weights the backward runs
through, one float32 perturbation per candidate width and every gradient at
once, and every block's activations through the backward. It now keeps each
width's searched grid rather than its perturbation, rebuilds a layer's
perturbations when the layer's gradient arrives, reduces and drops the
gradients a block at a time from the last block, and runs every block under
gradient checkpointing, so the backward holds one block's activations. On
MLX's CPU backend the scores are the same to the bit, under both gradient
sources. The cost is one more pass through the quantizer per narrower width
per layer per batch, and one more forward through each block in the backward.

The losses measured before and after a block's tuning are taken one batch at a
time rather than as one lazy sum over the batches, which held many batches'
forward passes at once and was the largest stage of a 3B run, 25.42 GB against
the steps' 20.07. The same 3B run now peaks at 20.07 GB, the measurement at
12.43, and writes the same checkpoint to the byte. A mixed precision run loads
the model lazily again once it has scored it, since the scoring pass reads
every weight and the scored model kept them resident through the block loop,
5.4 GB more at a 3B model's first block. With both changes a 3B mixed 2.5 run
peaks at its scoring pass's 23.95 GB, where its block loop had reached 30.11
GB; its block loop holds what a uniform run's does, and it writes the same
checkpoint to the byte.

The scale search takes a layer a slice of rows at a time, each slice's
intermediates near 256 MB, where it held about 270 bytes per weight of the
layer at once: 6 GB for a 3B model's widest layer and 18 GB for a 7B's. Every
group's search is its own, so every scale is the same to the bit.

### Added

A memory check before every run. `api.quantize` and `api.plan_mixed_precision`
predict a run's peak memory from the model's configuration before anything is
loaded, and for a Hub model before its weights are downloaded, and refuse a run
predicted past `memory_budget`, 85 percent of the Mac's memory unless given,
with the stage that sets the peak and the fewest `TuningConfig.micro_batches`
that would fit; `memory_check=False` predicts, records and runs anyway.
`api.predict_memory` makes the prediction alone, on any machine. `mround
quantize` takes `--memory-budget` in GB, `--skip-memory-check` and `--dry-run`,
which prints the prediction stage by stage without loading the model and exits
1 when the run would be refused, so `-o` is required only without it; `mround
doctor` shows the device's memory and the budget. The prediction
(`mround/planner/memory.py`) is a fit to the stage peaks of the five runs on
the current tree, Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct at 2 bits in
eight pieces and Qwen2.5-3B-Instruct at 2 bits and at mixed 2.5, and of eleven
configurations that `scripts/probe_memory.py` measured on Metal, two synthetic
blocks at a model's shape with nothing downloaded: a 7B whole and in two, four
and eight pieces, SmolLM2-135M, Qwen2.5-0.5B and Llama 3 8B, and four sequence
lengths at a fixed number of tokens. Its entrance is accounting, exact to eight
bytes on every run recorded; a step's peak is the larger of its MLP's tensors
and its attention's, not their sum, which the sequence lengths showed; and the
step was fitted to err toward refusing, so every peak is predicted between 1.0
percent short and 8.2 percent over, and the five runs' within 1.1 percent. On a
32 GB Mac it refuses Qwen2.5-7B-Instruct at the standard recipe whole,
predicted at 39.5 GB, and names four pieces, predicted at 28.7. Each run
records its prediction in `mround_run.json` under `memory_check`, beside what
it measured.

`TuningConfig.micro_batches`, and `--micro-batches` on `mround quantize`, run
each tuning step's batch in that many pieces, forward and backward, with the
pieces' gradients summed, so a step holds one piece's activations: for a model
whose step does not fit whole. The step is still the batch's. Each piece's loss
is divided by the whole batch's element count, and the outlier rule's threshold
is taken over the whole batch from a forward pass without gradient before the
pieces run, which costs that pass. The default, 1, runs every batch whole and
writes the same checkpoint as before. A larger value changes only the order of
the step's additions, and on Metal at 2 bits that moved Qwen2.5-1.5B-Instruct's
checkpoint as far as a change of seed and took 1.9 times as long a block in
eight pieces (row 122), so it is for a model whose step does not fit whole. It
is not the reference's `gradient_accumulate_steps`, which makes the batch
larger and which MRound still refuses. The comparison harness takes
`--micro-batches` for MRound's side, puts it in the run's directory name and
records it in the ledger row's `tuning`.

The modules below the API export what these are built from.
`mround.pipeline.loader.read_config` reads a model's configuration without its
weights, and `load_model` takes `lazy`; `mround.pipeline.device` exports
`device_memory`, `active_memory` and `StageMeter`, which keeps the peak of each
stage of a run; `mround.pipeline.blocks` exports `checkpointed_blocks`,
`piece_bounds` and `require_batch_free`, and `apply_block` takes `in_place`;
`mround.core.losses` exports `outlier_threshold` and `piece_loss`;
`mround.formats.mlx_export` exports `narrow_codes`; and `mround.exceptions`
exports `MemoryBudgetError`, which the memory check raises. `BlockResult`
carries each stage's peak, and `RunSummary` the stages before and after the
block loop. Every new argument defaults to what the code did before.

Row 122 is row 121's configuration with every tuning step in eight pieces,
scored against the same reference arm. MRound's allocator peaked at 8.26 GB
against 19.34, its block loop took 16,159 s against 11,004.8 (about 570 s a
block against the 301 of the blocks of row 121 that ran with nothing else on
the Mac), and its perplexity is 21.1863 against 20.8947, 12.35 percent below
the reference's 24.1720 where row 121 is 13.56. The two checkpoints differ in
62.6 percent of their weights and sit 0.33 apart, which is the reference's own
distance between two seeds at 2 bits; MRound's three seeds at that size scored
20.89 to 22.53.

`scripts/compare_checkpoints.py` reads MRound's own checkpoints: MLX's packed
codes, with the scales and biases beside them and each layer's width and group
size from `config.json`. Two packed checkpoints are compared on what they
store, codes and scales, with no lattice inferred; a packed checkpoint against
a fake export is compared on the packed side's stored scales.

Row 121 is row 92's MRound arm produced again after that change and scored
against row 92's reference arm. Both perplexities repeat row 92's to the last
digit, and MRound's allocator peaked at 19,338,070,546 bytes against
27,265,701,016, its resident set at 1.44 GB against 4.03.

Rows 117 and 118 are seed 42's two reference arms of the 2 bit
Qwen2.5-0.5B-Instruct table produced again, the default tuning's (row 88) and
the reference's own SignRound v2 tuning's (row 105), on the Linux machine after
its operating system had been reinstalled and its environment rebuilt. Each
checkpoint is the one its row scored, all 357,826,560 weights, and each row
repeats its original's perplexities to the last digit. The change of operating
system release that RESULTS.md listed among what the two SignRound v2 tables
leave open therefore moved neither tuning at that seed, and the two reference
columns are read as differing in the option alone. On one system the option
made the reference's block loop 13.2 percent longer at that seed, where the
reading across the two systems had given 16.9. RESULTS.md and README.md now say
so where they raised the question, and `scripts/compare_checkpoints.py` prints
the reproduction across a change of operating system beside the reference's
other floors.

Rows 119 and 120 are the same two arms produced under auto-round 0.16.0, the
reference's current release when they were produced, on the same machine and
system. Both checkpoints are the 0.15.0 ones to the bit, and both rows repeat
the perplexities of rows 88 and 105 to the last digit, so the tables, all of
them produced under 0.15.0, hold for 0.16.0 at that point; RESULTS.md says so
under Which release of the reference. Under 0.16.0 the option made the block
loop 14.3 percent longer, where the 0.15.0 pair had given 13.2.

Row 123 is row 91's reference arm, seed 44 of the 2 bit Qwen2.5-0.5B-Instruct
table on the Linux machine's integrated GPU, produced again there after the
reinstall, on another release of the GPU's compute runtime and in its
environment rebuilt. The checkpoint is row 91's, all 357,826,560 weights, the
row repeats row 91's perplexities to the last digit and its device memory to
the byte, and the arm took 4,995.8 s against 4,958.6. The reference's arms on
that GPU repeat themselves across a change of system and runtime as its CPU
arms do; RESULTS.md says so beside the reference's other floors, and
`scripts/compare_checkpoints.py` prints the runtime among the changes that
move nothing.

Rows 124 to 126 are the 2 bit table on Qwen2.5-3B-Instruct, the fourth model
and the first above two billion parameters: seeds 42, 43 and 44, the reference
at auto-round 0.15.0 under its default tuning on the Linux machine's
integrated GPU, in the environment row 123 cites, and MRound on one tree.
MRound is ahead on every seed, 17.2031 against 19.8912 on the mean, 13.51
percent, its worst seed 8.78 percent better than the reference's best, at 6.19
percent more bytes. Against that tuning the 2 bit margin had narrowed from
30.63 percent on Qwen2.5-0.5B-Instruct to 12.25 on Qwen2.5-1.5B-Instruct; at
3 billion it did not narrow further. MRound's allocator peaked at 20.07 GB on
every seed and its block loop took 16,497 to 16,562 s on the Apple GPU,
against the reference's 21,759 to 21,771 s on the integrated GPU. RESULTS.md
has the table and README.md its row, beside a row for the 1.5 billion table
it had left out.

Rows 127 to 129 are the same three Qwen2.5-3B-Instruct arms with the
reference's own SignRound v2 tuning on, each produced on the integrated GPU on
one system and in one environment beside its default twin, and scored against
the same MRound checkpoint. The two implementations are level: MRound is ahead
on seeds 43 and 44, by 4.34 and 2.34 percent, and 2.94 percent behind on seed
42, 1.25 percent ahead on the mean (17.2031 against 17.4211). The option takes
the reference 12.42 percent below its default arms on the mean and closes 92
percent of the gap in mean perplexity, where on Qwen2.5-0.5B-Instruct at 2 bits
it closed 77; it made the block loop 5.4 percent longer, both arms uncompiled.
RESULTS.md, README.md and the paper carry the table, and the paper's Figures
3 and 4 gain the 3B table of rows 124 to 126.

### Tests

`tests/unit/test_results_ledger.py` holds rows 117 and 118 to rows 88 and 105
in every field but those of the system the reference arm was produced on, and
to each other in every field of that system but the tuning, and rows 119 and
120 to rows 117 and 118 in every field but the release and the environment that
carries it, row 121 to row 92 in every field but what producing MRound's arm
cost, row 122 to row 121 in every field but MRound's perplexity, its cost and
the field that names the pieces, row 123 to row 91 in every field but those of
the system its reference arm was produced on, its device memory to the byte,
rows 124 to 126 to one configuration on three seeds, differing in what the seed
decides alone, and rows 127 to 129 likewise and to their default twins in every
field but the reference arm's, whose blocks differ in the tuning alone.
`tests/unit/test_runner_memory.py` holds the memory levers to the bit: the
export from one byte codes against the export from float32 codes at every width
MLX stores, the in place stream against a fresh one, the weights a finished
block gives back and the ones it keeps, the stage peaks, the lazy load reaching
`mlx-lm`, every scale the sliced search gives against the whole matrix's, and
the losses at both ends of a block's tuning to what computing the targets
holds. `tests/unit/test_api_run_record.py` holds a mixed run to tuning a second
lazy load rather than the scored model. `tests/unit/test_micro_batches.py`
holds a step in pieces to the whole batch's loss and gradient, shows that a
threshold taken piece by piece would be another rule, and holds the step's
memory to falling with the pieces. `tests/unit/test_scoring_memory.py` holds
the scoring pass's scores to the bit with checkpointing on and off, its rebuilt
perturbations to the stored ones, and its memory to about one quantized copy of
the block weights and one block's activations.
`tests/unit/test_compare_checkpoints.py` reads packed words packed bit by bit
at every width MLX stores, and a checkpoint MRound's own exporter wrote. Each
lever was shown to fail its test when removed. `tests/unit/test_memory_rule.py`
holds the memory rule to every run and every probe configuration it was fitted
on, stage by stage, and `tests/unit/test_memory_check.py` and
`tests/unit/test_api_run_record.py` hold the check to refusing before the model
loads, to the configuration it reads and to the width the weights loaded at,
and the command line to its budget, its switch and its dry run; 56 of 57
mutations of the rule and 12 of 12 of its wiring fail them. The published suite
collects 1,329 tests where MLX is installed, against 1,027 at 0.1.0a3.

### Infrastructure

`benchmarks/environments/` carries `91d06b756b312979`, the reference's Linux
CPU environment as rebuilt on 2026-10-08 and inventoried by the process that
ran the reference, which rows 117 and 118 cite, and the environment of
auto-round 0.16.0 beside it, `a76996b3cffc0659` as its check inventories it and
`ac1862f7cb75f30a` as the reference's process does, which rows 119 and 120
cite, and `24635a7aabaa22ff`, the integrated GPU's environment as rebuilt on
2026-10-14, which row 123 cites.

## 0.1.0a3

The release in which the measurements outgrew the first two. The ledger grows
from 54 rows to 116, appended and never edited: every three seed table now
faces one release of the reference, auto-round 0.15.0; two tables also face
the reference's own SignRound v2 tuning, which no arm had run before; the
reference has run on two GPUs as well as on CPUs; and five tables have been
through the zero shot task suite this release adds. It also fixes code that
did something other than its documentation said, and corrects the published
documents where a second audit of the repository found them wrong.

### Changed

The run ledger is at schema 2. A row's `environment` block is now stated to be
the machine that wrote the row, which for a head to head row is the machine
that scored it and not the one that produced the reference arm, and two blocks
are added: `reference_environment`, the reference arm's manifest hash, release,
torch build, interpreter, system, host and the device the reference reported
tuning on, read from the sidecar the producing machine writes; and `memory`,
peak figures where a harness observed them, resident set and allocator peak
kept apart. Rows 55 to 79 restate the reference environment of every head to
head row written under schema 1, one `provenance` row each, because the ledger
corrects by appending and never by editing; readers averaging perplexities skip
rows of that kind, whose measurement fields are all null. Every reference arm
recorded under schema 1 ran on a CPU, and each provenance row says how that is
known.
`mround.eval.results.peak_resident_bytes` reports a process's maximum resident
set in bytes on Linux and macOS alike.

The 4 bit Qwen2.5-0.5B-Instruct comparison in RESULTS.md, README.md and the
paper is row 95, the reference under auto-round 0.15.0 on the Linux CPU
against MRound's current tree, in place of row 30, the reference under 0.14.2
on the Mac's CPU against an older tree: 15.2197 against 15.0260, MRound 1.27
percent ahead, where row 30 read 15.0777 against 15.0807, 0.02 percent
behind. The new margin is the size of the 1.17 percent the reference's own
four productions of that configuration span, and at the same bytes the
reference is 0.50 percent ahead (row 96), so the documents call it a tie where
they had said "matches". Every table there now faces auto-round 0.15.0 except the
single seed 2 bit SmolLM2-135M-Instruct row.

RESULTS.md, the README and the paper now say which of the reference's tunings
each comparison faces. AutoRound keeps its own SignRound v2 tuning, a searched
initial scale and, below 4 bits, the outlier suppressed loss, behind its
`enable_alg_ext` option, off by default. Every reference arm up to row 104 ran
with it off, so those margins are against the reference as it ships; rows 105
to 110, under Added, are the arms with it on, and the documents set the 2 bit
and the mixed 2.5 bit Qwen2.5-0.5B-Instruct margins against both tunings. The
section on the reference's longer recipe no longer calls that recipe its best.

### Added

The reference implementation has been run on the Apple GPU, through torch's
MPS backend, held to float32 as its CPU arms were: ledger rows 82 and 83, the
first head to head rows whose reference arm and MRound arm ran on the same
device. RESULTS.md carries the pair with its qualifications. Row 80 is void
and retracted by row 81, the ledger's first `retraction` row; the scoring
harness now refuses two checkpoints that are not the same model before it
scores anything. Row 84 is the reference on the Linux machine's own
integrated GPU, Intel Arc graphics, at mixed 2.5 under auto-round 0.15.0:
2.89 times faster than its CPU arm and 3.03 percent worse. Row 85 is the
reference on the Apple GPU at its own default precision there, bfloat16
under autocast: at 4 bits on Qwen2.5-0.5B-Instruct its block loop is within
seven percent of MRound's on the same GPU, and RESULTS.md now states that pair
beside the float32 one. Row 86 reruns MRound's side of that pair on the
current tree and is the first row with memory on both sides: MRound's MLX
peak and resident set, the reference's resident set, and, in the sidecar
from now on, the reference's device peak with the name of the counter it
came from. Row 87 is the reference at its default precision on the Arc
graphics with the compiler off, since the platform's compiler refuses the
bfloat16 kernels: its fastest and best arm at that seed, and still 20.91
percent behind MRound. Rows 88 and 89 are the 2 bit Qwen2.5-0.5B-Instruct
reference at seeds 42 and 44 under auto-round 0.15.0, produced on the Linux
CPU; with row 33 they make the three seed 2 bit table face one release, the
same one as the mixed 2.5 tables. RESULTS.md, README.md and the paper now
carry that table: a mean margin of 30.63 percent, against 25.67 for the
0.14.2 table it replaces, whose rows 31, 34 and 37 stay in the ledger as the
release comparison. The release moved the reference by 2.30, 0.22 and 25.35
percent on the three seeds, so the statement that it is "worth about three
percent" is now labelled as the mixed 2.5 figure it always was. Rows 90 and
91 are the same two seeds with the reference on the Arc graphics at its
default precision there, uncompiled: 3.5 times faster than the CPU arm at
2 bits as at mixed 2.5, 8.56 and 12.13 percent better than the CPU arms of
the same release, 18.09 and 29.03 percent behind MRound, and the first rows
whose reference device peak comes from a device counter. Comparing the three
release pairs of the 2 bit table code by code found the reference 0.31 to
0.32 from itself at every seed, the seed whose perplexity moved a quarter
included; RESULTS.md reads MRound's distance from the reference's default
checkpoints at 2 bits against that floor: 0.47 to 0.48 relative to MRound's
own weights, 0.45 at 0.5 billion relative to theirs.
Rows 92 to 94 are Qwen2.5-1.5B-Instruct at 2 bits on three seeds, the reference
on the Arc graphics under 0.15.0 and MRound on the current tree: a margin of
12.25 percent, replacing the single seed of row 36 (10.17 percent) in
RESULTS.md and the paper, whose Figure 3 gains a fourth panel. On a GPU the
two implementations take the same 2.2 times as long for three times the
parameters, so the lead that grows with model size against a CPU arm is the
CPU's, and the paper's cost paragraph says so. The same rows carry memory on
both sides: MRound's allocator peaked at 27.27 GB at 1.5B, four fifths of the
Mac it ran on. Rows 95 and 96 are Qwen2.5-0.5B-Instruct at 4 bits at group
sizes 64 and 128, the reference's default being 128, with the reference under
0.15.0 on the Linux CPU and MRound on the current tree: MRound 1.27 and 1.37
percent ahead at the same group size, the reference losing 1.89 percent and
MRound 1.80 to the coarser group. MRound's checkpoint at 128 holds exactly the
tensor bytes of the reference's at 64, because MLX stores a bias beside every
scale, and at that one size the reference is 0.50 percent ahead; RESULTS.md and
the paper carry the pair as a table. MRound's side of row 95 repeats row 86's
configuration and wrote the same checkpoint to the byte, with a wall clock 4.1
percent and an allocator peak 2.5 percent above row 86's.

Rows 105 to 107 are the 2 bit Qwen2.5-0.5B-Instruct table again with the
reference's own SignRound v2 tuning turned on (`enable_alg_ext`), every other
setting matched and MRound's three checkpoints unchanged: 47.7076, 40.2103 and
41.6129 for the reference against 41.2332, 36.9670 and 39.3524, a margin of
9.25 percent where the default arms give 30.63, so most of the 2 bit
Qwen2.5-0.5B-Instruct margin sat between the reference's two tunings and not
between the two implementations. MRound is ahead on every seed, by 5.43 to
13.57 percent, but the two ranges overlap. RESULTS.md carries the table beside
the first one with what it leaves open: the option together with the
reference's stronger recipe, and a change of operating system release on the
machine that produced the two sets of reference arms. A row whose reference
arm was produced from 2026-10-01 on says
in its `reference_environment` which tuning the reference ran (`algorithm`)
and whether its block forward was compiled (`block_forward_compile`).

Rows 108 to 110 are the mixed 2.5 Qwen2.5-0.5B-Instruct table with that tuning
turned on in the same way, MRound's three checkpoints again unchanged: 26.3575,
25.1924 and 25.4831 for the reference against 22.9964, 21.6389 and 22.4770, a
margin of 12.88 percent where the default arms give 20.68. MRound is ahead on
every seed, by 11.80 to 14.11 percent, and here the two ranges stay 2.20
points apart. The option closed 43 percent of the gap in mean perplexity at
this scheme, where it closed 77 at 2 bits, and the reference's allocation was
no part of it: all six of its checkpoints give every layer the same width.
RESULTS.md carries the table under Mixed precision with what it leaves open,
which is what the 2 bit one leaves open, and sets the option beside the
stronger recipe at the one seed that has both.

Rows 111 to 116 score the six pairs of those two tables on the zero shot task
suite. MRound's checkpoints are the ones rows 98 to 103 scored, and their
figures came out identical to the last digit. Against the reference's own
SignRound v2 tuning MRound's mean accuracy over the twelve tasks is 0.49
points ahead at 2 bits, on every seed but by 0.14 and 0.03 on two of them,
where the default arms gave 2.05, and 0.10 points ahead at mixed 2.5, behind
on one seed of three, where they gave 0.69. LAMBADA, its perplexity and
`acc_norm` still favor MRound at every seed of both. RESULTS.md carries both
tables beside the default arms' ones.

`mround eval --zeroshot` runs a zero-shot task suite: the reference
implementation's own default tasks less wikitext (twelve, all log
likelihood), through `lm_eval`'s task definitions and MRound's MLX scoring,
with `--tasks` and `--limit` for narrower runs. `mround.eval.zeroshot`
merges requests that share a model input, so the four answers of an MMLU
question cost one forward, and takes the log softmax normalizer in blocks,
because a single float32 reduction over a vocabulary row on MLX's CPU backend
comes out 1.3e-4 low. `scripts/check_zeroshot.py` runs it beside `lm_eval`'s
own Hugging Face adapter on the same documents, MLX on the CPU and `lm_eval`
in float64, and fails unless every request agrees to float32 arithmetic and
every decision is the same; on the Mac it agreed to 1.1e-4 nats at worst on
SmolLM2-135M-Instruct, twenty documents of each task, and 2.2e-4 on
Qwen2.5-0.5B-Instruct at five. In float32 `lm_eval`'s side is no reference at
that precision: torch's float32 log softmax lifts every token's log
probability, by 3.3e-5 to 1.06e-4 nats on the Mac depending on the
vocabulary, which moved long answers by up to 3.9e-3 nats, and
`--lm-eval-dtype float32` repeats that comparison. The first zero-shot result
is ledger row 97, which RESULTS.md and the paper now carry: the three
checkpoints of the 4 bit Qwen2.5-0.5B-Instruct comparison, scored on the
Apple GPU, with mean accuracies over the twelve tasks of 48.42 percent for the
original, 47.58 for the reference and 47.42 for MRound, a tie as the
perplexity is. Rows 98 to 100 score the three seeds of the 2 bit
Qwen2.5-0.5B-Instruct table against the reference's default tuning (rows 88,
33 and 89) the same way: MRound's mean accuracy is 39.02
percent against the reference's 36.97, ahead on every seed by 1.94 to 2.22
points, with much of the suite at its floor at that width, which RESULTS.md
states beside the table. Rows 101 to 103 score the mixed 2.5 bit
Qwen2.5-0.5B-Instruct table's three seeds, where the suite is equivocal:
42.52 percent for MRound against 41.83, ahead on two seeds and behind on the
third, the sign decided by MMLU, BoolQ and RTE, which swing by up to 11.5
points between seeds of one implementation. Row 104 scores the 4 bit group
size 128 pair: 46.98 for MRound against 47.30, and at the same bytes the
reference is 0.60 points ahead, as it is 0.50 percent ahead in perplexity. On
the GPU the evaluator's log likelihoods sit about
a hundredth of a nat from the CPU's, and the documents state that beside the
tables. The `eval` extra now asks for `lm-eval>=0.4.12`, the release the
evaluator was checked against. The run ledger gains a `zeroshot` kind and a
`tasks` field for those results: one row per head to head row, the original,
the reference and MRound side by side with each task's accuracy, standard
error and document count, naming the row whose checkpoints it scored in
`evaluation.head_to_head_row` and, from row 98, the MLX device that scored
them in `evaluation.mlx_device`.

`scripts/compare_checkpoints.py` compares two fake quantized checkpoints of
one model code by code: it recovers each group's scale from the exported
values, says whether the two sides share a lattice, counts the codes that
moved where they do, and prints the mean relative disagreement the head to
head harness prints. Run on the ledger's own checkpoints it found that two
reference arms differing only in the device they tuned on differ in 64
percent of their weights at mixed 2.5 and 85 percent at 4 bits, as much as a
change of release or of seed, while one seed produced twice on one device
reproduces every weight; RESULTS.md says what that does to the reading of
every weight comparison and every single reference number. The script prints
that floor beside every result, width by width and with the changes each
width's was measured across; the 2 bit figure, 0.30 to
0.34, comes from the three release pairs of the 2 bit table (rows 31, 34 and
37 against 88, 33 and 89), from row 36 against row 92, and from the seed pairs
of rows 88, 33 and 89 and of rows 105 to 107. Between the reference's default
tuning and its own SignRound v2 tuning at one seed it found a difference of
another kind, 0.40 to 0.41 relative to the default checkpoint, with three
groups in a thousand on a shared lattice. Taken relative to the SignRound v2
checkpoint, MRound's checkpoints sit 0.37 from it (the scoring harness's
comparison taken on that denominator, which this script does not compute for a
packed MRound checkpoint) and the reference's default checkpoint 0.43. At
mixed 2.5 (rows 43, 45 and 46 beside rows 108 to 110) the same change of
tuning is 0.284 to 0.285, with seven groups in a thousand on a shared lattice,
where two seeds sit 0.22 to 0.24 apart under either tuning, and layer by layer
the figure follows the width, 0.40 at the 2 bit layers and 0.22 at the 3 bit
ones; the script prints the mixed figure beside the 2 bit one. A
layer's width is read from its left side, so a layer whose two sides share no
lattice is not printed as 0 bit.

Three more scripts serve the ledger. `scripts/retract_row.py` voids a row by
appending a `retraction` row that names it, which is how row 81 retracts row
80; `scripts/backfill_reference_provenance.py` wrote rows 55 to 79 from the
sidecars the producing machines left beside their checkpoints, and stops on any
disagreement with the row it restates; `scripts/probe_reference_device.py`
answers, before a five hour run, whether the reference tunes on a given
accelerator at all or falls back to the CPU. `mround.core.quantizer` exports
`quantize_codes`, and `mround.reference.tuning.round_to_nearest` takes the
`eps` and `init_scale` its MLX counterpart takes.

### Corrected

RESULTS.md said the reference implementation has no Metal path. Its device
manager defaults to the CPU on Apple Silicon and offers `--device_map=mps` as
an override, which rows 82 and 83 exercised; the document now says what it
does and what it found.

RESULTS.md and the paper set the reference's device memory on the Apple GPU,
11.79 GB, beside MRound's 13.58 GB as if the two were in one unit. The
reference's monitor prints binary gigabytes; the figure is 12.66 GB, and the
two are 7.3 percent apart rather than 15.

`api.quantize` resolved the wrong scale initialization when `symmetry` was
given as a string: `symmetry="sym"` at 2 bits fell to the observed range, the
configuration that left SmolLM2-135M-Instruct at a perplexity of 77,365 at 2
bits in August, where the enum resolved the searched grid. `default_scale_init`
now treats the string as the member. A negative `holdout_batches` divided by
zero inside the first block; `quantize` now refuses it before anything loads,
and so does the block runner, as `plan_mixed_precision` refuses a
`scoring_batch_size` below 1 instead of quietly running at 1. `mround_run.json`
now records `quantized_inputs`, which changes how every block is tuned and
cannot be recovered from the weights. `evaluate_perplexity` refuses a token
budget below one, which sliced the text from its end or blamed the data set,
and a one token window, which divided by zero. `save_calibration_set`
substituted its suffix rather than adding it, so `pile.seq2048` was written as
`pile.safetensors` and two names differing after a dot wrote one file. And when
two widths covered the same number of layers, a checkpoint's `config.json`
named as its default whichever came first in a set whose order Python
randomizes per process, so one run could write 2 bits and its repeat 4; it now
names the narrower one, and the loaded model was the same either way. None of
these can move a published number.

The README's Python example passed `output=`, which `api.quantize` does not
take; it is `output_dir=`. The development setups disagreed with each other and
with what a first run needs: environment.yml and CONTRIBUTING.md installed
`.[dev]`, which lacks the model stack, and GETTING-STARTED.md's manual setup
`.[models]`, which lacks the test tools; all three install
`.[dev,models,eval]`. The README said the largest block governs a run's peak
memory, when as built the whole model is loaded; it now says the whole model
has to fit, and gives the two peaks measured. DOCUMENTATION.md now says that
the block loop `quantize` runs keeps the parameters of its last step and
reverts a block whose loss did not fall, where the layer level `tune_layer`
keeps the best measured ones (5.4); that the opposite extreme of a symmetric
group clips a code whenever it lies within half a code of the dominant one,
about 70 percent of Gaussian groups of 64 at 2 bits with unit coefficients, and
not only on an exact tie (5.2.1); that negating a group's codes is not an exact
way to make its scale positive (6.2 and 6.3); that the 43 percent of codes on a
boundary at 2 bits comes from one parity test and is not a property of model
weights (1.2 and 5.7); and that ledger rows 10 to 44 hold the requested 65,536
tokens in `evaluation.tokens` where 65,504 were scored (8.1).

### Tests

The published suite collects 1,027 tests where MLX is installed, against 880 at
0.1.0a2. Besides the tests of everything above, a second audit tightened tests
that could not fail, each shown by a mutation of the code under test that left
it green: a clause of the zero shot check, six ledger tests that skipped
silently when run from outside the repository root, the scale search quality
loop, which never ran at 32 groups, a momentum test that a moving average
passed, and a dequantize sign error the parity suite missed. Ledger tests hold
every row from 55 on to its kind, every zero shot row to the head to head row
it cites, and the rows with the reference's own SignRound v2 tuning to their
default twins.

### Infrastructure

The pre-commit type check installs numpy 2.4.6, as continuous integration
does; without it strict mode failed every numerical file. environment.yml
installs the `models` and `eval` extras with the development tools. NOTICE
lists `datasets` and `lm-eval`. `.gitignore` covers the output folders the
documents tell a reader to type. `benchmarks/environments/` carries two more
package manifests: the reference's environment on the Arc graphics
(`5cf84f77cc0b531e`) and its Linux CPU environment as rebuilt on 2026-10-08
(`5d38c3bb6cad589b`), which no row cites yet.

## 0.1.0a2

A corrections release, one day after the first. A full audit of the repository
found statements in the published documents that the ledger contradicted and
one default the project had already decided against. No measurement changed;
every figure in RESULTS.md is the same ledger row it was.

### Corrected

RESULTS.md said the reference implementation's arms were produced on a Linux
machine. For three of the rows it cites, rows 29, 30 and 35, they were produced
on the Mac's own CPU, as the ledger's `cost.reference_host` recorded. The
document now says which rows ran where. It also described wall clock ratios it
never printed; it now states that no cost ratio is reported, and why.

The mixed precision example in README.md and GETTING-STARTED.md named
`mlx-community/Qwen2.5-0.5B-Instruct`, a repository no measurement used. It
now names `Qwen/Qwen2.5-0.5B-Instruct`, the model every result was produced
with.

`mround.api.plan_mixed_precision` hard coded the searched scale initialization
where `quantize` resolves it from the narrowest width a run can assign, so an
asymmetric plan raised an error about a search nobody asked for. Both entry
points now default to `None` and resolve the same way. The command line's
preview of that resolution includes the remainder width, and `--iters` defers
to the standard recipe as the other recipe flags always did.

### Changed

`TuningResult.losses` from the layer level `tune_layer`, in both the NumPy
reference and the MLX implementation, has one entry per step: the initial loss
was measured once before the loop and again at step zero, and the duplicate is
gone. `initial_loss` is `losses[0]`. Parameters, best step and every loss value
are bit identical to 0.1.0a1, verified on 48 layers across four widths and two
step budgets.

DOCUMENTATION.md fixes three conventions the code already followed and the
specification did not state: which parameters a layer keeps and why the final
update is never scored (5.4), the floor of at least one excluded element in the
outlier suppressed loss (5.5), and the candidate grid, anchor and tie rules of
the searched scale initialization (5.10). Each follows the reference
implementation where the published method is silent and is named as such.

### Tests

Eight tests added and several tightened. The projection bound on the rounding
perturbation is checked at loop level in both implementations and fails when
the projection is removed. The rule that no residual is formed by subtracting
two matrix products is enforced structurally on the numerical layers. The
license header, status marker and no torch checks parse rather than grep, and
the header check covers every authored directory. A Mac without MLX fails a
test instead of skipping the MLX suite. The learning rate excursion tests
assert the exact closed form.

### Infrastructure

Continuous integration and pre-commit pin ruff 0.16.2 and mypy 2.3.0, the
versions the maintainer's gate runs; pre-commit's mypy hook now covers
`examples/` as the gate always did.

## 0.1.0a1

The first public release. Everything below is new, so this entry describes the
state of the project rather than a set of changes against a predecessor.

### The method

Learned rounding by signed gradient descent, implemented twice and checked
against itself. `mround.reference` is a complete NumPy implementation of
SignRound v2's mathematics that runs on any machine and needs no model:
quantizers at every supported width, the learned rounding perturbation, both
loss functions and bit packing, with finite difference verified gradients, and
the mixed-precision allocator beside it in `mround.planner`. `mround.core` is
the MLX port, mirroring it function for function, with a parity suite that
agrees at a median of 0.0 percent on learned rounding.

Uniform quantization at 8, 4 and 2 bits, symmetric and asymmetric, group-wise
and per-channel. The searched scale initialization is the default below 4 bits
for symmetric schemes, which is what makes 2 bits produce a model rather than
noise; at 4 bits it is quality neutral by measurement, so the observed range
stays the default there.

Mixed precision over a menu of widths under an exact size budget, with
gradient weighted sensitivity scoring deciding which layers get which width.
Three levers are set by measurement rather than by taste: gradients are taken at
the widest candidate width, tensors outside the block stack are protected at a
higher width, and the candidate menu is graded rather than binary.

### Interfaces

`mround.api.quantize` and `mround.api.quantize_round_to_nearest`, both writing
MLX checkpoints that `mlx-lm` loads, each with a configuration file beside the
checkpoint that reproduces the run.

A command line with four commands: `quantize`, `eval`, `doctor` and `version`.
`quantize` refuses rather than proceeding when its group size would leave most
of the block stack unquantized, because a run that silently quantizes a third
of a model and reports success is worse than one that stops.

### Measurement

`benchmarks/ledger.jsonl`, append only, one line per quotable number, each
scored row from row 29 on citing a hashed manifest of the machine's full
package inventory under `benchmarks/environments/`. [RESULTS.md](RESULTS.md)
reads from it and cites it by row.

`scripts/measure_overlap.py`, which compares every function in MRound against
every function in an installed reference implementation, as identifier blind
token streams and as syntax tree shapes, so that the claim of independent
implementation can be checked rather than asserted.

### Not implemented

GGUF export, Core ML export and zero-shot task evaluation all raise
`NotImplementedError` with a pointer, and say so in their own docstrings. A test
checks that those markers and the code agree, so neither can drift.

### Known limitations

Measured on three models, all under two billion parameters, on one evaluation
corpus, by perplexity alone. Memory requirements are not yet characterized.
Wall clock comparisons against the reference implementation compare an Apple GPU
against a Linux CPU, because the reference has no Metal path, and are reported
for what a user experiences rather than as a like for like measurement.
