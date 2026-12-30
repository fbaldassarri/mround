# MRound

**Weight-only quantization for language models, built for Apple Silicon.**

MRound compresses transformer checkpoints to 8, 4 and 2 bits by learning each
weight's rounding decision instead of accepting the nearest code. The learning
runs on the Apple GPU through MLX and Metal, and the result is an MLX checkpoint
that `mlx-lm` loads directly.

It is an independent implementation of SignRound v2, written from the published
method. It is not a fork of any existing quantizer and contains no source copied
from one.

> **Alpha.** The method works and is measured against the reference
> implementation on five models, and against GPTQ and AWQ at one point: see
> [RESULTS.md](RESULTS.md), where every number cites the run that produced it. What is not built yet is listed under
> [What is not here](#what-is-not-here). Interfaces may change before 1.0.

---

## Why a Mac

Existing implementations of this method target datacenter accelerators. Their
tuning loops are written for CUDA, Gaudi or Xeon, reaching an Apple GPU only
through an override, and their engineering assumes discrete device memory:
explicit transfers across a bus, activation offload, careful staging of what
fits in 24 or 80 gigabytes.

A Mac is a different machine. Unified memory puts an entire model and its
calibration activations in one address space with no copy across a bus, and a
128 GB Mac Studio has more memory available to a quantization run than most
single discrete GPUs. That inverts the usual constraint: the Mac is a natural
place to *produce* low-bit models, not only to run them.

MRound is built on that premise, and only on that premise. There is no CUDA
path, no ROCm path and no portability layer. Every design decision may assume
unified memory and a Metal GPU.

---

## Install

Requires macOS 26 or later on Apple Silicon, Python 3.11 or later, and MLX
0.32 or later. Intel Macs are not supported, and on an older macOS both
`mround doctor` and the loader refuse with the version they found: every
measurement here was made on 26 or later, with MLX 0.32.0 and `mlx-lm` 0.31.3.
An install takes the newest of both, 0.33.0 and 0.32.2 on 2026-12-30, on which
the test suite passes and nothing here has been measured.

Each release carries a wheel, so installing needs no clone:

```bash
conda create -n mround python=3.11 && conda activate mround
pip install "mround[models] @ https://github.com/fbaldassarri/mround/releases/download/0.1.0a8/mround-0.1.0a8-py3-none-any.whl"
```

To read the source, run the test suite or change something, install from a
clone instead:

```bash
git clone https://github.com/fbaldassarri/mround.git
cd mround
conda create -n mround python=3.11 && conda activate mround
pip install -e '.[models]'
```

Conda rather than a plain virtual environment for one specific reason: MLX needs
a native arm64 Python and will not install under Rosetta. Check with

```bash
python -c "import platform; print(platform.processor())"   # must print: arm
```

and if it prints `i386` on an M-series Mac, the environment is emulated. The
`models` extra pulls in `mlx-lm` and `transformers`, which is what loads a
checkpoint; the numerical core and the test suite need neither.

Then ask the machine whether it is ready:

```bash
mround doctor
```

---

## Use

Quantize a model to 4 bits and score it:

```bash
mround quantize mlx-community/SmolLM2-135M-Instruct -o ./smollm2-4bit --bits 4
mround eval ./smollm2-4bit
```

Mixed precision, choosing a width per layer from a menu under an exact size
budget:

```bash
mround quantize Qwen/Qwen2.5-0.5B-Instruct -o ./qwen-mixed \
    --average-bits 2.5 --options 2,3,4
```

The same thing from Python:

```python
from mround import api

result = api.quantize(
    "Qwen/Qwen2.5-0.5B-Instruct",
    output_dir="./qwen-mixed",
    average_bits=2.5,
)
```

A uniform run keeps the embeddings and an untied output head at the model's own
precision, as the reference implementation keeps a tied output head;
`--round-remainder` (`dense_remainder=False` from Python) rounds them at the
run's width too, as `mlx-lm`'s own conversion does, for a smaller checkpoint
that, on a small model with a large vocabulary, can lose most of its quality
there. Every run writes its full configuration beside the checkpoint, so any
result can be reproduced from the artifact alone. [GETTING-STARTED.md](GETTING-STARTED.md)
has the longer tour, including the two examples that show what the learning
actually buys over round-to-nearest.

---

## What it scores

The acceptance criterion for this project is not a threshold somebody chose. It
is Intel AutoRound's own result at the same model, the same scheme, the same
calibration data and the same evaluator, with both sides' absolute perplexities
reported so that a weak opponent cannot flatter a broken model. The zero-shot
evaluator itself reproduces the accuracies Intel publishes for the unquantized
Qwen2.5-0.5B-Instruct, within 0.24 points on each of ten tasks (RESULTS.md).

| scheme | model | reference | MRound | |
|---|---|---|---|---|
| uniform 4 bit | Qwen2.5-0.5B-Instruct | 15.2197 | 15.0260 | -1.27 percent |
| uniform 4 bit | SmolLM2-135M-Instruct | 22.1758 | 18.9400 | **-14.59 percent** |
| uniform 4 bit | Qwen2.5-1.5B-Instruct | 10.1388 | 10.0810 | -0.57 percent |
| uniform 4 bit | Qwen2.5-3B-Instruct | 8.8470 | 8.8948 | +0.54 percent |
| uniform 4 bit | Qwen2.5-7B-Instruct | 7.5636 | 7.5829 | +0.25 percent |
| uniform 8 bit | Qwen2.5-0.5B-Instruct | 14.3261 | 14.3246 | -0.01 percent |
| uniform 3 bit | Qwen2.5-0.5B-Instruct | 18.6983 | 17.8438 | **-4.57 percent** |
| uniform 2 bit | Qwen2.5-0.5B-Instruct | 56.4871 | 39.2499 | **-30.52 percent** |
| uniform 2 bit | Qwen2.5-1.5B-Instruct | 24.6497 | 20.4080 | **-17.21 percent** |
| uniform 2 bit | Qwen2.5-3B-Instruct | 19.8912 | 16.8239 | **-15.42 percent** |
| uniform 2 bit | Qwen2.5-7B-Instruct | 13.3478 | 13.0865 | -1.96 percent |
| uniform 2 bit, the reference's own SignRound v2 tuning on | Qwen2.5-0.5B-Instruct | 43.1769 | 39.2499 | -9.10 percent |
| uniform 2 bit, the reference's own SignRound v2 tuning on | Qwen2.5-1.5B-Instruct | 21.7997 | 20.4080 | **-6.38 percent** |
| uniform 2 bit, the reference's own SignRound v2 tuning on | Qwen2.5-3B-Instruct | 17.4211 | 16.8239 | -3.43 percent |
| uniform 2 bit, the reference's own SignRound v2 tuning on | Qwen2.5-7B-Instruct | 13.3598 | 13.0865 | -2.05 percent |
| uniform 2 bit, that tuning on and both at the reference's stronger recipe | Qwen2.5-0.5B-Instruct | 36.5354 | 35.4140 | -3.07 percent |
| mixed 2.5 bit | Qwen2.5-0.5B-Instruct | 28.2033 | 22.5618 | **-20.00 percent** |
| mixed 2.5 bit, the reference's own SignRound v2 tuning on | Qwen2.5-0.5B-Instruct | 25.6777 | 22.5618 | **-12.13 percent** |
| mixed 2.5 bit, that tuning on and both at the reference's stronger recipe | Qwen2.5-0.5B-Instruct | 24.0025 | 22.2712 | **-7.21 percent** |
| mixed 2.5 bit | SmolLM2-135M-Instruct | 52.0300 | 30.3866 | **-41.60 percent** |
| mixed 2.5 bit | Qwen2.5-3B-Instruct | 11.9737 | 11.1699 | **-6.71 percent** |
| mixed 2.5 bit, the reference's own SignRound v2 tuning on | Qwen2.5-3B-Instruct | 11.3996 | 11.1699 | -2.02 percent |

Perplexity on wikitext2, lower is better, every row against auto-round 0.15.0.
auto-round 0.16.0, a later release, wrote the same reference checkpoints as
0.15.0 at the one operating point it has been run at, under both of the
reference's tunings (RESULTS.md, Which release of the reference), and 0.16.1,
published since, wrote them too: seed 42's two 2 bit arms produced again under
it are the 0.16.0 checkpoints to the bit.

Two things have changed for whoever installs the reference since these rows were
made. auto-round 0.17.0, published on 2026-11-26, cannot write those
checkpoints: its block loss keeps the last position of each calibration sample,
which the releases these rows face left out. And auto-round leaves torch to its
installer, where these rows ran on 2.13.0. The 2 bit rows on
Qwen2.5-0.5B-Instruct were measured again under each of the two changes, three
seeds each:

| the reference's tuning at 2 bits | 0.15.0 on torch 2.13.0, as above | 0.15.0 on torch 2.16.0 | 0.17.0 on torch 2.13.0 |
|---|---|---|---|
| its default | 56.4871, MRound 30.52 percent ahead | 49.5484, MRound 20.78 percent ahead | 64.1593, MRound 38.82 percent ahead |
| its own SignRound v2 | 43.1769, MRound 9.10 percent ahead | 46.1248, MRound 14.91 percent ahead | 40.9955, MRound 4.26 percent ahead |

MRound is ahead in all eighteen pairs of checkpoints, and by how much moves with
the environment: at this width a release of auto-round or of torch, like a
calibration seed, makes the reference's checkpoint another draw. At mixed 2.5
bits one arm has been made again under 0.17.0, seed 42's at the default tuning,
and came out 9.15 percent worse. Neither change has been measured on the other
rows (RESULTS.md, Which release of the reference).

The reference arms of the Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct and
Qwen2.5-7B-Instruct rows and of the 8 and 3 bit rows ran on the Linux machine's
integrated GPU, the others on CPUs. The 4 bit rows from 1.5 to 7 billion
parameters are ties. At 1.5 billion
both sides ran three seeds, after all three sizes had gone the reference's way
on one seed a side: MRound is 0.57 percent ahead on the means, inside the
reference's own spread over the three seeds, 0.99 percent. At 3 and 7 billion
the reference is 0.54 and 0.25 percent ahead on one seed a side, inside the 1.17
percent its own 4 bit productions span on Qwen2.5-0.5B-Instruct. At 3 bits both
sides ran three seeds as well, after seed 42 had put MRound 1.52 percent ahead
with the reference's own spread at that width unmeasured: MRound is 4.57 percent
ahead on the means, past that spread over the three seeds, 3.72 percent. The
three seed rows, that 4 bit one, the 3 bit one, the nine 2 bit ones and the six
mixed ones, are means over calibration seeds 42, 43 and 44. MRound is ahead
on every seed of every 3 bit, 2 bit and mixed row, and on two of the three at 4
bits. In ten rows its worst draw still beats the reference's best; in the other
seven the ranges overlap: the 2 bit rows with the reference's own SignRound v2
tuning on at 0.5, 3 and 7 billion parameters and at the stronger recipe, the 7
billion row against its default tuning, the mixed
Qwen2.5-3B-Instruct row against that tuning, and the 4 bit 1.5 billion row. The
mixed Qwen2.5-3B-Instruct rows are MRound's allocator scoring layers as the
reference does, with a gradient at each width's own quantized point, which its
default does from 2.5 billion weights in the scored layers up; below that it
takes one gradient at the widest width, against which the other scored 18.12 and
10.91 percent worse on the two smaller models' mixed rows (RESULTS.md, Mixed
precision). With the widest width's gradients at three billion, its default
until that change, MRound missed the bar there, 3.46 percent behind the
reference's own SignRound v2 on the mean and behind both tunings on two seeds of
three; tuned at the reference's own allocation, read back out of the reference's
checkpoints, it was 0.75 percent ahead of that tuning on the mean, so the gap
was the allocator's gradient and not the tuning. The reference keeps its
SignRound v2 tuning behind an option, `enable_alg_ext`, that is off by default,
and six comparisons have been run both ways so far at the default recipe. At 2
bits the margin is 9.10 percent with the option on against 30.52 with it off on
Qwen2.5-0.5B-Instruct, 6.38 against 17.21 at 1.5 billion parameters and 3.43
against 15.42 at 3 billion, so at those sizes most of it sat between the
reference's two tunings and not between the two implementations (at half a
billion on torch 2.16.0 a third of it did); at 7 billion
the reference's two tunings are level and MRound is about 2 percent ahead of
both. At mixed 2.5 bits it is 12.13 against 20.00 on Qwen2.5-0.5B-Instruct, so
less than half of the 20.00 sat there, and on Qwen2.5-3B-Instruct the
reference's SignRound v2 is 4.79 percent better than its default, less than
MRound's margin over the default, 6.71 (RESULTS.md says what the pairs leave
open; the reference's machine changed
operating system release between the two tunings of the two smallest models, and
arms produced again on the new system are the same checkpoints to the bit, while
the 3 and 7 billion pairs ran on one system). At 2 bits the reference's
documentation recommends that option together with its stronger recipe, five
times the steps over four times the samples. With both sides at that recipe on
Qwen2.5-0.5B-Instruct the margins are 3.07 percent at 2 bits and 7.21 at mixed
2.5, MRound ahead on every seed of both, and the task suite calls both a tie,
0.11 points either way. The 4 bit Qwen2.5-0.5B-Instruct
row is a tie: the reference's own productions of it at that seed span 1.17
percent, at nearly the same bytes, which MRound reaches at group size 128, the
reference is 0.50 percent ahead, and on the reference's own twelve task
zero-shot suite the two checkpoints' mean accuracies are 0.16 points apart
(47.42 against 47.58 percent), the reference 0.60 points ahead at nearly the
same bytes. At 2 bits on the same model, on MRound's current checkpoints, that
suite puts MRound 1.70 points ahead on the mean, on every seed, against the
reference's default arms, and calls a tie against the arms with the option on,
MRound 0.13 points ahead on the mean and behind on two seeds of three; its
checkpoints of the earlier learning rate (below) were 2.05 and 0.49 points
ahead, both on every seed. At 1.5 and 3 billion parameters it puts MRound 2.57
and 2.86 points ahead of the default arms, on every seed with the ranges apart,
and 0.67 and 1.40 ahead of the arms with the option on, on every seed and on two
of three, the ranges overlapping. At mixed 2.5 bits it is equivocal against the
default arms, MRound 0.91 points ahead on the mean and behind on one seed of
three, by 0.05, and 0.32 ahead against the arms with the option on, on every
seed, by 0.07 on two of them: on the tasks the option closes most of the
distance at both schemes. On Qwen2.5-3B-Instruct at mixed 2.5 bits, as MRound
ships, it puts MRound 1.76 and 0.32 points ahead of the two tunings, both on
every seed, and at 3 bits on Qwen2.5-0.5B-Instruct 0.95 ahead on the means of
three seeds a side, on every seed. At 4 bits on Qwen2.5 it calls ties at every
size, as the perplexity does; on SmolLM2-135M-Instruct, whose perplexity margins
at 4 bits and at mixed 2.5 bits are the largest in the table, it calls ties at
both, and at 2 bits, where the perplexity has MRound 34.64 percent ahead, it
puts the reference 1.46 points ahead; that model scores near chance on most of
the suite's tasks. MRound's checkpoints run 0.9 to 5.4 percent larger at the
same nominal width and group size 64, the larger figures at the narrower widths
and on the larger models (0.9 percent at 128), which is stated in every table
rather than left out.

The 2 bit rows are MRound at the reference's learning rate below 4 bits, which
it follows since 0.1.0a6 ([CHANGELOG.md](CHANGELOG.md)), every seed of every
size measured again on one tree. At its earlier rate, twice the reference's at
the standard 200 steps, it was 0.78 percent ahead of the SignRound v2 tuning at
1.5 billion parameters and 1.25 at 3 billion, and 5.87 behind at 7 billion;
RESULTS.md keeps those tables too.

Beyond the reference, MRound has been set against two other methods at one
point: GPTQ and AWQ as `mlx-lm` 0.32.2 implements them, at 4 bits on
Qwen2.5-0.5B-Instruct, each tuned on the very tokens MRound's checkpoint was
tuned on and quantizing the same layers into the same bytes. MRound is 2.11
percent ahead of GPTQ (15.0260 against 15.3502) and 5.05 percent ahead of AWQ
(15.8255) on perplexity, and 0.56 and 1.26 points ahead on the task suite's
mean accuracy, on one model, one width and one seed. GPTQ there ran on the model
cast to float32: as `mlx-lm` ships it, it forms its Hessians in bfloat16, and on
this model five of them come out without a Cholesky factor (RESULTS.md, Uniform
4 bits).

[RESULTS.md](RESULTS.md) has all of it: the per seed numbers, the sizes, the
original model's perplexity beside every comparison, what happens when the
reference is run at its stronger recipe, which release of the reference each
row used, and what these measurements do not show. Every perplexity, accuracy,
size and wall clock there cites a line in
[`benchmarks/ledger.jsonl`](benchmarks/ledger.jsonl), which is append only, so a
correction is a new row and nothing is quietly revised; the few supporting
figures that come from a run's own output rather than the ledger (checkpoint
distances, the evaluator check, a peak read from a log) say so where they
appear.

The honest caveat, stated once here and again there: these are five models, of
seven billion parameters at most, scored by perplexity on one corpus, and
thirty one comparisons so far by a zero shot task suite as well, on the four
models up to three billion parameters; the 7 billion rows rest on perplexity
alone. Against the reference's own SignRound v2 tuning the suite puts MRound
ahead on the mean of all five tables measured both ways at the default recipe,
by 0.13 to 1.40 points, with the ranges overlapping in all five, and level with
it at the stronger one, and on SmolLM2-135M-Instruct, where the perplexity
margins are largest, it calls ties at 4 and mixed 2.5 bits and favors the
reference at 2. At 2 bits the margin against the reference's default tuning is
30.52, 17.21, 15.42 and 1.96 percent from 0.5 to 7 billion parameters, and
against its own SignRound v2 tuning 9.10, 6.38, 3.43 and 2.05, on one release of
auto-round and of torch, and at half a billion, where two more environments were
measured, the sign held and the size did not: against the method MRound
implements the lead shrinks as the model grows, and at 7 billion it is a level
result that MRound wins on every seed rather than a margin to quote alone. At 4
bits from 1.5 to 7 billion parameters every row is a tie by the reference's own
spread: MRound 0.57 percent ahead on the means of three seeds a side at 1.5
billion, and the reference 0.54 and 0.25 percent ahead at 3 and 7 billion on one
seed a side, where at half a billion MRound is 1.27 percent ahead; 8 and 3 bits
have one row each, at half a billion parameters, a tie at 8 bits on one seed and
MRound 4.57 percent ahead of the reference at 3 on the means of three seeds a
side, past the reference's own spread, where the task suite puts it 5.50 points
ahead of round-to-nearest on one seed; and the mixed rows stop at three billion,
and the size at which MRound's allocator changes its scoring gradients, 2.5
billion weights in the scored layers, lies between the two models measured on
either side of it, with nothing measured between them. Outside the rows that say
otherwise, every reference arm ran AutoRound's default tuning: the 2 bit arms at
every size and the mixed 2.5 bit Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct
arms have been run with `enable_alg_ext` as well. The other margins are against
the reference as it ships. Against the configuration its
documentation recommends at 2 bits, that option together with its stronger
recipe, there are the two Qwen2.5-0.5B-Instruct rows and nothing on a larger
model, and the 2 bit margin there, 3.07 percent, is a third of the one at the
default recipe.

---

## How it works

Round-to-nearest quantization decides each weight independently, which throws
away the one thing that matters: whether rounding *this* weight up and *that*
one down would leave the block's output closer to the original.

SignRound learns that jointly. For each transformer block it introduces a small
perturbation per weight, bounded to plus or minus half a quantization step, plus
a pair of learned clipping coefficients, and optimizes them with signed gradient
descent so the quantized block reproduces the original block's output on
calibration data. The weights themselves never move. Only the rounding does.

SignRound v2 adds three things that matter at low widths: a searched scale
initialization rather than the observed range, which in MRound's own
measurements is what makes 2 bits a model rather than noise; an outlier
suppressed loss; and gradient weighted
sensitivity scoring, which is what lets a size budget be spent per layer instead
of uniformly.

MRound implements all of it in two layers. `mround/reference/` is a complete
NumPy implementation of the mathematics that runs on any machine, needs no model
and has exhaustive unit tests with finite difference verified gradients.
`mround/core/` is the MLX port, mirroring it function for function, checked
against it by a parity suite. When the two disagree, the NumPy one is presumed
right. [DOCUMENTATION.md](DOCUMENTATION.md) is the specification: the formulas,
the architecture, the on-disk formats and the hazards.

---

## What is not here

Named rather than approximated. Every unimplemented entry point raises instead
of returning something plausible.

GGUF export and Core ML export are not implemented, so the only output format
today is an MLX checkpoint. Zero-shot task evaluation runs
(`mround eval --zeroshot`), and thirty one comparisons have been through it so
far, on four models up to three billion parameters (RESULTS.md lists them);
every other number above rests on perplexity alone.
Vision and multimodal models are not supported. Nineteen families of dense
language models are tested at the defaults, MRound ahead of round-to-nearest on
eighteen and level on the nineteenth, every checkpoint generating in stock
`mlx-lm` (RESULTS.md, "Nineteen model families at the defaults"); Gemma 4 waits
on `mlx-lm` 0.32, and a model whose architecture defines a quantization
predicate that acts on its own layers, mixture of experts models among them, is
refused with the layer named. Activation quantization is out of scope, as is
quantization aware training, as is any hardware target but Apple's.

Memory and time are characterized on one machine, a 32 GB Mac. MRound quantizes
one block at a time, and it now reads one block's weights at a time as well,
releasing each block once it is quantized, so a uniform run no longer has to
hold the whole model. A mixed precision run's scoring pass still reads every
weight, but holds one quantized copy of the block weights rather than one per
candidate width, and a tuning step can run its batch in pieces
(`--micro-batches`) for a model whose step does not fit whole (DOCUMENTATION.md
section 2). Each checkpoint's `mround_run.json` records the peak of every stage
of every block, and every run predicts its own peak before it starts, from the
model's configuration alone, by a rule fitted on those records and on a probe of
synthetic blocks on Metal (`scripts/probe_memory.py`): a run predicted past 85
percent of the Mac's memory is refused before the model loads, with the number
of pieces that would fit, and `mround quantize --dry-run` asks without running.
The MLX allocator peak was recorded at two sizes before that change, 13.58 GB on
Qwen2.5-0.5B-Instruct at 4 bits and 27.27 GB on Qwen2.5-1.5B-Instruct at 2 bits,
both at the standard recipe; after it, the second configuration wrote the same
checkpoint to the byte at 19.34 GB ([RESULTS.md](RESULTS.md), row 121 of the
ledger), and Qwen2.5-3B-Instruct at 2 bits peaked at 20.07 GB on each of three
seeds (rows 124 to 126). As of 2026-11-13 every size has been measured on the 32
GB M5 MacBook Pro that every MRound run here was made on, the time being that
machine's; the 2 bit times are the runs behind RESULTS.md's 2 bit tables:

| Model, standard recipe | Peak memory | 4 bits | 2 bits | 4 bit ledger rows |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 10.93 GB | 1h00m to 1h14m | 1h05m to 1h08m | 95 and 233 |
| Qwen2.5-1.5B-Instruct | 14.14 to 14.25 GB | 2h54m | 2h37m to 2h38m | 235 |
| Qwen2.5-3B-Instruct | 20.07 GB | 6h01m | 4h35m to 5h06m | 236 |
| Qwen2.5-7B-Instruct, every step in four pieces | 28.84 GB | 15h50m | 16h29m to 17h39m | 232 |

A mixed 2.5 bit run adds its scoring pass, which at 3 billion parameters peaked
at 23.95 GB and took about an hour. Every run predicts its time before it starts
too, at the pace of that machine undisturbed, by a rule fitted on fifty five of
its runs, which took 0.91 to 1.35 times the rule: the same checkpoint, written
twice to the byte, took 1h00m in September and 1h14m in November. On another Mac
the figure is that machine's, a reference point. Six runs since 2026-11-08 held
one or two blocks 0.32 to 0.83 GB above the line the others follow, which the
memory rule does not predict and the budget's margin covers.

There is no serving runtime and there will not be one. MRound produces
checkpoints; `mlx-lm` runs them.

---

## Relationship to Intel AutoRound

[Intel AutoRound](https://github.com/intel/auto-round) is the reference
implementation of the method MRound implements, by the people who published it.
This project is grateful for it on two counts: the research, and a rigorous
implementation to check numerical correctness against.

MRound is not a fork and shares no source code with it. The two differ in target
hardware, in framework and in scope. Where their on-disk formats overlap, MRound
implements the format from its observable structure so that checkpoints stay
mutually loadable and nobody is locked into either tool. Both projects are
Apache-2.0.

`scripts/measure_overlap.py` is the check that keeps that claim testable rather
than asserted: it compares every function in MRound against every function in an
installed reference, both as identifier blind token streams and as syntax tree
shapes, and prints the closest match found. Run it against any corpus you like.

---

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the verification gate and the
handful of constraints that a change has to respect. The short version: run

```bash
ruff format . && ruff check --fix .
mypy mround tests scripts examples
pytest tests/unit -q
python scripts/check_module_layout.py
```

before proposing anything. It is what continuous integration runs and it takes
seconds. The unit suite needs neither MLX nor a Mac, on purpose.

---

## License

Apache License 2.0. See [LICENSE.md](LICENSE.md) and [NOTICE](NOTICE) for
attribution, provenance and trademarks.

## Citation

MRound implements methods from:

```bibtex
@inproceedings{cheng2024signround,
  title     = {Optimize Weight Rounding via Signed Gradient Descent
               for the Quantization of LLMs},
  author    = {Cheng, Wenhua and Zhang, Weiwei and Shen, Haihao and
               Cai, Yiyang and He, Xin and Lv, Kaokao and Liu, Yi},
  booktitle = {Findings of EMNLP},
  year      = {2024},
  eprint    = {2309.05516}
}

@misc{cheng2025signroundv2,
  title         = {SignRoundV2: Toward Closing the Performance Gap in Extremely
                   Low-Bit Post-Training Quantization for LLMs},
  author        = {Cheng, Wenhua and Zhang, Weiwei and Guo, Heng and
                   Shen, Haihao and Ma, Zaner},
  year          = {2025},
  eprint        = {2512.04746},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```
