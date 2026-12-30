# Results

Every number MRound publishes, what produced it, and what it does not show.

Each row here corresponds to a line in [`benchmarks/ledger.jsonl`](benchmarks/ledger.jsonl),
cited by its row number so that any figure can be traced to the run that made
it. The ledger is append only: corrections are new rows, never edits, so it
contains superseded numbers as well as current ones and row numbers are stable.
Every scored run from row 29 on also records the full package inventory of the
machine it ran on as a hashed manifest under `benchmarks/environments/`, cited
from the row.

## The bar

MRound's acceptance criterion is not a threshold someone chose. It is Intel
AutoRound's own result at the same model, the same scheme, the same calibration
data and the same evaluator, with both sides' absolute numbers reported beside
the comparison so that a weak opponent cannot flatter a broken model.

AutoRound is the reference implementation of the method MRound implements. It
is a serious piece of work by the people who published the method, and beating
it is the only comparison that means anything.

One setting is matched in eight tables only, and it is the reference's own
algorithm. AutoRound keeps its implementation of SignRound v2's tuning, a
searched initial scale and, below 4 bits, the outlier suppressed loss, behind an
option, `enable_alg_ext`, that is off by default, and its documentation says to
turn it on to reproduce the SignRound v2 results. Six tables have been run both
ways at the default recipe. At 2 bits on Qwen2.5 at 0.5, 1.5, 3 and 7 billion
parameters, with MRound at its current learning rate (rows 151 to 174): MRound
is 9.10, 6.38, 3.43 and 2.05 percent ahead with the option on and 30.52, 17.21,
15.42 and 1.96 with it off, ahead on every seed of all eight (Uniform 2 bits,
below, with what the pairs leave open). At mixed 2.5 on Qwen2.5-0.5B-Instruct,
rows 215, 219 and 223 beside rows 216, 220 and 224: 12.13 percent ahead with it
on and 20.00 with it off (Mixed precision, below). At mixed 2.5 on
Qwen2.5-3B-Instruct, MRound as it ships, its own allocation scored with a
gradient at each width's own quantized point as the reference scores (rows 201
to 206): 2.02 percent ahead with it on and 6.71 with it off, on every seed.
Before its default took those gradients at that size, MRound took them at the
widest width and was 3.46 percent behind with the option on and 1.50 ahead with
it off (rows 181 to 186), the one table where it missed the bar; tuned at the
reference's own allocation it was 0.75 and 5.51 percent ahead (rows 195 to 200),
so the gap was the gradient its allocator scored with. The other two tables hold
the reference to the configuration its documentation recommends at 2 bits, the
option together with five times the steps over four times the samples, with
MRound at the same recipe: on Qwen2.5-0.5B-Instruct MRound is 7.21 percent ahead
at mixed 2.5, the two sides' ranges apart, and 3.07 percent ahead at 2 bits, the
ranges overlapping, on every seed of both (rows 358, 360 and 361, and 353, 362
and 363; The reference at its stronger recipe, below). Every other reference arm
in this document ran with the option off, the arms that test a release, a torch
or a machine aside, which say so. The mixed precision
arms use the reference's own allocator for that method, AutoScheme, with the
option and without it. So outside those eight tables every comparison below sets
MRound against the reference's default tuning, how far the option would move the
reference there has not been measured yet, and the configuration its
documentation recommends has been met on one model, the smallest of the Qwen2.5
family.

## What is measured, and how

**Quality** is perplexity on wikitext2, 65,504 tokens in non overlapping windows
of 2,048, computed in float32 for every model in a comparison including the
original. One evaluator scores all of them in one process. A perplexity is only
comparable to another perplexity measured the same way, which is why the
original is reported next to every result rather than assumed.

One wrinkle in the ledger is worth naming, since anyone checking these numbers
against it will find it. Rows 10 to 44 record that window as 65,536, which was
the count requested rather than the count scored; from row 45 the rows carry
both, `requested_tokens` and `tokens`. The evaluation itself never changed, and
the rows on either side of that boundary prove it: they report the same model's
original perplexity as the same seventeen significant figures, which two
different token counts could not produce.

**Zero shot task accuracy** has been measured on thirty one comparisons so
far, on four models up to three billion parameters, all below: on
Qwen2.5-0.5B-Instruct the 4 bit table with its group size pair, the mixed 2.5
tables against each of the reference's two tunings, the 2 bit ones against each,
on MRound's current checkpoints and on those of its earlier rate, both points
again at the reference's stronger recipe against each of its tunings, the 8 and
3 bit rows against round-to-nearest and
against the reference, the 3 bit one on three seeds a side, the 4 bit row
against GPTQ and against AWQ, and three points against the reference under
auto-round 0.17.0, the 2 bit one on three seeds under each of its tunings and
seed 42 at mixed 2.5; on Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct
the 2 bit tables against each of the reference's two tunings and the 4 bit rows,
and on the larger the mixed 2.5 table against each; and SmolLM2-135M-Instruct's
4 and 2 bit rows and its mixed 2.5 table. Against the reference's default tuning
the suite shows the perplexity lead clearly at 2 bits at every size from 0.5 to
3 billion parameters, by 1.70 to 2.86 points of mean accuracy, at 3 bits on
Qwen2.5-0.5B-Instruct, by 0.95, and at mixed 2.5 on Qwen2.5-3B-Instruct, by
1.76, each on every seed with the ranges apart; equivocally at mixed 2.5 on
Qwen2.5-0.5B-Instruct; and not at 4 bits on Qwen2.5 at any size, where the
perplexity itself calls ties, nor at 8 bits, where neither side loses anything
to take back. Against its own SignRound v2 tuning at the default recipe MRound
is ahead on the mean in all five tables measured both ways, by 0.13 to 1.40
points, on every seed in three of them, and the ranges overlap in all five.
Against that tuning at the stronger recipe, the reference's best configuration,
the suite calls two ties, MRound 0.11 points behind at mixed 2.5 and 0.11 ahead
at 2 bits, where the perplexity puts it ahead on every seed. On
SmolLM2-135M-Instruct, whose perplexity margins against the release these tables
face are the largest of any model's at each of its three widths, the suite shows
none of them: it calls ties at 4 bits and at mixed 2.5 and puts the reference
1.46 points ahead at 2 bits. Unquantized,
that model scores near chance on most of the twelve tasks. Against round-to-nearest
the suite puts MRound 5.50 points ahead at 3 bits and level at 8, and at 4 bits
it puts MRound 0.56 points ahead of GPTQ and 1.26 ahead of AWQ. The suite is the
reference implementation's own default less wikitext: twelve tasks through
`lm_eval` 0.4.12's task definitions, full sets, zero shot, with `acc` the
headline on every task. One evaluator, MRound's, scores the original and both
checkpoints in one process, each after reproducing its row's perplexity to a
millionth. It was checked against `lm_eval`'s own evaluator on the same
documents before any number was recorded (`scripts/check_zeroshot.py`, whose
output is not a ledger row): run on the Mac's CPU against `lm_eval` in float64,
every request agreed to 2.2e-4 nats and every right or wrong call was identical
(twenty documents a task on SmolLM2-135M-Instruct, five on
Qwen2.5-0.5B-Instruct). The recorded scores ran on the Apple GPU, as every
perplexity here does, where MLX's float32 matrix product takes its inputs at
about float16's precision. The same check run there moved each request by about
a hundredth of a nat and changed two of its 1,800 calls, both between answers
within two thousandths of a nat of each other; at that rate the noise moves a
task's accuracy by much less than the task's standard error, and it is stated
here rather than removed. It is not a draw between runs: each model's original,
scored again in every zero shot row of that model, 81 rows on four models, gave
the same figures to the last digit every time, and every checkpoint the suite
scored in more than one row repeated its figures as well.

**Against published accuracies.** The evaluator's figures for the unquantized
Qwen2.5-0.5B-Instruct, the original arm of every zero shot row of that model
here, can be set
against those the reference's authors publish for the same model in BF16,
through the reference's own evaluation command (`auto-round --eval`, batch size
16), on the model card of `Intel/Qwen2.5-0.5B-Instruct-int4-inc` (revision
5b69de7, 2024-10-10, which names `lm_eval` 0.4.4). On the ten tasks both list,
MRound's evaluator lands within 0.24 points of every published figure, at most
0.17 of the task's own standard error and 0.08 points apart on average. A later
card made with the same tool for the same model
(`OPEA/Qwen2.5-0.5B-Instruct-int4-sym-inc`, revision 7022cf9, `lm_eval` 0.4.5)
differs from the first by 0.20 points on average and by up to 0.63, and from
MRound's evaluator by 0.18 and up to 0.60. The unquantized model's accuracy is
reproduced within the spread of the published figures themselves (accuracy in
percent; the ledger row is 239, whose original arm every zero shot row of this
model repeats):

| task | MRound's evaluator | Intel's card | the later card |
|---|---|---|---|
| LAMBADA | 50.09 | 50.15 | 49.68 |
| HellaSwag | 40.59 | 40.64 | 40.62 |
| Winogrande | 55.80 | 56.04 | 55.41 |
| PIQA | 70.40 | 70.35 | 70.51 |
| MMLU | 45.84 | 45.87 | 45.82 |
| TruthfulQA MC1 | 26.81 | 26.93 | 26.93 |
| OpenBookQA | 24.00 | 24.00 | 24.00 |
| BoolQ | 67.89 | 67.98 | 67.83 |
| ARC Easy | 65.57 | 65.57 | 65.66 |
| ARC Challenge | 30.80 | 30.63 | 30.20 |

An earlier revision of Intel's card (c703901, which named `lm_eval` 0.4.2) lists
the same ten figures and TruthfulQA MC2 as well, 41.83 against the evaluator's
41.82; neither card lists RTE.

**Both sides quantize the same tensors.** The reference leaves the language
model head at full precision. On a model that ties its embedding to its head,
matching that is the only way to compare like with like, so MRound is told to
leave the embedding, the head and the final normalization dense too. This
matters more than it sounds: on Qwen2.5-0.5B at 4 bits, the same MRound
configuration is 4.90 percent worse than the reference when it also quantizes
the embedding the reference keeps (row 29) and 0.02 percent worse when coverage
is matched (row 30, an older MRound tree against the reference's arm on the
Mac's CPU, the 4 bit comparison this document quoted until 2026-09-28). A
comparison that does not say which it did is not a comparison.

**Size is reported with quality, always.** A quantizer can buy perplexity with
bytes. MRound's checkpoints run 0.9 to 5.4 percent larger than the reference's
at the same nominal width and group size 64, and 0.9 percent larger at group
size 128, because the format it writes, MLX's, stores a 16 bit bias beside every
group's scale where the reference's packed formats store a zero point as wide as
the codes; that difference is stated in every table below rather than left out.
It costs 16 bits less the width for every group a side quantizes and nothing of
the tensors both keep dense, so it shrinks as the codes widen (2.63 percent at 2
bits on Qwen2.5-0.5B-Instruct and 0.87 at 8) and grows with the share of the
model its block stack holds (5.37 at 2 bits on Qwen2.5-3B-Instruct). The
reference's size is counted from that layout, since every arm here was asked for
its dequantized export: its codes, scales and zero points as it packs them, and
every tensor it leaves dense at the model's 16 bits. Asked to pack
Qwen2.5-0.5B-Instruct itself in bfloat16, auto-round 0.15.0 wrote exactly the
bytes this counts, 374,448,896 of tensors at 2 bits and 465,303,296 at 4; held
to float32, as its CPU arms here were, it leaves the dense tensors in float32
too, 737,660,416 bytes in all at 4 bits, which the count does not hold against
it. Until 2026-12-26 the count left the zero points out, which took 0.30 to 1.02
percent off the reference's size and put MRound's excess at 1.8 to 6.2 percent
at group size 64; the ledger's rows up to 375 hold it that way, and a later row
says how many of its bytes are zero points. Where the two are compared at nearly
the same bytes instead, it says so.

**Cost is the weakest number here and is not reported as a ratio.** MRound
runs on the Apple GPU through MLX; the reference defaults to the CPU on Apple
Silicon (its device manager redirects there and offers `--device_map=mps` as an
override), so every reference arm in the tables below ran on a CPU, on the
Linux machine for every row but row 35, which ran on the Mac's own CPU,
except the Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct tables (rows 92 to
94 and 124 to 129), whose reference arms ran on the Linux machine's integrated
GPU, as described below. Every row
records which under `cost.reference_host`, and rows 55 to 79 restate each
reference arm's machine, release, torch build and device in a
`reference_environment` block, one provenance row per head to head row. Every
arm of the tables whose torch is recorded ran on torch 2.13.0, a choice
auto-round leaves to whoever installs it, so these are the times of that
release. The newest on 2026-12-26, 2.16.0, is no faster on that CPU: the 2 bit
table's three default arms on Qwen2.5-0.5B-Instruct, made again on it, took
17,420.8 to 17,527.4 s of block loop (rows 387, 393 and 394), where five
productions of seed 42's on 2.13.0 took 17,218.4 to 17,678.1, and its three
SignRound v2 arms 19,531.5 to 19,648.7 s (rows 395 to 397) against 20,098.4 to
20,435.9, 2.7 to 4.4 percent less. A
wall clock ratio between a GPU and a CPU compares two devices as much as two
implementations, and one between two machines compares those as well, so no
table below carries one. Since 2026-09-24 the reference has also been run on
the Mac's own GPU, through torch's MPS backend under `--device_map=mps`, held
to float32 with autocast off as its CPU arms were (rows 82 and 83, one seed
each). That is the one pair where a wall clock ratio compares two
implementations on one device: at 4 bits on Qwen2.5-0.5B-Instruct the
reference's block loop took 5,379.7 s on the Apple GPU against MRound's
3,495.7 s on the same GPU, and its perplexity there was 15.2537 against
15.0777 for its own CPU arm and 15.0807 for MRound; on SmolLM2-135M-Instruct
3,090.0 s against 1,885.5 s, at 22.1518 against MRound's 18.9400. The
reference ran uncompiled, which is auto-round 0.14.2's default, and its own
default precision on an accelerator, bfloat16 under autocast, was not used;
both are stated because either could move its time. Run at that default
precision on the same GPU, still uncompiled (row 85, one seed), the
reference's block loop took 3,730.1 s at a perplexity of 15.1561, so with
each implementation at its own default precision MRound's block loop is
faster by 6.7 percent and its perplexity better by half a percent, not the
factor of 1.54 the float32 pair shows; that pair is the matched precision
comparison and this one is the reference at its own default precision on that
GPU under 0.14.2. Both are stated. Rerun on the tree of 2026-09-25 (row 86,
the same seed and recipe), MRound's block loop took 3,464.6 s at 15.0260 against
that arm's 3,730.1 s at 15.1561, 7.7 percent faster and 0.86 percent better, and
that row is the first with memory on both sides: MRound's MLX allocator peaked
at 13.58 GB and the reference's own monitor reported 12.66 GB reserved on the
device in the run's log (it prints 11.79, its gigabytes being binary; the row
leaves that field empty, and this document said 11.79 beside 13.58 until
2026-09-27), each framework's own count over the same
unified memory; the processes' maximum resident sets were 1.91 GB and 3.49
GB, which on a Mac exclude Metal's allocations and are stated as what they
are. Neither run approached the machine's memory at this model size. Run
again three days later on the next labelled tree with the same configuration
(row 95), MRound wrote the
identical checkpoint in 3,606.0 s at an allocator peak of 13.92 GB, 4.1 and
2.5 percent above row 86's, which is how far its own time and memory move
between two identical runs. The Linux machine's own
integrated GPU, Intel Arc graphics, has run the reference too, under
auto-round 0.15.0 with float32 held and `torch.compile` on by that release's
default (row 84, mixed 2.5 on Qwen2.5-0.5B-Instruct, one seed): 6,041.8 s of
block loop against 17,445.3 s for the same production on that machine's CPU
(row 45), at 29.2404 against the CPU arm's 28.3806 and MRound's 21.6389. At
its own default precision there, bfloat16 under autocast, the reference could
not be compiled: the graphics compiler shipped for that device refuses the
bfloat16 SPIR-V extension the kernels use, a fact about the platform that is
recorded rather than worked around. Uncompiled at that precision (row 87) it
took 4,947.2 s at 27.3604, its fastest and best arm at this seed, against
MRound's 3,831.7 s at 21.6389 on the Apple GPU. The same arm at 2 bits on
Qwen2.5-0.5B-Instruct, seeds 43 and 44 (rows 90 and 91), took 4,952.9 and
4,958.6 s against 17,750.0 and 17,333.9 s for the CPU arms of the same seeds
and release (rows 33 and 89), at 45.1310 and 55.4526 against the CPU arms'
49.3534 and 63.1077 and MRound's 36.9670 and 39.3524 in 3,836.4 and 3,908.3
s on the Apple GPU; the Arc arm is 3.5 times faster than the CPU arm at both
operating points measured, and MRound's block loop is 1.3 times faster than
the Arc arm at both. At Qwen2.5-1.5B-Instruct, 2 bits, three seeds (rows 92
to 94), the Arc arm took 10,983.5 to 11,003.8 s against MRound's 8,658.5 to
9,419.8 s; on the seed where the Mac was doing nothing else (seed 44; a
block's work does not depend on the seed, and the other two runs' logs show
blocks up to 42 percent slower) MRound's block loop was 1.270 times faster, as
it was at 0.5B on the same seed (1.268). Both implementations took 2.2 times
as long for three times the parameters, where the reference on the Linux CPU
took 4.1 times as long (rows 31 and 36, under 0.14.2), so the lead that
widens with the model is the Arc graphics' over its own CPU, not MRound's
over the reference. At that size MRound's allocator peaked at 27.27 GB, four
fifths of the Mac's 32 GiB, and the reference's pool on the Arc graphics at
12.05 GB with 10.87 GB resident (MRound's current tree writes the same
checkpoint to the byte at a peak of 19.34 GB, row 121, having stopped holding
the whole model, a third activation stream and its codes in float32, and at
8.26 GB with every tuning step in eight pieces, row 122, which is another
draw rather than the same checkpoint: 21.1863 against 20.8947, the two
checkpoints 0.33 apart, as two seeds of the reference are); the
reference moves one block at a time to
its device and keeps the rest on the host, so those two are not one quantity
either. At Qwen2.5-3B-Instruct, 2 bits, three seeds (rows 124 to 126), the Arc
arm took 21,758.6 to 21,770.9 s against MRound's 16,497.2 to 16,561.5 s, and
MRound's block loop was 1.31 to 1.32 times faster on every seed; on seed 44
the Arc arm took 1.98 times as long as at 1.5 billion and MRound, on a later
tree, 1.91 times, for twice the parameters. There MRound's allocator peaked at
20.07 GB on every seed, three fifths of the Mac's 32 GiB, and the reference's
pool on the Arc graphics at 15.90 GB with 20.18 GB resident. Those pairs put
each implementation on its own machine's integrated GPU, which removes the CPU
against GPU category difference and not the device difference, so they are
reported with both machines named and not as a ratio.
Before these rows the only same machine pair was 4 bit Qwen2.5-0.5B-Instruct
at 3,495.7 s for MRound on Metal against 6,718.3 s for the reference on the
Mac's CPU (row 44), which compares a GPU with a CPU.

**A reference arm is one draw, and the ledger now says by how much.** Every
accelerator arm above moved the reference's perplexity against its CPU arm at
the same seed: by 1.17 and 0.52 percent at 4 bits on Qwen2.5-0.5B-Instruct
(float32 held, and the reference's own bfloat16 default, against the Mac's
CPU arm of row 30; the Linux CPU under 0.15.0, row 95, sits 0.94 percent from
that arm), 3.03 percent at mixed 2.5 and 3.59 percent the other way at the
reference's own precision there (rows 84 and 87 against row 45), 0.22 and 0.11
percent the other way on SmolLM2-135M-Instruct (row 82 against the CPU arms of
rows 9 and 54), and 8.56 and 12.13 percent the other way at 2 bits (rows 90 and
91 against 33 and 89). So does another release of torch on one CPU: 2.16.0 in
place of 2.13.0 moved the 2 bit table's six arms by 1.41 to 20.63 percent, four
of them one way and two the other (rows 387 and 393 to 397), and each pair of
checkpoints sits as far apart as two seeds' do, 0.30 to 0.34 by the measure
below. At Qwen2.5-1.5B-Instruct the change of release, device
and precision together moved seed 42 by 1.10 percent (row 36 against row 92).
Comparing the checkpoints themselves code by code
(`scripts/compare_checkpoints.py`) shows why: two reference arms that differ
only in the device they tuned on differ in 64 percent of their weights at
mixed 2.5 and 85 percent at 4 bits, with the learned clipping ending a median
of 2 percent away in 94 percent of groups, and that is exactly what a change
of release (66 percent, at the same seed) or of calibration seed (65 percent)
also does, and what a change of tuning precision on one device does (0.095 at
4 bits), while the same seed produced twice on one device and release
reproduces all 357,826,560 weights, under either of the reference's tunings,
and still does after the Linux machine's operating system was upgraded to a new
release and then reinstalled, its software environment rebuilt (rows 117 and
118 against rows 88 and 105, below). The reference on the integrated GPU
repeats itself too: seed 44's 2 bit arm, produced again there after the
reinstall, on another release of the GPU's compute runtime and in its
environment rebuilt, is row 91's checkpoint to the bit, with row 91's
perplexity and the same device memory to the byte (row 123). MRound does the
same: one configuration produced twice on the Apple GPU, three days apart and on
two labelled trees (rows 86 and 95), wrote the same checkpoint file to the byte.
The block losses the reference prints do not see the device change: the
accelerator arms' losses agree with the CPU arms' to a fifth of a percent on
average, to six decimals where the release prints six, with the same best step
on nearly every block. Two consequences for reading this document. The weight
level disagreement between MRound and the reference (the mean relative root mean
square difference over layers, relative to MRound's own weights: 0.46 to 0.48 at
2 bits against the reference's default checkpoints, which at 0.5 billion is 0.45
relative to theirs, and 0.37 against its SignRound v2 checkpoints on either
denominator at 0.5 billion and 0.35 at 3 billion; 0.33 at mixed 2.5, and 0.27
to 0.28 there against its SignRound v2 checkpoints on either denominator; 0.10
to 0.12 at 4 bits) has a floor: the
reference disagrees with itself by 0.30 to 0.34 at 2
bits (across a change of release or of seed), 0.22 to 0.24 at mixed 2.5
(device, release or seed) and 0.095 at 4 bits (device or precision),
so at 4 bits the two implementations are about as alike as two productions of
the reference are. At 2 bits the floor was measured on the three release
pairs of the first 2 bit table below (rows 31, 34 and 37 against 88, 33 and
89): the three checkpoints moved by the same 0.31 to 0.32, 54.5 to 54.6 percent
of their weights and one shared lattice code in eighteen, while their
perplexities moved by 2.30,
0.22 and 25.35 percent, so the distance between two checkpoints says nothing
about the distance between their perplexities, any more than the block losses
do; two calibration seeds under one release sit 0.34 apart there (the
reference checkpoints of rows 88, 33 and 89, measured on 2026-10-02, before
which this document gave the 2 bit floor as 0.30 to 0.32). At
Qwen2.5-1.5B-Instruct the reference's two seed 42 arms, rows 36 and 92,
which differ in release, device and precision at once, sit 0.30 apart and score
1.10 percent apart, while MRound's checkpoints sit 0.47 from the reference's.
At 0.5 billion MRound is 1.32 to 1.45 times as far from the reference's default
arms as two of those arms are from each other, both taken relative to a
default arm (0.45 against 0.31 to 0.34). At 1.5 billion the figures as
printed, MRound's relative to its own weights, give about 1.6 times (0.47
against 0.30), and the two have not been put on one denominator there. At 3
billion MRound's checkpoints sit 0.46 to 0.47 from the reference's default arms
and 0.35 from its arms with the option on, on MRound's denominator, and no two
of the reference's arms there have been compared. The
reference's own SignRound v2 tuning is a change of another kind (the reference
checkpoints behind rows 105 to 107 beside those behind rows 88, 33 and 89,
compared with `scripts/compare_checkpoints.py`): at one seed its two checkpoints
sit 0.40 to 0.41 apart relative to the default checkpoint (0.43 relative to the
other, the denominator used below), share a lattice in three groups in a
thousand where two draws share 1.6 to 5 percent (4 to 5 between two default
arms, 1.6 to 1.7 between two arms with the option on), and differ in their
scales by a median of 14 to 15 percent of the default checkpoint's scale (17 of
the other's) where two draws differ by 3 to 4. Those two checkpoints were also
produced under different operating system releases of one machine, and that
changed nothing: produced again on one system, each is the same checkpoint to
the bit (rows 117 and 118), so the two differ in the option alone.
Measured from the checkpoint with the option on and relative to it, MRound's
checkpoint sits 0.37 away and the reference's own default checkpoint 0.43,
MRound the nearer in 164 or 165 of the 168 layers, with scales a median of 5.4
to 5.5 percent from that arm's over all groups, where the default arm's are
16.5 to 16.8; MRound's
figures there are not the script's, which reads float exports only, but the
scoring harness's comparison and MRound's stored scales taken on that
denominator. Two arms with the option on, at different seeds, sit 0.30 to 0.31
apart, so MRound is 1.2 times as far from such an arm as two of them are from
each other, and the reference's default arm 1.4 times. At mixed 2.5 the same
comparison (the reference checkpoints behind rows 108 to 110 beside those
behind rows 43, 45 and 46, all six of which give every layer the same width)
reads the same way and smaller: the two checkpoints of a seed sit 0.284 to
0.285 apart relative to the default checkpoint (0.296 to 0.297 relative to the
other), share a lattice in seven groups in a thousand where two draws share 2
to 5 percent, and differ in their scales by a median of 9 to 10 percent where
two draws differ by 3, two seeds sitting 0.22 to 0.24 apart under either
tuning. Layer by layer the figure belongs to the width and not to the scheme:
0.40 between the two tunings at the 2 bit layers and 0.22 at the 3 bit ones,
where two seeds sit 0.31 to 0.35 and 0.18 apart. Measured from the checkpoint
with the option on and relative to it, MRound's checkpoint sits 0.27 to 0.28
away and the reference's own default checkpoint 0.30, 1.2 against 1.3 times
the distance between two arms with the option on. That average mixes layers
the two allocators gave different widths; on the 91 to 94 of the 168 layers
they gave one width MRound is the nearer in 88 to 90, at 0.26 against 0.33,
with scales a median of 3.7 to 3.8 percent from that arm's where the default
arm's are 10.2 to 10.5. And a single reference
number carries a spread whatever produced it: 2.5 percent between seeds on one
setup at mixed 2.5, and seven percent across the reference's own devices,
precisions and releases at one seed (27.36 to 29.24 over rows 41, 45, 84 and
87); at 4 bits on Qwen2.5-0.5B-Instruct, 1.17 percent across four such arms at
one seed (15.0777 to 15.2537 over rows 30, 85, 95 and 83); at 2 bits, 24 percent
between seeds on one setup (rows 88, 33 and 89), 25 percent for one change of
release at one seed (rows 37 and 89) and up to 21 for a change of torch alone
(rows 161 and 396) on Qwen2.5-0.5B-Instruct, and 10
percent between seeds on Qwen2.5-1.5B-Instruct (rows 92 to 94) and 2 percent
on Qwen2.5-3B-Instruct under either tuning (rows 124 to 129), which is why the
tables below give three seeds on one named setup where the claim depends on it.

## Uniform 4 bits

| model | original | reference | MRound | MRound against it | size | ledger |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 14.3248 | 15.2197 | 15.0260 | -1.27 percent | +1.82 percent | row 95 |
| SmolLM2-135M-Instruct | 17.5077 | 22.1758 | 18.9400 | **-14.59 percent** | +2.25 percent | row 54 |
| Qwen2.5-1.5B-Instruct, three seeds | 9.6651 | 10.1388 | 10.0810 | -0.57 percent | +2.62 percent | rows 245, 250 and 251 |
| Qwen2.5-3B-Instruct | 8.5719 | 8.8470 | 8.8948 | +0.54 percent | +3.07 percent | row 246 |
| Qwen2.5-7B-Instruct | 7.3308 | 7.5636 | 7.5829 | +0.25 percent | +2.69 percent | row 247 |

At 4 bits on Qwen2.5-0.5B-Instruct the margin is the size of the reference's own
spread, and its sign depends on what is held equal. MRound is 1.27 percent ahead
at the same group size and 0.50 percent behind at nearly the same bytes, its
group size 128 against the reference's 64 (the group size
table below), while the reference's own four productions of this configuration
at this seed, on two CPUs and one GPU under two releases, span 1.17 percent
(15.0777 to 15.2537, rows 30, 85, 95 and 83). At the same group size MRound's
checkpoint is ahead of all four of them, by 0.34 to 1.49 percent; at nearly the
same bytes all four are ahead of MRound's, by 0.28 to 1.45 percent. This row is
a tie, not a win. It faces auto-round 0.15.0 on the Linux machine's CPU and
MRound's current tree, as the 2 bit tables do; until 2026-09-28 it was row 30,
15.0777 against 15.0807, the reference under 0.14.2 on the Mac's CPU against an
older MRound tree, which stays in the ledger as the comparison. On 2026-11-12
MRound's current tree wrote row 95's checkpoint again to the byte, and the same
comparison gave the same three figures (row 233), so the row stands for the tree
as it is. On the smaller model, where 4 bits is a harder ask relative to the
model's capacity, MRound is ahead by 14.59 percent, which the task suite does
not show (Zero shot tasks on SmolLM2-135M-Instruct, under Mixed precision).

**From 1.5 to 7 billion parameters.** The reference's arms at these sizes ran
its default tuning under auto-round 0.15.0 on the Linux machine's integrated
GPU, in bfloat16 under autocast and uncompiled, as its 2 bit arms at these sizes
did, and at seed 42 each was scored against the MRound checkpoint of the
round-to-nearest table below (rows 245 to 247). On that seed the reference is
0.23, 0.54 and 0.25 percent ahead, each inside the 1.17 percent its own
productions span at half a billion parameters, so each row is a tie by the
reading above. The sign was the same at all three sizes, where at half a billion
parameters it is MRound's, and one seed a side could not say whether that was a
draw or a gap, so both sides ran seeds 43 and 44 at 1.5 billion, the cheapest of
the three, under a rule set before the runs: a gap if the reference's mean over
the three seeds led MRound's by more than the larger of the two sides' own
spreads over them. It does not lead at all:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 10.0821 | 10.1055 | +0.23 percent | row 245 |
| 43 | 10.1821 | 10.0793 | -1.01 percent | row 250 |
| 44 | 10.1521 | 10.0582 | -0.92 percent | row 251 |
| mean | 10.1388 | 10.0810 | -0.57 percent | |

MRound is ahead on two seeds of three and 0.57 percent ahead on the means, which
is inside the reference's own spread over the three seeds, 0.99 percent
(MRound's spans 0.47): a tie, read from either side, with the ranges
overlapping. Seed 42, the draw the three rows rested on, was the reference's
best and MRound's worst. MRound's seed 42 arm is the tree of 2026-11-12 and its
seeds 43 and 44 the tree of 2026-11-17, which differ on a run's path only in
what the rule for time prints and records; its two new runs took 8,092 and
8,134 s, the reference's 11,059 and 11,061. At 3 and 7 billion one seed a side
stands, each a tie by the same reading. The reference takes back little at 7
billion as well: 24.7 percent of round-to-nearest's loss over the original,
against MRound's 18.5, so the small share there is the model's.

**Against round-to-nearest.** The four Qwen2.5 MRound checkpoints of the table
above were also set against round-to-nearest at the same width, group size and
coverage, which rounds the same tensors with nothing learned, all three arms
scored by the evaluator of the tables here (seed 42, the tensors outside the
block stack dense, the 7B with every step in four pieces):

| model | original | round-to-nearest | MRound | MRound against it | its loss taken back | ledger |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 14.3248 | 17.0562 | 15.0260 | -11.90 percent | 74.3 percent | rows 230 and 234 |
| Qwen2.5-1.5B-Instruct | 9.6651 | 10.7108 | 10.1055 | -5.65 percent | 57.9 percent | row 235 |
| Qwen2.5-3B-Instruct | 8.5719 | 9.5814 | 8.8948 | -7.17 percent | 68.0 percent | row 236 |
| Qwen2.5-7B-Instruct | 7.3308 | 7.6402 | 7.5829 | -0.75 percent | 18.5 percent | row 232 |

Each pair of checkpoints holds the same bytes. The last column is the share of
round-to-nearest's loss over the original that MRound takes back. MRound's own
loss over the original falls steadily with size, 4.89, 4.56, 3.77 and 3.44
percent; round-to-nearest's does not, 19.07, 10.82, 11.78 and 4.22, and the
share follows it rather than the size, so the small share at 7 billion reads as
a model that leaves 4 bits less to take back. Every MRound checkpoint started
from searched scales, as every MRound arm here does, so each gap holds the scale
search as well as the tuning. The reference's seed 42 arms take back 67.2, 60.1,
72.7 and 24.7 percent of the same losses, and at 1.5 billion its mean over three
seeds takes back 54.7 percent, MRound's 60.2. The runs took 4,465, 10,410,
21,643 and 57,008 s on a 32 GB Mac, the 0.5B run 24 percent longer than the same
checkpoint took in September, which says how much the machine itself varies, and
peaked at 11.49, 14.25, 20.07 and 28.84 GB (rows 233 to 236 and 232).

**Group size.** Every other row in this document is at group size 64. The
reference's own default is 128, so both sides were run at both on
Qwen2.5-0.5B-Instruct at 4 bits, seed 42, one release and one tree:

| group size | reference | MRound | MRound against it | size | ledger |
|---|---|---|---|---|---|
| 64 | 15.2197 | 15.0260 | -1.27 percent | +1.82 percent | row 95 |
| 128 | 15.5079 | 15.2961 | -1.37 percent | +0.93 percent | row 96 |

Both lose about the same to the coarser grouping, the reference 1.89 percent and
MRound 1.80, so the margin does not depend on the finer group. The size column
is the other half of the reading. MRound's checkpoint at group size 128 holds
462,507,776 bytes of tensors, 0.60 percent fewer than the reference's
465,303,296 at 64, because the format MRound writes, MLX's, stores a 16 bit bias
beside each scale where the reference stores a 4 bit zero point. There, as near
as the two come in size, the reference is ahead, 15.2197 against 15.2961, by
0.50 percent. Under a symmetric scheme neither of the two says anything: the
bias is always minus eight times the scale at 4 bits, and the zero point always
8. Row 95's checkpoint with its biases dropped would hold those same 462,507,776
bytes and be 1.27 percent ahead of the reference; no runtime MRound writes for
loads a checkpoint that way, so the 0.50 percent is what that format costs
today.

**Zero shot tasks.** The same three checkpoints as row 95, through the twelve
task suite (row 97, scored on the Apple GPU as described above), accuracy in
percent, the last column taken before rounding:

| task | original | reference | MRound | MRound against it |
|---|---|---|---|---|
| mean of the twelve | 48.42 | 47.58 | 47.42 | -0.16 points |
| MMLU | 45.84 | 43.74 | 45.04 | +1.30 |
| ARC Easy | 65.57 | 64.90 | 66.08 | +1.18 |
| ARC Challenge | 30.80 | 29.52 | 30.46 | +0.94 |
| TruthfulQA MC1 | 26.81 | 26.56 | 27.29 | +0.73 |
| HellaSwag | 40.59 | 39.18 | 39.75 | +0.58 |
| Winogrande | 55.80 | 56.20 | 56.43 | +0.24 |
| OpenBookQA | 24.00 | 22.40 | 22.40 | 0.00 |
| LAMBADA | 50.09 | 47.78 | 47.58 | -0.19 |
| PIQA | 70.40 | 70.29 | 69.75 | -0.54 |
| TruthfulQA MC2 | 41.82 | 42.23 | 41.64 | -0.59 |
| BoolQ | 67.89 | 67.92 | 65.96 | -1.96 |
| RTE | 61.37 | 60.29 | 56.68 | -3.61 |

The suite agrees with the perplexity: a tie. MRound is ahead on six tasks and
behind on five, with one even, and the two means are within a sixth of a
point; both checkpoints sit about a point below the original, 0.83 for the
reference and 0.99 for MRound. Measured against MRound's own standard error,
two tasks move by more than two of them, MMLU (+1.30 against 0.41) toward
MRound and BoolQ (-1.96 against 0.83) toward the reference; across twelve tasks
that is not remarkable, and the ledger keeps accuracies rather than per
document outcomes, so no paired test can be taken from it. On `acc_norm`,
over the five tasks that define it, the reference leads by 0.43 points (50.13
against 49.71, the original 50.12). LAMBADA's own perplexity, which that task
reports beside its accuracy, orders the three as wikitext does: 11.73 for the
original, 13.77 for the reference and 13.58 for MRound. Every standard error,
the `acc_norm` figures and the document counts are in the row; TruthfulQA
MC2's accuracy is the probability mass on the true answers, by that task's own
definition.

The group size pair went through the suite as well (row 104, the three
checkpoints of row 96). At group size 128 the reference's mean is 47.30 and
MRound's 46.98, 0.32 points apart, MRound ahead on five tasks and behind on
seven, and `acc_norm` agrees (49.65 for the reference against 48.82). Both lose
to the coarser grouping, the reference 0.28 points and MRound 0.44. At nearly
the same bytes, MRound's checkpoint at 128 against the reference's at 64, the
reference is 0.60 points ahead, 47.58 against 46.98, where the perplexity put it
0.50 percent ahead. So at 4 bits the suite leans the reference's way by a third
of a point or less at either group size, while the perplexity leans MRound's way
by 1.27 and 1.37 percent: the same tie, read from the other side. LAMBADA's own
perplexity still favors MRound at 128, 13.42 against 15.07. One task moved a
long way between the two group sizes: MRound's difference on ARC Easy went
from +1.18 points at 64 to -2.99 at 128, so a swing of several points on one
task between two checkpoints is not confined to low widths.

**Zero shot tasks from 1.5 to 3 billion parameters.** The three pairs of
checkpoints of the Qwen2.5-1.5B-Instruct row (rows 336 to 338, of rows 245, 250
and 251), in the form of the 2 bit tables below, the reference and MRound as the
mean of the three seeds and the last column the range of the difference across
them:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 57.82 | 57.24 | 57.40 | +0.16 points | -0.08 to +0.40 |
| TruthfulQA MC1 | 31.09 | 29.70 | 30.80 | +1.10 | +0.12 to +2.08 |
| TruthfulQA MC2 | 46.60 | 45.08 | 45.95 | +0.88 | -0.95 to +2.24 |
| LAMBADA | 61.03 | 60.06 | 60.93 | +0.87 | +0.19 to +1.46 |
| RTE | 75.09 | 76.29 | 76.90 | +0.60 | -0.36 to +2.17 |
| HellaSwag | 50.79 | 49.72 | 50.02 | +0.30 | +0.13 to +0.59 |
| PIQA | 76.28 | 74.92 | 75.21 | +0.29 | +0.11 to +0.54 |
| MMLU | 60.11 | 58.68 | 58.94 | +0.26 | -0.28 to +0.89 |
| BoolQ | 78.01 | 77.41 | 77.51 | +0.10 | -0.21 to +0.64 |
| Winogrande | 62.90 | 62.83 | 62.69 | -0.13 | -0.63 to +0.63 |
| OpenBookQA | 31.80 | 32.00 | 31.53 | -0.47 | -1.60 to +0.60 |
| ARC Easy | 76.85 | 76.45 | 75.65 | -0.80 | -1.52 to -0.38 |
| ARC Challenge | 43.34 | 43.71 | 42.61 | -1.11 | -2.39 to +0.51 |

The suite reads as the perplexity does: a tie. MRound is 0.16 points ahead on
the mean, ahead on seeds 42 and 44 by 0.40 and 0.15 points and behind on seed 43
by 0.08 (57.54, 57.16 and 57.49 against 57.14, 57.24 and 57.34), the ranges
overlapping, and it leads on eight, five and eight of the twelve tasks, with one
even on seed 43; on every seed each side stays within 0.7 points of the
original's 57.82. MRound leads at every seed on LAMBADA, HellaSwag, PIQA and
TruthfulQA MC1, and the reference on ARC Easy. `acc_norm` over its five tasks
favors the reference on seeds 42 and 43 and MRound on seed 44 (60.40, 59.89 and
61.03 against 60.77, 61.25 and 60.39), and LAMBADA's own perplexity favors
MRound at every seed (6.03 to 6.09 against 6.20 to 6.42, the original 5.90).

The Qwen2.5-3B-Instruct row (row 345, of row 246), one seed a side:

| task | original | reference | MRound | MRound against it |
|---|---|---|---|---|
| mean of the twelve | 62.77 | 62.65 | 62.54 | -0.11 points |
| TruthfulQA MC2 | 58.68 | 57.12 | 59.59 | +2.47 |
| TruthfulQA MC1 | 41.86 | 40.02 | 42.35 | +2.33 |
| LAMBADA | 66.23 | 65.50 | 65.83 | +0.33 |
| HellaSwag | 56.38 | 55.50 | 55.44 | -0.06 |
| MMLU | 65.47 | 64.68 | 64.62 | -0.06 |
| PIQA | 77.69 | 78.35 | 77.97 | -0.38 |
| Winogrande | 69.22 | 68.98 | 68.51 | -0.47 |
| OpenBookQA | 32.80 | 31.40 | 30.80 | -0.60 |
| ARC Challenge | 45.90 | 47.61 | 46.76 | -0.85 |
| BoolQ | 80.12 | 80.95 | 79.88 | -1.07 |
| RTE | 81.95 | 83.39 | 82.31 | -1.08 |
| ARC Easy | 76.89 | 78.24 | 76.43 | -1.81 |

A tie as well, leaning the reference's way as the perplexity does, by 0.54
percent there: MRound is 0.11 points behind on the mean and leads on three
tasks, LAMBADA and the two TruthfulQA tasks, and of the nine it trails, only ARC
Easy by more than two of its standard errors (1.81 points against 0.87). On
`acc_norm` the reference leads, 63.84 against 62.90, above the original's 63.23,
while LAMBADA's own perplexity favors MRound, 4.61 against 4.68 (the original
4.46). The SmolLM2-135M-Instruct row went through the suite with that model's
other two tables (Mixed precision, below), and there the suite does not show the
14.59 percent.

**Against GPTQ and AWQ.** The reference is the bar because it implements the
method MRound implements, which says nothing about where that method sits among
the quantizers people use. To place it at one point, the 4 bit
Qwen2.5-0.5B-Instruct checkpoint of row 95, to the byte, was set against GPTQ
and AWQ as `mlx-lm` 0.32.2 implements them, the implementations a Mac user has.
Both were tuned on the very tokens MRound's checkpoint was tuned on, 128
sequences of 2,048 tokens checked by content hash, quantize the same 168 layers
at 4 bits and group size 64 with the embedding dense, and hold the same bytes
on disk; each was scored with the original and MRound's checkpoint, in one
process, by the evaluator of the tables here:

| method | original | it | MRound | MRound against it | its loss taken back | mean accuracy, it and MRound | ledger |
|---|---|---|---|---|---|---|---|
| GPTQ | 14.3248 | 15.3502 | 15.0260 | -2.11 percent | 62.5 percent | 46.87 and 47.42 | rows 257 and 258 |
| AWQ | 14.3248 | 15.8255 | 15.0260 | -5.05 percent | 45.1 percent | 46.17 and 47.42 | rows 255 and 259 |

The share taken back is of round-to-nearest's loss over the original (17.0562,
row 234), as in the table against round-to-nearest above, where MRound takes
back 74.3 percent and the reference 67.2: at this point the method is ahead of
both other methods, and MRound's implementation of it furthest. The task suite
gives the same order, the reference and MRound 0.16 points apart (row 97) and
both ahead of GPTQ and AWQ, MRound on ten of the twelve tasks against GPTQ and
nine against AWQ. Past two of MRound's standard errors, MRound leads GPTQ on
LAMBADA by 4.27 points and trails it on RTE, a task of 277 examples, by 6.86,
and leads AWQ on ARC Easy by 4.46 and on RTE by 6.86. AWQ is 1.13 points ahead
of MRound on LAMBADA, whose own perplexity orders the three the same way: 12.95
for AWQ, 13.58 for MRound and 16.93 for GPTQ, against 11.73 for the original.
The original's accuracies and MRound's came out exactly as in row 97, to the
last digit.

Three things qualify it. Both methods ran their library's own settings, and
both round with a free bias per group where MRound's symmetric scheme ties it
to the scale, so at the same bytes theirs is the more expressive format. It is
one model, one width and one calibration draw a side. And GPTQ ran on the model
cast to float32, and was stored back in bfloat16: as `mlx-lm` ships it, it forms
each batch's Hessian product in the model's bfloat16, and on this model five of
its 168 damped Hessians then have no Cholesky factor, the five layers whose
scales came out not a number in the first arm (row 254, retracted by row 256),
where in float32 none of the 168 has so much as a negative eigenvalue. GPTQ's
own reference code forms those products in float32. Nor is it a comparison of
cost: GPTQ took 221 s and AWQ 910 s on the 32 GB Mac where MRound's checkpoint
took 4,465 s, and they peaked at 19.15 and 25.53 GB where MRound peaked at
11.49.

## Uniform 2 bits

**At the reference's learning rate, on one tree.** Below 4 bits MRound follows
the reference's learning rate rule since 0.1.0a6 ([CHANGELOG.md](CHANGELOG.md)):
at the standard 200 steps a 2 bit run starts at `1.0 / iters`, where MRound
started at `2.0 / iters`. Every 2 bit table was measured again at it, four sizes
of Qwen2.5 at three seeds each, each MRound checkpoint scored against the
reference's arms of its own seed under both of the reference's tunings
(auto-round 0.15.0; at 0.5 billion parameters on the Linux machine's CPU in
float32, above it on its integrated GPU under bfloat16 autocast, uncompiled).
MRound leaves the tensors outside the block stack dense, and runs each step of
the 7 billion parameter model in four pieces, which draws another checkpoint, as
a change of seed does:

| model | seed | MRound | the reference's SignRound v2 | MRound against it | the reference's default | MRound against it | ledger |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 42 | 41.1546 | 47.7076 | -13.74 percent | 57.0002 | -27.80 percent | rows 159, 160 |
| | 43 | 37.3463 | 40.2103 | -7.12 percent | 49.3534 | -24.33 percent | rows 161, 162 |
| | 44 | 39.2488 | 41.6129 | -5.68 percent | 63.1077 | -37.81 percent | rows 163, 164 |
| | **mean** | **39.2499** | 43.1769 | **-9.10 percent** | 56.4871 | **-30.52 percent** | |
| Qwen2.5-1.5B-Instruct | 42 | 20.8777 | 21.9922 | -5.07 percent | 24.1720 | -13.63 percent | rows 165, 166 |
| | 43 | 20.3012 | 21.6616 | -6.28 percent | 23.6660 | -14.22 percent | rows 167, 168 |
| | 44 | 20.0450 | 21.7452 | -7.82 percent | 26.1110 | -23.23 percent | rows 169, 170 |
| | **mean** | **20.4080** | 21.7997 | **-6.38 percent** | 24.6497 | **-17.21 percent** | |
| Qwen2.5-3B-Instruct | 42 | 17.2495 | 17.4454 | -1.12 percent | 20.1332 | -14.32 percent | rows 151, 152 |
| | 43 | 16.2552 | 17.6121 | -7.70 percent | 19.8525 | -18.12 percent | rows 155, 156 |
| | 44 | 16.9670 | 17.2059 | -1.39 percent | 19.6877 | -13.82 percent | rows 157, 158 |
| | **mean** | **16.8239** | 17.4211 | **-3.43 percent** | 19.8912 | **-15.42 percent** | |
| Qwen2.5-7B-Instruct | 42 | 13.5454 | 13.9075 | -2.60 percent | 13.7508 | -1.49 percent | rows 173, 174 |
| | 43 | 12.7227 | 13.0874 | -2.79 percent | 12.9913 | -2.07 percent | rows 153, 154 |
| | 44 | 12.9915 | 13.0846 | -0.71 percent | 13.3012 | -2.33 percent | rows 171, 172 |
| | **mean** | **13.0865** | 13.3598 | **-2.05 percent** | 13.3478 | **-1.96 percent** | |

The originals score 14.3248, 9.6651, 8.5719 and 7.3308, and MRound's checkpoints
are 2.63, 4.27, 5.37 and 4.42 percent larger than the reference's packed at the
same width. The 3 billion parameter arms and the 7 billion one at seed 43 ran
before the change, with the rate given by hand; the tree that made the change
writes at its default the same checkpoint it writes with that rate given by
hand, to the byte (checked at 0.5 billion parameters, seed 42), so they are its
own. Round-to-nearest at 2 bits, the same tensors rounded with nothing learned,
scores 3,306.8675 at 7 billion parameters (row 231, set there against the seed
42 checkpoint of MRound's earlier rate, 14.8169), so at this width the scale
search and the tuning together take back nearly all that rounding loses, as at
the smaller sizes.

MRound is ahead on every seed of every size against both tunings, 24
comparisons. Against the reference's own SignRound v2 tuning the lead shrinks as
the model grows, 9.10, 6.38, 3.43 and 2.05 percent, and only at 1.5 billion are
the ranges apart, MRound's worst draw 3.62 percent ahead of the reference's
best; at 0.5, 3 and 7 billion MRound's worst draw is 2.35, 0.25 and 3.52 percent
behind the reference's best, so those three support the paired statement,
MRound ahead on each of three calibration draws against the reference running
the same method, and not a separation. Against the default tuning the ranges
are apart from 0.5 to 3 billion and overlap at 7 billion, where the reference's
two tunings are level, 13.3598 and 13.3478, and MRound is about 2 percent ahead
of both. The means are ratios of the means; averaging the per seed ratios moves
none by more than 0.54 points. The reference's side of the 0.5 billion parameter
table stands on torch 2.13.0. Its six arms made again on 2.16.0 leave MRound
ahead on every seed of both tunings, and by other margins: 20.78 percent on the
means against the default tuning and 14.91 against the SignRound v2 one, the
ranges apart for both (rows 387 and 393 to 397; Which release of the reference,
below). So this table says who is ahead there and not by how much. In the
checkpoint distance the scoring runs print
(their own output, not a ledger figure), MRound's weights sit 0.297 to 0.312
from the reference's SignRound v2 weights of the same seed at every size, as far
as the reference's own checkpoints sit from each other when only the seed or the
release changes, 0.30 to 0.34.

**Zero shot tasks on these checkpoints**, the three seeds of the 0.5 billion
parameter table, each MRound checkpoint against both of the reference's arms of
its seed (rows 175 to 180, scored on the Apple GPU as described above), accuracy
in percent, the reference and MRound as the mean of the three seeds and each per
seed column the range of the difference across them:

| task | original | MRound | the reference's default | MRound against it | per seed | the reference's SignRound v2 | MRound against it | per seed |
|---|---|---|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 38.67 | 36.97 | +1.70 points | +1.37 to +1.87 | 38.53 | +0.13 points | -0.72 to +1.22 |
| LAMBADA | 50.09 | 23.18 | 15.25 | +7.94 | +7.20 to +9.08 | 23.00 | +0.19 | -1.05 to +0.95 |
| BoolQ | 67.89 | 61.60 | 57.35 | +4.25 | +4.10 to +4.40 | 60.47 | +1.13 | -0.98 to +4.62 |
| ARC Easy | 65.57 | 50.06 | 45.99 | +4.07 | +3.41 to +4.88 | 49.69 | +0.36 | -0.84 to +2.31 |
| OpenBookQA | 24.00 | 17.67 | 15.07 | +2.60 | +1.80 to +3.40 | 17.87 | -0.20 | -1.00 to +0.20 |
| PIQA | 70.40 | 61.68 | 60.08 | +1.60 | +1.36 to +1.80 | 60.74 | +0.94 | +0.44 to +1.31 |
| HellaSwag | 40.59 | 31.35 | 30.27 | +1.07 | +0.72 to +1.45 | 31.09 | +0.26 | +0.21 to +0.29 |
| ARC Challenge | 30.80 | 21.73 | 20.73 | +1.00 | -0.09 to +2.39 | 20.62 | +1.11 | +0.09 to +2.82 |
| MMLU | 45.84 | 23.37 | 22.97 | +0.40 | +0.10 to +0.98 | 23.41 | -0.05 | -1.03 to +0.95 |
| TruthfulQA MC1 | 26.81 | 26.89 | 26.89 | 0.00 | -0.37 to +0.49 | 25.74 | +1.14 | +0.61 to +1.47 |
| TruthfulQA MC2 | 41.82 | 44.03 | 44.34 | -0.31 | -1.76 to +1.73 | 42.97 | +1.06 | -0.01 to +1.82 |
| Winogrande | 55.80 | 50.99 | 52.04 | -1.05 | -1.74 to -0.55 | 52.07 | -1.08 | -2.76 to +0.71 |
| RTE | 61.37 | 51.50 | 52.71 | -1.20 | -3.25 to 0.00 | 54.75 | -3.25 | -7.94 to +0.72 |

Against the default tuning the perplexity margin shows on the tasks: MRound's
mean accuracy is ahead on every seed, by 1.37 to 1.87 points (38.18, 38.96 and
38.87 against 36.81, 37.11 and 37.00), and it leads on eight, eight and nine of
the twelve tasks. Against the reference's own SignRound v2 tuning the suite
calls a tie: 0.13 points on the mean, MRound behind on seeds 42 and 44, by 0.72
and 0.09 points, and ahead on seed 43 by 1.22 (against 38.90, 37.74 and 38.96),
leading on five, eleven and seven tasks; RTE, 277 documents with a standard
error of three points, makes 0.66 of seed 42's 0.72. At every seed MRound leads
both tunings on PIQA, on HellaSwag and on `acc_norm` over its five tasks (39.32
to 39.52 against 37.08 to 37.95 and 38.52 to 39.15), and the SignRound v2 tuning
on ARC Challenge and TruthfulQA MC1 as well; Winogrande favors the reference.
LAMBADA's own perplexity, 113 to 124 for MRound, is better than the default
tuning's at every seed (275 to 352) and than the SignRound v2 tuning's on two
seeds of three (99 to 146; 11.73 for the original). The reference's arms are
those the earlier rate's tables below were scored against, and their figures
came out the same to the last digit. MRound's checkpoints of the earlier rate
scored 39.02 against them, 0.36 points more than these, about half of it on RTE,
where on wikitext2 the two sets are level (0.17 percent apart): at the earlier
rate the suite put MRound 2.05 and 0.49 points ahead of the two tunings, both on
every seed.

**Zero shot tasks at 1.5 and 3 billion parameters**, in the same form, each
MRound checkpoint against both of the reference's arms of its seed: on
Qwen2.5-1.5B-Instruct (rows 330 to 335, of rows 165 to 170),

| task | original | MRound | the reference's default | MRound against it | per seed | the reference's SignRound v2 | MRound against it | per seed |
|---|---|---|---|---|---|---|---|---|
| mean of the twelve | 57.82 | 45.24 | 42.67 | +2.57 points | +2.40 to +2.79 | 44.57 | +0.67 points | +0.03 to +1.07 |
| LAMBADA | 61.03 | 40.55 | 29.75 | +10.80 | +9.37 to +13.00 | 37.89 | +2.66 | +1.94 to +3.61 |
| MMLU | 60.11 | 29.62 | 25.26 | +4.35 | +2.12 to +5.58 | 28.79 | +0.83 | -3.07 to +6.39 |
| OpenBookQA | 31.80 | 23.47 | 20.13 | +3.33 | +1.80 to +4.80 | 23.27 | +0.20 | -0.40 to +0.80 |
| ARC Easy | 76.85 | 61.71 | 58.45 | +3.27 | +2.06 to +5.60 | 60.73 | +0.98 | -0.08 to +1.81 |
| PIQA | 76.28 | 66.94 | 64.58 | +2.36 | +1.14 to +2.99 | 66.76 | +0.18 | -0.76 to +0.92 |
| ARC Challenge | 43.34 | 29.75 | 27.93 | +1.82 | +1.37 to +2.39 | 29.18 | +0.57 | -0.60 to +1.19 |
| HellaSwag | 50.79 | 37.88 | 36.11 | +1.76 | +1.52 to +2.18 | 37.46 | +0.41 | +0.36 to +0.49 |
| Winogrande | 62.90 | 57.43 | 55.96 | +1.47 | +1.03 to +1.74 | 57.72 | -0.29 | -0.87 to +0.32 |
| TruthfulQA MC1 | 31.09 | 26.36 | 25.13 | +1.22 | -1.84 to +3.18 | 26.44 | -0.08 | -0.37 to +0.12 |
| TruthfulQA MC2 | 46.60 | 42.09 | 41.57 | +0.52 | -1.66 to +2.79 | 41.25 | +0.84 | -0.26 to +1.83 |
| RTE | 75.09 | 62.33 | 62.09 | +0.24 | -2.89 to +1.81 | 62.33 | 0.00 | -2.53 to +5.05 |
| BoolQ | 78.01 | 64.75 | 65.07 | -0.32 | -2.81 to +2.72 | 63.03 | +1.72 | +0.46 to +2.69 |

and on Qwen2.5-3B-Instruct (rows 339 to 344, of rows 151, 152 and 155 to 158):

| task | original | MRound | the reference's default | MRound against it | per seed | the reference's SignRound v2 | MRound against it | per seed |
|---|---|---|---|---|---|---|---|---|
| mean of the twelve | 62.77 | 49.97 | 47.11 | +2.86 points | +2.03 to +4.10 | 48.57 | +1.40 points | -0.59 to +2.47 |
| LAMBADA | 66.23 | 51.17 | 38.36 | +12.81 | +11.47 to +13.76 | 50.13 | +1.03 | -1.18 to +3.47 |
| OpenBookQA | 32.80 | 25.00 | 19.53 | +5.47 | +4.40 to +6.40 | 24.53 | +0.47 | -0.80 to +1.60 |
| RTE | 81.95 | 67.75 | 62.70 | +5.05 | -12.64 to +24.55 | 61.25 | +6.50 | -20.22 to +20.58 |
| ARC Easy | 76.89 | 66.99 | 62.08 | +4.91 | +2.36 to +8.00 | 67.93 | -0.94 | -1.89 to -0.25 |
| ARC Challenge | 45.90 | 34.67 | 32.34 | +2.33 | +0.94 to +4.61 | 34.04 | +0.63 | -0.60 to +1.28 |
| HellaSwag | 56.38 | 42.47 | 40.25 | +2.22 | +2.03 to +2.38 | 41.88 | +0.60 | -0.12 to +1.22 |
| PIQA | 77.69 | 69.97 | 68.17 | +1.80 | +0.11 to +2.72 | 69.77 | +0.20 | -0.82 to +0.98 |
| Winogrande | 69.22 | 58.70 | 57.01 | +1.68 | +0.79 to +2.68 | 59.72 | -1.03 | -2.13 to +0.47 |
| MMLU | 65.47 | 39.13 | 38.06 | +1.06 | -3.08 to +3.26 | 37.44 | +1.68 | -1.24 to +3.72 |
| TruthfulQA MC1 | 41.86 | 31.99 | 32.31 | -0.33 | -2.57 to +1.10 | 30.11 | +1.88 | +0.12 to +3.79 |
| BoolQ | 80.12 | 63.68 | 64.60 | -0.92 | -5.87 to +4.46 | 59.42 | +4.26 | +3.30 to +4.86 |
| TruthfulQA MC2 | 58.68 | 48.17 | 49.94 | -1.77 | -5.25 to +0.38 | 46.63 | +1.54 | -2.12 to +5.06 |

Against the default tuning the suite shows the perplexity margin at both sizes,
as at half a billion: MRound is ahead on every seed, by 2.40 to 2.79 points at
1.5 billion and by 2.03 to 4.10 at 3 billion, with the ranges apart (MRound's
worst draw 44.59 against the reference's best 43.07, and 49.66 against 47.99),
and it leads on ten, eleven and ten of the twelve tasks at 1.5 billion and on
nine, ten and ten at 3 billion; LAMBADA moves most, by 10.80 and 12.81 points on the means. Against the
reference's own SignRound v2 tuning MRound is ahead on the mean at both sizes,
by 0.67 points at 1.5 billion, on every seed (by 0.03 to 1.07), and by 1.40 at 3
billion, on two seeds of three, the ranges overlapping at both. The seed it is
behind on at 3 billion, 43, by 0.59 points, is RTE's: there the reference's arm
answers 215 of the 277 documents right and MRound's 159, which moves that seed's
mean by 1.68 points, and the other eleven tasks put MRound 1.19 points ahead. At
this width on that model RTE spreads by 17.3 to 25.6 points across the three
seeds within each column and BoolQ by 11.4 to 17.2, where no other task spreads
by more than 8.1, so on those two a score says more about the seed than about
the implementation, as on three tasks at mixed 2.5 on half a billion (Mixed
precision, below).

On the measures nearest to perplexity MRound leads the default tuning at every
seed of both sizes: on `acc_norm` over its five tasks (46.75 to 47.66 against
44.39 to 45.30, and 51.87 to 52.76 against 48.03 to 50.22), and on LAMBADA's own
perplexity, about half the reference's (19.24 to 22.30 against 37.36 to 50.90,
and 10.15 to 10.41 against 20.98 to 25.28; the originals 5.90 and 4.46). It
leads the SignRound v2 tuning on both at every seed at 1.5 billion and on two
seeds of three at 3 billion. On the mean MRound loses 83 and 82 percent of what
the default tuning loses to the original at the two sizes, and 95 and 90 percent
of what the SignRound v2 tuning loses, where at half a billion it is 85 and 99.
The option closes 74 and 51 percent of the suite's lead at the two sizes, where
it closes 67 and 81 percent of the gap in mean perplexity (92 and 77 at half a
billion): at 3 billion the suite keeps more of MRound's lead against the option
than the perplexity does.

At its earlier rate MRound was 9.25, 0.78 and 1.25 percent ahead of the
SignRound v2 tuning on the means and 5.87 behind (rows 105 to 107, 131 to 133,
127 to 129, and 134, 137 and 139), and 30.63, 12.25 and 13.51 ahead of the
default tuning and 5.96 behind (rows 88, 33 and 89, 92 to 94, 124 to 126, and
135, 138 and 140). The change moved the 1.5 billion table by 5.65 percent, the 3
billion by 2.20 and the 7 billion by 7.47, and left the 0.5 billion level, 0.17
percent, against checkpoints from earlier trees and of an earlier rounding
(Mixed precision, below) as well as an earlier rate. The
tables that follow were tuned at that rate and stay as its record: each stands
as measured, and none is the current default's.

**At MRound's earlier rate.** Three seeds on Qwen2.5-0.5B-Instruct (original
14.3248), changing only the calibration draw, the reference at auto-round 0.15.0
and at its default tuning on every row:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 57.0002 | 41.2332 | -27.66 percent | row 88 |
| 43 | 49.3534 | 36.9670 | -25.10 percent | row 33 |
| 44 | 63.1077 | 39.3524 | -37.64 percent | row 89 |
| **mean** | **56.4871** | **39.1842** | **-30.63 percent** | |

The margin survives the spread: MRound's worst draw beats the reference's best
by 16.45 percent. Size is +2.63 percent throughout. The mean quoted is the ratio
of the means; averaging the three per seed ratios instead gives 30.13 percent,
and the per seed ratios themselves run from 25.10 to 37.64, so the mean is not
quoted without them. The reference's own three draws span 24.35 percent of
their mean here, MRound's 10.89.

This table replaced an earlier one on 2026-09-26. The same three seeds against
auto-round 0.14.2 (rows 31, 34 and 37) gave 58.3402, 49.4642 and 50.3438, a
mean of 52.7161 against the same 39.1842 and a margin of 25.67 percent. Those
rows stay in the ledger as valid measurements against a named release; they are
the release comparison below, not three more samples of this table, and the two
must not be pooled.

**Against the reference's own SignRound v2 tuning.** The same three seeds
again with the reference's `enable_alg_ext` turned on and no other setting
changed (auto-round 0.15.0, the same recipe, the same machine's CPU in float32;
that machine's operating system release did change in between, which moved
neither tuning's checkpoint, as said below), each arm scored against the MRound
checkpoint the table above scored its default arm against, so MRound's column
is the same three checkpoints:

| seed | reference | MRound | MRound against it | the reference's default arm | ledger |
|---|---|---|---|---|---|
| 42 | 47.7076 | 41.2332 | -13.57 percent | 57.0002 | row 105 |
| 43 | 40.2103 | 36.9670 | -8.07 percent | 49.3534 | row 106 |
| 44 | 41.6129 | 39.3524 | -5.43 percent | 63.1077 | row 107 |
| **mean** | **43.1769** | **39.1842** | **-9.25 percent** | 56.4871 | |

MRound is ahead on every seed, and by much less. With the option on the
reference scores 16.30, 18.53 and 34.06 percent below its default arm of the
same seed, 23.56 percent on the mean, which closes 77 percent of the gap in mean
perplexity. Each of those is one draw against another (the change of system
between them moved neither arm at seed 42, below), and at this width a default
arm has moved by 25 percent under a change of release alone (rows 37 and 89), so
each depends on the default draw it is taken against: against the default arms
of the same seeds under 0.14.2 (rows 31, 34 and 37) the same three arms are
18.23, 18.71 and 17.34 percent lower, and the gap closed is 70 percent. Read
together they say that most of the margin in the earlier rate's first table sat
between the reference's two tunings and not between the two implementations.
That reading is one environment's: on torch 2.16.0 the option takes 6.91 percent
off the mean and not 23.56 (Which release of the reference, below). The
two ranges overlap here, as they did in no other three seed perplexity table in
this document when it was measured: MRound's worst draw is 2.54 percent behind
the reference's best. The mean of the per seed ratios is 9.02 percent and they
run from 5.43 to 13.57; a 95 percent Student interval on those three points,
quoted to show how little three points constrain, runs from 19.3 percent ahead
to 1.3 behind. So this table supports a paired statement, that MRound's
checkpoint scored better on each of three calibration draws against the
reference running the same method, and not the stronger one that table supports.
Size is the same +2.63 percent. With the option on the reference's three draws
span 17.36 percent of their mean, against 24.35 for the default arms under this
release and 16.84 for the default arms of the same seeds under 0.14.2, so three
draws do not show the option steadying it.

Two things this table left open are settled. The reference's documentation
recommends the option together with its stronger recipe at 2 bits; with both
sides at that recipe MRound is 3.07 percent ahead on the means, on every seed,
the ranges overlapping (The reference at its stronger recipe, below). The other
was the machine. Its operating system changed release between the
two sets of reference arms (rows 105 to 107 record Ubuntu 26.04.1, rows 88, 33
and 89 Ubuntu 24.04, the package inventory being the same one), and the machine
was then reinstalled and its environment rebuilt. On the reinstalled system
both of seed 42's arms were produced again (rows 117 and 118), and each is the
checkpoint of row 88 or of row 105 to the bit, with the same perplexity: the
change of system moved neither tuning, so the two reference columns differ in
the option alone, measured at seed 42 and taken at seeds 43 and 44 on the
strength of it. The head to head in each row never depended on that. The same
two arms give the option's price at one seed on one system: the block loop took
20,012 s with the option on against 17,678 s without, 13.2 percent longer, with
9.3 percent more resident memory, and the same pair produced again under
auto-round 0.16.0, which wrote the same two checkpoints (rows 119 and 120),
took 19,840 s against 17,359 s, 14.3 percent longer, with 9.6 percent more.
Read across the change of system the three
seeds had shown 15 to 17 percent, 16.9 at seed 42 (totals of 20,102 to 20,440 s
with the option on against 17,334 to 17,750 s without), and the reinstalled
system timed the default arm 1.8 percent slower than row 88's and the arm with
the option 1.4 percent faster than row 105's, so a time read across two systems
carries a couple of percent either way. Part of that price is the release's and
not the method's: under auto-round 0.15.0 and 0.16.0 alike the option's tuning
runs its block forward uncompiled where the default tuning compiles it.

**Zero shot tasks** on the three pairs of checkpoints of the earlier rate's
first table, the reference at its default tuning (rows 98 to 100, scored on the
Apple GPU as described above), accuracy in percent, the reference and MRound as
the mean of the three seeds and the last column the range of the difference
across them:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 36.97 | 39.02 | +2.05 points | +1.94 to +2.22 |
| LAMBADA | 50.09 | 15.25 | 24.12 | +8.87 | +7.84 to +9.74 |
| BoolQ | 67.89 | 57.35 | 61.95 | +4.60 | +3.88 to +5.54 |
| ARC Easy | 65.57 | 45.99 | 50.31 | +4.32 | +3.03 to +5.39 |
| ARC Challenge | 30.80 | 20.73 | 22.75 | +2.02 | +1.02 to +2.65 |
| OpenBookQA | 24.00 | 15.07 | 17.00 | +1.93 | +1.00 to +3.00 |
| HellaSwag | 40.59 | 30.27 | 31.44 | +1.17 | +0.67 to +1.66 |
| RTE | 61.37 | 52.71 | 53.55 | +0.84 | 0.00 to +2.17 |
| PIQA | 70.40 | 60.08 | 60.90 | +0.82 | -0.16 to +2.29 |
| TruthfulQA MC2 | 41.82 | 44.34 | 45.14 | +0.80 | -1.50 to +3.45 |
| MMLU | 45.84 | 22.97 | 23.43 | +0.46 | -0.01 to +1.31 |
| Winogrande | 55.80 | 52.04 | 52.09 | +0.05 | -0.79 to +1.42 |
| TruthfulQA MC1 | 26.81 | 26.89 | 25.62 | -1.26 | -2.94 to +0.86 |

That table's perplexity margin shows on the tasks. MRound's mean accuracy is
ahead on every seed, by 1.94 to 2.22 points (39.03, 39.05 and 38.99 against
36.81, 37.11 and 37.00), the two ranges separated by 1.88 points, and it leads
on nine or ten of the twelve tasks at each seed. Much of the suite is at its
floor at this width, though, and the reading has to say which tasks still
discriminate. MMLU sits at 23 percent for both against a quarter for a guess,
ARC Challenge and OpenBookQA are below a quarter, and Winogrande is about two
points above a half. The reference scores exactly RTE's majority class share,
52.71 percent, on all three seeds, which is what answering one way throughout
gives. BoolQ's 62.17 percent is its share of yes answers, which MRound's seeds
sit at (one of them a single document above it) and the reference's fall below,
so neither does better than answering yes by more than one document in 3,270.
TruthfulQA runs against quality altogether here, the reference's MC2 above the
original's. Where both stay clear of their floor, on LAMBADA, ARC Easy,
HellaSwag and PIQA, MRound leads on all four on average and on the first three
at every seed, LAMBADA by 7.8 to 9.7 points. The spread that dominates that
perplexity table is not in the suite: the reference's three perplexities span 24
percent of their mean and its three task means 0.30 points, and its worst seed
by perplexity is in the middle on the tasks. `acc_norm` over its five tasks
agrees (39.20 to 39.46 for MRound against 37.08 to 37.95), and so does LAMBADA's
own perplexity, 78 to 116 for MRound against 275 to 352 (11.73 for the
original).

**Zero shot tasks against the reference's own SignRound v2 tuning**, on the
three pairs of the table with the option on (rows 111 to 113, scored as above),
in the same form:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 38.53 | 39.02 | +0.49 points | +0.03 to +1.31 |
| TruthfulQA MC2 | 41.82 | 42.97 | 45.14 | +2.17 | +0.25 to +3.53 |
| ARC Challenge | 30.80 | 20.62 | 22.75 | +2.13 | +1.19 to +2.82 |
| BoolQ | 67.89 | 60.47 | 61.95 | +1.48 | -0.12 to +4.10 |
| LAMBADA | 50.09 | 23.00 | 24.12 | +1.12 | +0.89 to +1.49 |
| ARC Easy | 65.57 | 49.69 | 50.31 | +0.62 | -0.76 to +2.82 |
| HellaSwag | 40.59 | 31.09 | 31.44 | +0.36 | +0.24 to +0.48 |
| PIQA | 70.40 | 60.74 | 60.90 | +0.16 | -0.71 to +1.36 |
| Winogrande | 55.80 | 52.07 | 52.09 | +0.03 | -2.37 to +1.66 |
| MMLU | 45.84 | 23.41 | 23.43 | +0.01 | -1.15 to +1.15 |
| TruthfulQA MC1 | 26.81 | 25.74 | 25.62 | -0.12 | -1.47 to +1.84 |
| OpenBookQA | 24.00 | 17.87 | 17.00 | -0.87 | -1.80 to -0.20 |
| RTE | 61.37 | 54.75 | 53.55 | -1.20 | -2.53 to +1.44 |

MRound's column is the same three checkpoints as in the table above, and its
figures came out identical to the last digit, as the original's did. Against
the reference's own tuning the suite's lead shrinks the way the gap in
perplexity did: 0.49 points of mean accuracy where the default arms gave 2.05,
so the option closed 76 percent of it, against 77 percent of the gap in mean
perplexity. MRound is still ahead on every seed, but by 0.14, 1.31 and 0.03
points (39.03, 39.05 and 38.99 against 38.90, 37.74 and 38.96), so on two seeds
of three by less than a sixth of a point, and it leads on eight, nine and five
of the twelve tasks. What still favors MRound at every seed is the part of the
suite nearest to perplexity: LAMBADA, by 0.9 to 1.5 points, and its own
perplexity, 78 to 116 for MRound against 99 to 146; HellaSwag, by 0.2 to 0.5;
ARC Challenge, by 1.2 to 2.8; and `acc_norm` over its five tasks (39.20 to
39.46 against 38.52 to 39.15). OpenBookQA favors the reference at every seed.
The perplexity spread is not on the tasks here either: the reference's best
seed by perplexity, 43, is its worst on the suite.

**Qwen2.5-1.5B-Instruct**, original 9.6651, three seeds, the reference at
auto-round 0.15.0 on the Linux machine's integrated GPU at its default
precision there (bfloat16 under autocast, uncompiled because that device's
compiler refuses the bfloat16 kernels; on that machine's CPU the table would
have taken three days), MRound on the current tree:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 24.1720 | 20.8947 | -13.56 percent | row 92 |
| 43 | 23.6660 | 21.4645 | -9.30 percent | row 93 |
| 44 | 26.1110 | 22.5277 | -13.72 percent | row 94 |
| **mean** | **24.6497** | **21.6290** | **-12.25 percent** | |

MRound's worst draw beats the reference's best by 4.81 percent. Size is +4.27
percent. The mean of the per seed ratios is 12.19 percent. This table replaced
a single seed on 2026-09-27, row 36: 23.9091 against 21.4767, a margin of
10.17 percent, with the reference on the Linux CPU under 0.14.2 and MRound on
an older tree. The reference moved 1.10 percent between the two seed 42 arms
and MRound 2.71 percent between its two trees; row 36 stays in the ledger as
the comparison and is not pooled with this table.

**Qwen2.5-3B-Instruct**, original 8.5719, three seeds, the reference as in the
table above (auto-round 0.15.0 on the integrated GPU, bfloat16 under
autocast, uncompiled), MRound on one tree:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 20.1332 | 17.9583 | -10.80 percent | row 124 |
| 43 | 19.8525 | 16.8479 | -15.13 percent | row 125 |
| 44 | 19.6877 | 16.8030 | -14.65 percent | row 126 |
| **mean** | **19.8912** | **17.2031** | **-13.51 percent** | |

MRound's worst draw beats the reference's best by 8.78 percent. Size is +5.37
percent. The mean of the per seed ratios is 13.53 percent; a 95 percent
Student interval on the three runs from 7.6 to 19.4 percent ahead, where the
same interval on the 1.5 billion table runs from 6.0 to 18.4. The reference's
three draws span 2.24 percent of their mean, against 9.92 at 1.5 billion and
24.35 at 0.5 billion, and MRound's 6.72, so this is the first table here in
which the reference's draws sit closer together than MRound's. The runs' own
logs, which are not ledger rows, show both sides finding the same thing at the
model's second block: rounded to the nearest code it starts three to four
orders of magnitude above the blocks beside it, on each side's own loss, and
tuning brings it down to their level, so 2 bit round-to-nearest fails there
for the model and not for one implementation.

**Against the reference's own SignRound v2 tuning, at 3 billion.** The same
three seeds with the reference's `enable_alg_ext` turned on and no other
setting changed, each pair of arms produced on one system in one environment,
and each arm scored against the MRound checkpoint its default twin was scored
against, so MRound's column is the same three checkpoints:

| seed | reference | MRound | MRound against it | the reference's default arm | ledger |
|---|---|---|---|---|---|
| 42 | 17.4454 | 17.9583 | +2.94 percent | 20.1332 | row 127 |
| 43 | 17.6121 | 16.8479 | -4.34 percent | 19.8525 | row 128 |
| 44 | 17.2059 | 16.8030 | -2.34 percent | 19.6877 | row 129 |
| **mean** | **17.4211** | **17.2031** | **-1.25 percent** | 19.8912 | |

Here the two implementations are level. MRound is ahead on two seeds and behind
on the third, 1.25 percent ahead on the mean (the mean of the per seed ratios
is the same), and the two ranges overlap almost entirely: MRound's worst draw
is 4.37 percent behind the reference's best and its best 4.59 percent ahead of
the reference's worst, and a 95 percent Student interval on the three runs from
10.6 percent ahead to 8.1 behind. This row is a tie, read as the 4 bit
Qwen2.5-0.5B-Instruct row is. With the option on the reference scores 13.35,
11.29 and 12.61 percent below its default arm of the same seed, 12.42 on the
mean, which closes 92 percent of the gap in mean perplexity, where on
Qwen2.5-0.5B-Instruct at 2 bits it closed 77: at this size nearly all of the
default table's margin sat between the reference's two tunings. The seed on
which MRound is behind is its own worst draw, 6.7 percent above its other two,
which agree to 0.27 percent, while the reference's three arms with the option
on span 2.33 percent of their mean. Size is +5.37 percent. Both tunings ran
uncompiled on that device, so the pair gives the option's cost without a
compiler's share in it: the block loop took 22,936 to 22,945 s with the option
on against 21,754 to 21,767 s without, 5.4 to 5.5 percent longer, and the
device pool peaked at 14.08 GB against 15.90.

One more model at the same scheme, one seed:

| model | original | reference | MRound | MRound against it | size | ledger |
|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | 17.5077 | 86.9820 | 56.8475 | -34.64 percent | +3.42 percent | row 380 |

The task suite does not bear this row out: it puts the reference 1.46 points
ahead on the mean (row 388; Zero shot tasks on SmolLM2-135M-Instruct, under
Mixed precision below). Until 2026-12-30 the row was row 35, MRound's checkpoint
of its earlier rate and earlier rounding against the same reference arm:
58.4582, 32.79 percent ahead, and level on the suite, 0.14 points ahead (row
323).

Note the absolute numbers. At 2 bits both implementations produce models far
worse than the original, and the interesting claim is the gap between them, not
that either result is good. At MRound's earlier rate, against the reference's
default tuning the margin narrowed as the model grew to 1.5 billion parameters,
32.79 percent at 135 million (row 35), 30.63 at 0.5 billion and 12.25 at 1.5
billion, and then stopped narrowing: it is 13.51 percent at 3 billion, inside
the range of the 1.5 billion table's per seed margins, the last three sizes on
three seeds each. MRound's penalty over the original is 51 to 65 percent of the
reference's at 0.5 billion, 77 to 84 percent at 1.5 billion and 73 to 81 percent
at 3 billion. Against the reference's own SignRound v2 tuning, the method MRound
implements, the margin was 9.25 percent at 0.5 billion and 1.25 at 3 billion,
where the two were level, and MRound's penalty is 81 to 92 percent of the
reference's at the smaller size and 92 to 106 at the larger: against that tuning
the lead shrank as the model grew, to nothing at 3 billion, on the two sizes
these tables measure. Most of each margin against the default tuning is the
difference between the reference's two tunings, 77 percent of the gap in mean
perplexity at 0.5 billion and 92 at 3 billion, and the curve against the default
says little about the two implementations; on torch 2.16.0 the 77 is 33 (Which
release of the reference, below). At the current rate (the table at the head of
this section and the row above) the margins against the default tuning are 34.64
percent at 135 million, on one seed, and 30.52, 17.21, 15.42 and 1.96 from 0.5
to 7 billion, and against the SignRound v2
tuning 9.10, 6.38, 3.43 and 2.05: the lead still shrinks with size against the
method MRound implements, and holds on every seed to 7 billion. The caveat on
every number in this document stands either way: they come from models of seven
billion parameters or fewer, the largest at 2 bits only.

## Uniform 8 and 3 bits

| width | original | reference | MRound | MRound against it | size | ledger |
|---|---|---|---|---|---|---|
| 8 bits | 14.3248 | 14.3261 | 14.3246 | -0.01 percent | +0.87 percent | row 243 |
| 3 bits, three seeds | 14.3248 | 18.6983 | 17.8438 | **-4.57 percent** | +2.18 percent | rows 244, 252 and 253 |

Qwen2.5-0.5B-Instruct, the reference's default tuning under auto-round 0.15.0 on
the Linux machine's integrated GPU, as at 4 bits from 1.5 billion parameters up:
seed 42 at 8 bits, and the means of seeds 42, 43 and 44 a side at 3. At 8 bits
there is nothing to choose: the reference lands 0.01 percent above the original,
MRound 0.001 percent below it, and round-to-nearest, below, 0.02 percent below
it. At 3 bits MRound is ahead by more than either side's own spread. On seed 42
alone it was 1.52 percent ahead, past the 1.17 percent the reference's own 4 bit
productions span at this size but with the reference's own spread at 3 bits
unmeasured, and at 4 bits on 1.5 billion a reading on one seed a side had just
turned over once both sides had three (Uniform 4 bits, above). So both sides ran
seeds 43 and 44 under a rule set before the runs: a win if MRound's mean over the
three seeds led the reference's by more than the larger of the two sides' own
spreads over them. It does:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 18.4077 | 18.1285 | -1.52 percent | row 244 |
| 43 | 18.5941 | 17.5679 | -5.52 percent | row 252 |
| 44 | 19.0930 | 17.8350 | -6.59 percent | row 253 |
| **mean** | **18.6983** | **17.8438** | **-4.57 percent** | |

MRound is 4.57 percent ahead on the means and ahead on every seed, past the
reference's own spread over the three seeds, 3.72 percent (MRound's spans 3.19),
and the ranges are apart: MRound's worst draw is better than the reference's
best. Seed 42 was again the reference's best draw and MRound's worst, as at 4
bits on 1.5 billion, so the one seed reading showed a third of the lead. On the
means the reference takes back 83.9 percent of round-to-nearest's loss over the
original and MRound 87.1 (85.0 and 86.0 on seed 42). MRound's seed 42 arm is the
tree of 2026-11-13 and its seeds 43 and 44 the tree of 2026-11-18, which differ
in the version string and in docstrings alone; its two new runs took 4,170 and
4,705 s, the reference's 4,993 and 4,991. It is one model: 3 bits has not been
set against the reference on another.

**Against round-to-nearest.** Both widths were set against round-to-nearest at
the same width, group size 64 and coverage, as the larger models at 4 bits are
above, every arm scored by the evaluator of the tables here (seed 42, the
tensors outside the block stack dense). The 4 bit checkpoint went through the
same comparison:

| width | original | round-to-nearest | MRound | MRound against it | its loss taken back | ledger |
|---|---|---|---|---|---|---|
| 8 bits | 14.3248 | 14.3224 | 14.3246 | +0.02 percent | none to take back | row 237 |
| 4 bits | 14.3248 | 17.0562 | 15.0260 | -11.90 percent | 74.3 percent | row 234 |
| 3 bits | 14.3248 | 41.5136 | 18.1285 | -56.33 percent | 86.0 percent | row 238 |

Each pair of checkpoints holds the same bytes. At 8 bits there is nothing to
take back: round-to-nearest lands 0.02 percent below the original and MRound
0.001 percent below it, and the 0.0022 between them says nothing about either;
learned rounding moved the weights little and changed nothing measurable, after
an hour's work (4,554 s) where round-to-nearest took 8 s. At 3 bits
round-to-nearest loses 190 percent of the original's perplexity and MRound 26.6,
taking back 86.0 percent of the loss, more than at 4 bits: the narrower the
width, the more there is to take back. Both MRound checkpoints started from
searched scales, so each gap holds the scale search as well as the tuning.

**Zero shot tasks.** The same checkpoints through the twelve task suite (rows
239 and 240, scored on the Apple GPU as described above, with round-to-nearest
in the reference's place), accuracy in percent, the last column taken before
rounding:

| task | original | round-to-nearest, 8 bits | MRound, 8 bits | round-to-nearest, 3 bits | MRound, 3 bits | MRound against it, 3 bits |
|---|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 48.52 | 48.54 | 39.92 | 45.42 | +5.50 points |
| LAMBADA | 50.09 | 50.11 | 50.07 | 19.10 | 41.67 | +22.57 |
| ARC Easy | 65.57 | 65.45 | 65.82 | 49.33 | 62.58 | +13.26 |
| MMLU | 45.84 | 45.88 | 45.79 | 32.40 | 40.10 | +7.70 |
| RTE | 61.37 | 61.37 | 62.45 | 48.38 | 54.51 | +6.14 |
| PIQA | 70.40 | 70.84 | 70.24 | 64.04 | 68.88 | +4.84 |
| BoolQ | 67.89 | 67.77 | 67.71 | 61.59 | 65.63 | +4.04 |
| TruthfulQA MC1 | 26.81 | 27.17 | 27.05 | 23.75 | 27.05 | +3.30 |
| HellaSwag | 40.59 | 40.51 | 40.60 | 34.23 | 37.00 | +2.78 |
| ARC Challenge | 30.80 | 30.80 | 30.63 | 26.11 | 28.33 | +2.22 |
| Winogrande | 55.80 | 56.20 | 56.59 | 54.14 | 55.33 | +1.18 |
| OpenBookQA | 24.00 | 24.20 | 23.60 | 21.00 | 21.00 | 0.00 |
| TruthfulQA MC2 | 41.82 | 41.94 | 41.89 | 44.98 | 42.97 | -2.02 |

At 8 bits the suite agrees with the perplexity: there is nothing to take back.
Both quantized checkpoints sit a tenth of a point above the original on the
mean, MRound 0.02 points above round-to-nearest, and no task moves between them
by more than 0.56 of MRound's own standard error. At 3 bits MRound is 5.50
points ahead, taking back 64.7 percent of round-to-nearest's loss on the mean,
where the perplexity says 86.0: it is ahead on ten tasks, eight of them by more
than two of its standard errors, level on OpenBookQA, and behind on TruthfulQA
MC2 by 1.4 of them, the one task on which round-to-nearest scores above the
original itself. LAMBADA, which scores the prediction of a passage's last word,
moves most: round-to-nearest loses 31.0 of the original's 50.1 points and MRound
8.4, and on LAMBADA's own perplexity round-to-nearest scores 128.99 against the
original's 11.73 and MRound's 19.54. The suite was run twice, a day apart, and
the second run (rows 241 and 242) gave every figure of the first to the last
digit.

**Against the reference on the tasks.** The suite on rows 243 and 244 (rows 248
and 249), seed 42 alone, scores the reference's checkpoints beside the same
original and MRound arms, which repeat rows 239 and 240 to the last digit;
accuracy in percent, MRound's differences taken before rounding:

| task | reference, 8 bits | MRound against it, 8 bits | reference, 3 bits | MRound against it, 3 bits |
|---|---|---|---|---|
| mean of the twelve | 48.32 | +0.22 points | 44.70 | +0.72 points |
| BoolQ | 68.01 | -0.31 | 56.97 | +8.65 |
| MMLU | 45.74 | +0.05 | 37.30 | +2.81 |
| LAMBADA | 50.18 | -0.12 | 39.61 | +2.06 |
| PIQA | 70.40 | -0.16 | 67.25 | +1.63 |
| ARC Challenge | 30.80 | -0.17 | 27.56 | +0.77 |
| ARC Easy | 65.45 | +0.38 | 62.25 | +0.34 |
| Winogrande | 56.12 | +0.47 | 55.25 | +0.08 |
| HellaSwag | 40.62 | -0.02 | 36.98 | +0.02 |
| OpenBookQA | 23.80 | -0.20 | 22.40 | -1.40 |
| TruthfulQA MC2 | 41.81 | +0.07 | 44.39 | -1.43 |
| TruthfulQA MC1 | 26.93 | +0.12 | 28.64 | -1.59 |
| RTE | 59.93 | +2.53 | 57.76 | -3.25 |

At 8 bits a tie: MRound is 0.22 points ahead on the mean, six tasks each way,
none by more than 0.87 of MRound's standard error. At 3 bits MRound is 0.72
points ahead on the mean, 45.42 against 44.70, and takes back 64.7 percent of
round-to-nearest's loss on it where the reference takes back 56.2. It is ahead
on eight tasks, three of them by more than two standard errors (BoolQ by 8.65
points, MMLU by 2.81 and LAMBADA by 2.06), and behind on four, none by more than
1.1 standard errors, two of them the TruthfulQA tasks, on which the reference,
like round-to-nearest, scores above the original. On LAMBADA's own perplexity
the reference scores 20.84 at 3 bits against MRound's 19.54.

**The 3 bit seeds on the tasks.** Seeds 43 and 44 of the 3 bit table (rows 328
and 329, of rows 252 and 253) beside seed 42's row 249, in the form of the 2 bit
tables:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 44.63 | 45.58 | +0.95 points | +0.69 to +1.44 |
| BoolQ | 67.89 | 58.84 | 66.00 | +7.17 | +3.55 to +9.30 |
| MMLU | 45.84 | 37.99 | 39.66 | +1.67 | +0.85 to +2.81 |
| ARC Easy | 65.57 | 61.67 | 63.09 | +1.42 | +0.34 to +2.36 |
| Winogrande | 55.80 | 54.91 | 56.25 | +1.34 | +0.08 to +2.37 |
| PIQA | 70.40 | 67.70 | 68.70 | +1.00 | +0.44 to +1.63 |
| RTE | 61.37 | 55.48 | 56.32 | +0.84 | -3.25 to +5.42 |
| LAMBADA | 50.09 | 41.03 | 41.22 | +0.19 | -0.99 to +2.06 |
| HellaSwag | 40.59 | 37.02 | 37.11 | +0.09 | -0.02 to +0.27 |
| TruthfulQA MC2 | 41.82 | 43.40 | 43.19 | -0.21 | -1.43 to +0.56 |
| TruthfulQA MC1 | 26.81 | 27.46 | 27.13 | -0.33 | -1.59 to +0.61 |
| ARC Challenge | 30.80 | 27.79 | 27.22 | -0.57 | -1.79 to +0.77 |
| OpenBookQA | 24.00 | 22.27 | 21.07 | -1.20 | -3.00 to +0.80 |

The suite shows the perplexity's win. MRound is ahead on every seed, by 0.72,
0.69 and 1.44 points (45.42, 45.19 and 46.13 against 44.70, 44.50 and 44.69),
the ranges apart, its worst draw 0.49 points above the reference's best, and it
leads on eight, ten and seven of the twelve tasks, with one even on seed 44,
while no task favors the reference at every seed. Read by the perplexity table's
rule, a lead on the means larger than the larger of the two sides' own spreads
over the three seeds, it is a win here too, if only just: 0.95 points against
MRound's spread of 0.94 (the reference's is 0.20). On the means MRound loses
2.84 points of the original's 48.42 and the reference 3.79, so MRound's loss is
three quarters of the reference's. BoolQ moves most, 7.17 points on the mean,
MRound's three arms at 65.63 to 66.64 and the reference's at 56.45 to 63.09 (the
original 67.89); `acc_norm` favors MRound at every seed, by 0.20 to 0.46 points,
and LAMBADA's own perplexity is split, MRound's on seed 42 (19.54 against 20.84)
and the reference's on seeds 43 and 44 (20.25 and 18.45 against 20.51 and
19.45).

## Mixed precision at an average of 2.5 bits

Per layer widths chosen from {2, 3, 4} under an exact size budget, group size 64,
with the tensors outside the block stack protected at 3 bits. Both sides receive
the same sensitivity scoring budget. Three seeds each, on two architectures:

**Qwen2.5-0.5B-Instruct**, original 14.3248:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 28.4685 | 23.4063 | -17.78 percent | row 216 |
| 43 | 28.3806 | 21.6517 | -23.71 percent | row 220 |
| 44 | 27.7606 | 22.6273 | -18.49 percent | row 224 |
| **mean** | **28.2033** | **22.5618** | **-20.00 percent** | |

**SmolLM2-135M-Instruct**, original 17.5077:

| seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|
| 42 | 51.3966 | 31.2683 | -39.16 percent | row 49 |
| 43 | 52.3740 | 29.8179 | -43.07 percent | row 50 |
| 44 | 52.3194 | 30.0735 | -42.52 percent | row 51 |
| **mean** | **52.0300** | **30.3866** | **-41.60 percent** | |

On both models the worst MRound draw beats the best reference draw: by 15.69
percent on Qwen and 39.16 on SmolLM2. Size is +2.39 and +3.07 percent.

**Against the reference's own SignRound v2 tuning.** The three
Qwen2.5-0.5B-Instruct seeds again with the reference's `enable_alg_ext` turned
on and no other setting changed (auto-round 0.15.0, the same recipe and
scoring budget, the same machine's CPU in float32; that machine's operating
system release did change in between, as at 2 bits, where that moved neither
tuning's checkpoint), each arm scored against
the MRound checkpoint the table above scored its default arm against, so
MRound's column is the same three checkpoints:

| seed | reference | MRound | MRound against it | the reference's default arm | ledger |
|---|---|---|---|---|---|
| 42 | 26.3575 | 23.4063 | -11.20 percent | 28.4685 | row 215 |
| 43 | 25.1924 | 21.6517 | -14.05 percent | 28.3806 | row 219 |
| 44 | 25.4831 | 22.6273 | -11.21 percent | 27.7606 | row 223 |
| **mean** | **25.6777** | **22.5618** | **-12.13 percent** | 28.2033 | |

MRound is ahead on every seed, and here the two ranges stay apart: its worst
draw beats the reference's best by 7.09 percent, 1.79 points of perplexity where
the default arms left 4.35. The mean of the per seed ratios is 12.15 percent and
they run from 11.20 to 14.05; a 95 percent Student interval
on those three points, quoted as at 2 bits to show how little three points
constrain, runs from 16.2 percent ahead to 8.1 ahead. So this table supports
the statement the first one supports, on a smaller margin. With the option on
the reference scores 7.42, 11.23 and 8.20 percent below its default arm of the
same seed, 8.95 percent on the mean, which closes 45 percent of the gap in mean
perplexity (41.7 to 47.4 percent seed by seed) where at 2 bits it closed
77: at this scheme less than half of the margin sat between the reference's
two tunings. Each of those is one draw against another, and at this scheme a
default arm has moved by 2.8 to 3.6 percent under a change of device or of
release alone (rows 84 and 87 against 45, rows 45 and 46 against 41 and 42); the
three arms with the option on, 25.19 to 26.36, sit a point below every default
arm the ledger holds at this recipe, 27.36 to 29.24. The reference's allocation
is no part of the difference: all six of its checkpoints, with the option and
without, give every layer the same width, 58 at 2 bits and 110 at 3. Size is
the same +2.39 percent. With the option on the reference's three draws span
4.54 percent of their mean against 2.51 for the default arms, so here too
three draws do not show the option steadying it.

The option together with the reference's stronger recipe has a table of its own
below (The reference at its stronger recipe): with both sides at that recipe
MRound is 7.21 percent ahead on the means, on every seed, the ranges apart.
These arms too were produced after the Linux machine's operating system changed
release (rows 215, 219 and 223 record Ubuntu 26.04.1, rows 216, 220 and 224
Ubuntu 24.04, the package inventory being the same one). The 2 bit control, both
tunings of one seed produced again on one system and each the same checkpoint to
the bit, is taken to hold here as well, the block loop being the same code and
the allocation the same in all six exports, so the two reference columns are
read as differing in the option alone, which no mixed arm produced twice has
shown; the head to head in each row does not depend on it. The reference's times
are stated for the record: 20,123 to 20,125 s with the option on against 17,417
to 22,004 s without, the longest of those holding a 70 minute scheme search that
the others read from cache, and block loops 13.0 to 15.6 percent longer with the
option on, read across the change of system, where at 2 bits that reading gave
15 to 17 percent and one system 13.2. SmolLM2-135M-Instruct's table has no such
arms.

**Qwen2.5-3B-Instruct, against both of the reference's tunings**, original
8.5719. The reference's six arms ran on the Linux machine's integrated GPU in
bfloat16 autocast under auto-round 0.15.0, three with `enable_alg_ext` and three
without, each with the reference's own allocator, AutoScheme, which gave all six
one allocation, layer for layer: 135 layers at 2 bits, 31 at 3 and 86 at 4.
MRound with its own allocation as it planned it until the change below, with the
widest width's gradients (rows 181 to 186):

| seed | reference, default | reference, SignRound v2 | MRound | against the default | against SignRound v2 | ledger |
|---|---|---|---|---|---|---|
| 42 | 12.1190 | 11.4254 | 12.1590 | +0.33 percent | +6.42 percent | rows 182, 181 |
| 43 | 11.8836 | 11.3671 | 11.2585 | -5.26 percent | -0.96 percent | rows 184, 183 |
| 44 | 11.9185 | 11.4064 | 11.9642 | +0.38 percent | +4.89 percent | rows 186, 185 |
| **mean** | **11.9737** | **11.3996** | **11.7939** | **-1.50 percent** | **+3.46 percent** | |

This was the one table where MRound missed the bar: 3.46 percent behind the
reference's own SignRound v2 tuning on the mean and on two seeds of three, and
level with its default, ahead on the mean and behind on two seeds of three,
where at uniform 2 bits on the same model and seeds it is 3.43 percent ahead of
that tuning on every seed. The gap was MRound's allocation, not its tuning.
Tuned at the reference's own allocation, read back out of each arm's export,
which MRound's checkpoints then hold in all 252 layers, and with everything else
as above (rows 195 to 200):

| seed | reference, default | reference, SignRound v2 | MRound at the reference's allocation | against the default | against SignRound v2 | ledger |
|---|---|---|---|---|---|---|
| 42 | 12.1190 | 11.4254 | 11.4829 | -5.25 percent | +0.50 percent | rows 196, 195 |
| 43 | 11.8836 | 11.3671 | 11.2437 | -5.39 percent | -1.09 percent | rows 198, 197 |
| 44 | 11.9185 | 11.4064 | 11.2144 | -5.91 percent | -1.68 percent | rows 200, 199 |
| **mean** | **11.9737** | **11.3996** | **11.3137** | **-5.51 percent** | **-0.75 percent** | |

MRound is then ahead of the SignRound v2 tuning on the mean and on two seeds of
three, the ranges overlapping, and ahead of the default on every seed with the
ranges apart, its worst draw 3.37 percent below the default's best. The
reference's allocation is worth 4.07 percent to MRound on the mean, and it
steadies it: the three draws span 2.37 percent of their mean, where those of
MRound's own allocation span 7.64. The two allocations spend one budget at
opposite ends of the stack. The second block holds 3.41 bits a weight in the
reference's and 2.14 to 2.19 in MRound's, blocks 8 to 22 hold 2.12 against 2.67
to 2.79, and blocks 23 to 35 hold 2.94 against 2.31 to 2.43. At the second
block, where the reference keeps two of the three MLP projections at 4 bits and
MRound gives them 2, MRound's error on the original model's input is six times
the reference's at its own allocation and level with it at the reference's (a
block probe on four windows at seed 42, which is not a ledger row). One other
departure of MRound's was tested and ruled out: tuned with the outlier
suppressed loss in every block that holds a layer below 4 bits, as the
reference's SignRound v2 is, MRound scored 0.43 to 2.23 percent worse on every
seed (rows 187 to 192). Size is +4.61 percent against the reference packed at
its widths, at either allocation. What MRound's allocator got wrong at this size
was the gradient its scores were taken from.

**MRound's own allocation, scored as the reference scores: MRound as it ships.**
Until this table MRound's allocator scored each layer with a gradient taken once
per batch at the widest width and reused for the narrower ones, a divergence
from the reference chosen on one small model at a quicker recipe
(DOCUMENTATION.md, 1.5 What v2 adds); the reference takes the gradient at each
width's own quantized point, `quantize`'s `sensitivity_gradients="own_width"`,
which MRound's default now takes at this size (below). With that one change from
the first table (rows 201 to 206):

| seed | reference, default | reference, SignRound v2 | MRound, `own_width` | against the default | against SignRound v2 | ledger |
|---|---|---|---|---|---|---|
| 42 | 12.1190 | 11.4254 | 11.4003 | -5.93 percent | -0.22 percent | rows 202, 201 |
| 43 | 11.8836 | 11.3671 | 11.0107 | -7.35 percent | -3.14 percent | rows 204, 203 |
| 44 | 11.9185 | 11.4064 | 11.0985 | -6.88 percent | -2.70 percent | rows 206, 205 |
| **mean** | **11.9737** | **11.3996** | **11.1699** | **-6.71 percent** | **-2.02 percent** | |

MRound is then ahead of both tunings on every seed, its worst draw 0.29 percent
above the SignRound v2 tuning's best and 4.07 percent below the default's best,
and it is 1.27 percent better on the mean than tuned at the reference's own
allocation, better on every seed. Its plan is one plan at all three seeds, 128
layers at 2 bits, 52 at 3 and 72 at 4, agreeing with AutoScheme's on 226 of 252
layers, where the default gradients gave each seed a plan of its own, agreeing
on 135 to 146. It spends the budget where AutoScheme does, 3.01 bits a weight at
the second block, 2.18 in blocks 8 to 22 and 2.89 in blocks 23 to 35, and at the
second block its error on the original model's input is level with the
reference's (the block probe at seed 42). The three draws span 3.49 percent of
their mean. Size is +4.61 percent, as at either other allocation. This table is
what MRound produces at 3B as it ships, and the first is what it produced before
the change, which the next paragraph says is made by size.

**Which gradients MRound scores with, by size.** The widest width's gradients
were chosen on a 135 million parameter model, at a quicker recipe and one seed,
so before the default changed both sources were run on the two smaller models
above, three seeds each on one tree, every checkpoint scored against the
reference arms of those tables (rows 207 to 224):

| model | `own_width` | widest | `own_width` against widest | per seed | ledger |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | 35.8926 | 30.3866 | +18.12 percent | +16.50 to +20.91 | rows 207 to 212 |
| Qwen2.5-0.5B-Instruct | 25.0236 | 22.5618 | +10.91 percent | +7.71 to +12.71 | rows 213 to 224 |

There the widest gradients are better on every seed, where on
Qwen2.5-3B-Instruct `own_width` is 5.29 percent better on the mean and on every
seed (11.1699 against 11.7939). So MRound's default takes them by size: a
gradient at each width's own quantized point from 2.5 billion weights in the
scored layers up, which Qwen2.5-3B-Instruct's 2.77 billion are, and at the
widest width below, which keeps both tables above as MRound produces them
(DOCUMENTATION.md, 1.5). The rule is measured at its two ends and not between
them: no model between the 0.36 billion scored weights of Qwen2.5-0.5B-Instruct
and those 2.77 billion has been run both ways, and Qwen2.5-7B-Instruct, which
the rule gives its own width's gradients, has no mixed table. With either source
MRound leads the reference's default arms on every seed of both models; on
Qwen2.5-0.5B-Instruct `own_width` leads the arms with the option on by 2.55
percent on the mean, behind on seed 44 by 0.08, where the widest gradients lead
them by 12.13 on every seed.

The widest runs are the two tables at the head of this section.
On SmolLM2-135M-Instruct they reproduce rows 49 to 51 exactly. On
Qwen2.5-0.5B-Instruct they replaced, on 2026-12-30, the checkpoints of September
that the table held until then: rows 43, 45 and 46, at 22.9964, 21.6389 and
22.4770, 20.68 percent ahead of the reference's default arms on the mean and
12.88 of the arms with the option on (rows 108 to 110). The current tree's runs
score 1.78, 0.06 and 0.67 percent above those, 0.85 on the mean, with
allocations of the same counts at every seed, and MRound's worst draw is ahead
of the reference's best in both forms of both tables.

**Why they differ: one float32 value.** Until 2026-09-17 MRound's rounding on
MLX took 0.5 plus one unit in the last place down to 0 where it belongs at 1,
and the checkpoints of rows 43, 45 and 46 were tuned with it, the ones on
SmolLM2-135M-Instruct after it. Put back for one run on the current tree, that
one construction writes row 43's checkpoint to the byte, 0 of 357,826,560
weights different, so nothing else between the two trees moved it. It moves a
draw and not a level: these three seeds score a little worse with the rounding
right, while 4 bits on this model (15.0260 against 15.0807) and 2 bits on
Qwen2.5-1.5B-Instruct (20.8947 against 21.4767) scored better in the later of
the two checkpoints made on either side of that date. SmolLM2-135M-Instruct's 2
bit row was tuned again on the current tree for the same reason (row 380 in
place of row 35). One table of this document still holds checkpoints tuned with
that rounding, the earlier rate's 2 bit table on
Qwen2.5-0.5B-Instruct, which stays as the record it is.

**Zero shot tasks** on the first Qwen2.5-0.5B-Instruct table's three pairs of
checkpoints, the reference at its default tuning (rows 381, 383 and 385, scored
on the Apple GPU as described above), in the form of the 2 bit one:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 41.83 | 42.73 | +0.91 points | -0.05 to +2.26 |
| LAMBADA | 50.09 | 33.12 | 38.42 | +5.30 | +2.95 to +7.49 |
| BoolQ | 67.89 | 59.22 | 62.99 | +3.77 | -1.10 to +12.29 |
| MMLU | 45.84 | 28.48 | 30.82 | +2.34 | -8.41 to +9.83 |
| ARC Easy | 65.57 | 55.68 | 58.00 | +2.31 | +0.80 to +3.16 |
| PIQA | 70.40 | 64.51 | 66.18 | +1.67 | +1.25 to +2.07 |
| TruthfulQA MC2 | 41.82 | 42.98 | 44.22 | +1.24 | +0.26 to +3.09 |
| Winogrande | 55.80 | 53.75 | 54.49 | +0.74 | -0.16 to +1.82 |
| HellaSwag | 40.59 | 34.14 | 34.56 | +0.42 | +0.35 to +0.56 |
| TruthfulQA MC1 | 26.81 | 27.09 | 27.42 | +0.33 | -0.24 to +0.98 |
| ARC Challenge | 30.80 | 25.51 | 24.57 | -0.94 | -1.28 to -0.60 |
| OpenBookQA | 24.00 | 20.87 | 19.13 | -1.73 | -3.60 to +1.20 |
| RTE | 61.37 | 56.56 | 51.99 | -4.57 | -9.75 to +1.08 |

At mixed 2.5 the suite is equivocal. The perplexity margin of 20.00 percent,
with the two sides' ranges 4.35 points of perplexity apart, becomes 0.91
points of mean accuracy, and not on every seed: the means are 41.46, 41.20 and
42.81 for the reference against 41.97, 43.46 and 42.76 for MRound, so the ranges
overlap and MRound is behind on seed 44, by 0.05; it leads on eight, ten and
seven of the twelve tasks. What decides the sign is three tasks whose spread
across seeds within one implementation is larger than any difference between
the two: the reference's MMLU runs from 24.15 to 34.17 percent, its BoolQ from
51.68 to 63.15 and its RTE from 52.71 to 62.45, and MRound's MMLU from 25.76 to
33.98 and its RTE from 49.46 to 53.79, where every other task spreads by 3.2
points or less on either side. On those three a score says more about which
checkpoint a seed happened to produce than about which implementation produced
it, and they turn the 2 bit table's pattern around: there the reference's
perplexities spanned 24 percent of their mean and its task means 0.30 points,
here 2.5 percent and 1.61 points, 1.09 of them from those three tasks. The tasks
steady enough to read favor MRound at every seed on LAMBADA (by 2.95 to 7.49
points), ARC Easy, PIQA, HellaSwag and TruthfulQA MC2, and the reference at
every seed on ARC Challenge (by 0.60 to 1.28). The mean of the nine without the
three swinging tasks puts MRound ahead at every seed, by 0.81, 1.79 and 0.51
points, but that rule was chosen after seeing the reference's scores and
MRound's earlier ones, so the twelve
task mean stays the headline. `acc_norm` over its five tasks favors MRound at
every seed (44.69, 44.53 and 44.09 against 42.81, 43.00 and 43.74; 50.12 for the
original), and so does LAMBADA's own perplexity, 23.75 to 29.16 for MRound
against 37.00 to 46.31 (11.73 for the original). Until 2026-12-30 this table
held September's checkpoints (rows 101 to 103, of rows 43, 45 and 46), 0.69
points ahead on the mean, by 0.72 and 1.82 on seeds 42 and 43 and behind by 0.46
on seed 44. SmolLM2-135M-Instruct's table went through the suite with that
model's other two (below).

**Zero shot tasks against the reference's own SignRound v2 tuning**, on the
three pairs of the table with the option on (rows 382, 384 and 386), in the same
form:

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 42.42 | 42.73 | +0.32 points | +0.07 to +0.81 |
| LAMBADA | 50.09 | 35.99 | 38.42 | +2.43 | +1.77 to +3.01 |
| TruthfulQA MC2 | 41.82 | 42.44 | 44.22 | +1.78 | +0.21 to +3.23 |
| ARC Easy | 65.57 | 56.59 | 58.00 | +1.40 | +0.34 to +1.98 |
| PIQA | 70.40 | 65.40 | 66.18 | +0.78 | +0.49 to +1.20 |
| BoolQ | 67.89 | 62.32 | 62.99 | +0.66 | -0.09 to +1.62 |
| HellaSwag | 40.59 | 34.30 | 34.56 | +0.26 | -0.14 to +0.59 |
| TruthfulQA MC1 | 26.81 | 27.25 | 27.42 | +0.16 | -0.73 to +1.59 |
| Winogrande | 55.80 | 54.72 | 54.49 | -0.24 | -1.26 to +0.87 |
| ARC Challenge | 30.80 | 24.86 | 24.57 | -0.28 | -0.51 to +0.09 |
| RTE | 61.37 | 52.47 | 51.99 | -0.48 | -2.53 to +1.08 |
| MMLU | 45.84 | 32.10 | 30.82 | -1.28 | -6.06 to +1.43 |
| OpenBookQA | 24.00 | 20.53 | 19.13 | -1.40 | -2.00 to -0.60 |

Here the suite's lead is 0.32 points where the default arms gave 0.91. It is
there on every seed, by 0.07, 0.81 and 0.07 (41.97, 43.46 and 42.76 against
41.90, 42.65 and 42.69), with the ranges overlapping, and MRound leads on eight,
eight and six of the twelve tasks, one of seed 44's being level. The option
closed 65 percent of the suite's lead at this scheme, where it closed 45 percent
of the gap in mean perplexity. It also
steadies the reference on the three tasks that decided the sign against the
default arms: with it on, the reference's MMLU runs from 31.82 to 32.55
percent, its BoolQ from 62.14 to 62.48, about its share of yes answers, and its
RTE from 51.99 to 52.71, at or two documents below its majority class share.
The swing left is MRound's own, on MMLU above all, 25.76 to 33.98, which on seed
42 alone moves the difference between the two means by 0.51 points against it.
LAMBADA favors MRound at every seed, by 1.77 to 3.01 points, and so do its
perplexity, 23.75 to 29.16 against 30.72 to 36.45, `acc_norm` (44.09 to 44.69
against 43.49 to 43.91), ARC Easy, PIQA and TruthfulQA MC2; OpenBookQA favors
the reference at every seed. With two of the three leads under a tenth of a
point, the reference at its own tuning comes close to matching MRound on the
twelve task mean at mixed 2.5, while MRound keeps the measures nearest to
perplexity. Until 2026-12-30 this table held September's checkpoints (rows 114
to 116), 0.10 points ahead on the mean and behind on seed 44 by 0.34.

**Zero shot tasks at 3 billion parameters**, on the table of MRound as it ships
(rows 346 to 351, of rows 201 to 206), each MRound checkpoint against both of
the reference's arms of its seed, in the form of the 2 bit tables:

| task | original | MRound | the reference's default | MRound against it | per seed | the reference's SignRound v2 | MRound against it | per seed |
|---|---|---|---|---|---|---|---|---|
| mean of the twelve | 62.77 | 56.75 | 54.99 | +1.76 points | +0.82 to +2.46 | 56.43 | +0.32 points | +0.22 to +0.45 |
| RTE | 81.95 | 75.57 | 70.52 | +5.05 | -8.66 to +13.72 | 77.26 | -1.68 | -6.14 to +5.05 |
| LAMBADA | 66.23 | 62.18 | 58.22 | +3.96 | +3.82 to +4.11 | 60.16 | +2.02 | +0.64 to +3.32 |
| ARC Challenge | 45.90 | 43.23 | 40.27 | +2.96 | +0.43 to +5.38 | 42.49 | +0.74 | -0.09 to +1.54 |
| MMLU | 65.47 | 50.87 | 48.23 | +2.63 | +1.39 to +4.95 | 49.74 | +1.13 | +0.28 to +2.65 |
| BoolQ | 80.12 | 72.50 | 69.99 | +2.51 | -2.60 to +5.17 | 68.12 | +4.37 | -0.58 to +6.97 |
| Winogrande | 69.22 | 64.90 | 62.83 | +2.08 | -0.79 to +3.95 | 63.69 | +1.21 | -2.21 to +3.39 |
| ARC Easy | 76.89 | 74.03 | 72.35 | +1.68 | +0.51 to +2.57 | 74.41 | -0.38 | -0.72 to -0.04 |
| HellaSwag | 56.38 | 48.73 | 47.35 | +1.38 | +1.27 to +1.48 | 47.96 | +0.77 | +0.38 to +1.29 |
| PIQA | 77.69 | 75.03 | 73.87 | +1.16 | +0.60 to +1.58 | 74.68 | +0.34 | +0.11 to +0.65 |
| TruthfulQA MC1 | 41.86 | 34.76 | 35.41 | -0.65 | -1.22 to -0.37 | 36.39 | -1.63 | -2.69 to +0.12 |
| TruthfulQA MC2 | 58.68 | 52.48 | 53.14 | -0.66 | -1.72 to +0.47 | 53.22 | -0.75 | -1.97 to +1.62 |
| OpenBookQA | 32.80 | 26.73 | 27.73 | -1.00 | -2.40 to +0.20 | 29.07 | -2.33 | -3.40 to -1.40 |

At this size the suite reads as the perplexity does. Against the default tuning
MRound is ahead on every seed, by 2.46, 0.82 and 2.00 points (57.30, 55.92 and
57.03 against 54.84, 55.10 and 55.03), the ranges apart, and it leads on ten,
nine and seven of the twelve tasks, at every seed on LAMBADA, HellaSwag, PIQA,
MMLU and both ARC tasks. Against the SignRound v2 tuning it is ahead on every
seed as well, by 0.28, 0.45 and 0.22 points (against 57.03, 55.46 and 56.81),
the ranges overlapping, and it leads on six, nine and six tasks, at every seed
on LAMBADA, HellaSwag, PIQA and MMLU, while the reference leads at every seed on
OpenBookQA and ARC Easy. The option closes 82 percent of the suite's lead, where
it closes 71 percent of the gap in mean perplexity. `acc_norm` favors MRound
against the default tuning at every seed (58.30 to 59.86 against 56.89 to 57.78)
and against the SignRound v2 tuning on two seeds of three (against 58.85, 58.85
and 59.28), and LAMBADA's own perplexity favors it against both at every seed
(5.55 to 5.61 against 6.71 to 6.87 and 5.83 to 6.56; the original 4.46). RTE
swings here too, by 18.1 points across MRound's three arms and 13.7 across the
SignRound v2 arms, where no task but BoolQ spreads by more than 3.5 in any
column. On the mean MRound loses 77 and 95 percent of what the two tunings lose
to the original.

**Zero shot tasks on SmolLM2-135M-Instruct**, its three tables at once, each
against the reference's default tuning: the 4 bit row (row 322, of row 54) and
the 2 bit one (row 388, of row 380), one seed a side,

| task | original | reference, 4 bits | MRound, 4 bits | MRound against it | reference, 2 bits | MRound, 2 bits | MRound against it |
|---|---|---|---|---|---|---|---|
| mean of the twelve | 39.89 | 40.60 | 39.92 | -0.68 points | 36.18 | 34.72 | -1.46 points |
| ARC Easy | 54.04 | 54.71 | 54.88 | +0.17 | 38.13 | 40.66 | +2.53 |
| RTE | 51.62 | 54.15 | 49.82 | -4.33 | 50.90 | 53.07 | +2.17 |
| PIQA | 66.76 | 64.31 | 65.72 | +1.41 | 57.18 | 58.32 | +1.14 |
| MMLU | 22.96 | 22.87 | 23.00 | +0.13 | 22.97 | 22.98 | +0.01 |
| OpenBookQA | 22.40 | 21.60 | 21.00 | -0.60 | 13.60 | 13.60 | 0.00 |
| LAMBADA | 39.65 | 41.57 | 41.12 | -0.45 | 10.01 | 9.96 | -0.06 |
| HellaSwag | 35.02 | 34.27 | 34.07 | -0.20 | 28.60 | 28.46 | -0.14 |
| ARC Challenge | 25.94 | 26.02 | 26.19 | +0.17 | 19.88 | 18.17 | -1.71 |
| Winogrande | 51.07 | 52.41 | 52.88 | +0.47 | 53.51 | 50.99 | -2.53 |
| TruthfulQA MC2 | 41.79 | 41.16 | 42.20 | +1.04 | 49.37 | 46.53 | -2.83 |
| TruthfulQA MC1 | 23.99 | 26.19 | 25.70 | -0.49 | 27.78 | 24.72 | -3.06 |
| BoolQ | 43.39 | 47.92 | 42.42 | -5.50 | 62.17 | 49.17 | -13.00 |

and the mixed 2.5 table's three pairs (rows 324 to 326, of rows 49 to 51):

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 39.89 | 37.24 | 37.36 | +0.12 points | -0.37 to +0.38 |
| ARC Easy | 54.04 | 43.08 | 48.26 | +5.18 | +2.53 to +7.74 |
| LAMBADA | 39.65 | 21.57 | 23.58 | +2.01 | +0.21 to +4.89 |
| PIQA | 66.76 | 59.85 | 61.82 | +1.98 | +1.80 to +2.12 |
| RTE | 51.62 | 51.50 | 53.19 | +1.68 | -1.08 to +6.14 |
| ARC Challenge | 25.94 | 21.13 | 22.16 | +1.02 | +0.68 to +1.45 |
| Winogrande | 51.07 | 51.75 | 52.49 | +0.74 | -0.47 to +1.66 |
| MMLU | 22.96 | 23.02 | 22.94 | -0.08 | -0.25 to +0.01 |
| HellaSwag | 35.02 | 30.68 | 30.57 | -0.11 | -0.41 to +0.37 |
| TruthfulQA MC1 | 23.99 | 26.85 | 25.70 | -1.14 | -2.45 to -0.37 |
| TruthfulQA MC2 | 41.79 | 45.61 | 44.13 | -1.48 | -2.23 to -0.45 |
| OpenBookQA | 22.40 | 18.40 | 16.73 | -1.67 | -1.80 to -1.60 |
| BoolQ | 43.39 | 53.47 | 46.81 | -6.66 | -17.80 to +1.68 |

On this model the suite and the perplexity part company. The perplexity margins
here, 14.59, 34.64 and 41.60 percent, are the largest of any model's in this
document at each of the three widths, against the release its tables face, and
the suite shows none of them: the reference is 0.68 points ahead at 4 bits and
1.46 ahead at 2, and MRound is 0.12 ahead at mixed 2.5, by 0.35 and 0.38 points
on seeds 42 and 43 and behind by 0.37 on seed 44, the ranges overlapping. MRound
leads on six tasks of twelve at 4 bits and on each seed at mixed 2.5, and on
four at 2 bits, with one level. The 2 bit figure is more than a tie: with the
two sides' sampling errors taken as independent, it is 2.6 standard errors of
the difference, 0.57 points, where the 4 bit one is 1.2.

The model is small enough that most of the suite cannot see it. Unquantized it
scores within three points of chance on MMLU, ARC Challenge and OpenBookQA, on
four choices (22.96, 25.94 and 22.40 percent), and on Winogrande and RTE, on two
(51.07 and 51.62), and on BoolQ it scores 43.39, below the 62.17 percent that
answering yes to every question scores, so a damaged checkpoint can gain there:
the reference's 2 bit arm scores exactly 62.17, 2,033 documents of 3,270. BoolQ
is most of the reference's lead in both one seed rows, 5.50 points at 4 bits and
13.00 at 2, which are 0.46 and 1.08 points of the mean, and it decides the one
seed of the mixed table on which MRound is behind, by 17.80 points there. It is
not all of it at 2 bits: the ten tasks other than BoolQ and RTE put MRound 0.17
points ahead at 4 bits and 0.66 behind at 2.

The measures nearest to perplexity follow it at mixed 2.5 and in part at 2 bits.
At mixed 2.5 LAMBADA's accuracy favors MRound at every seed, its perplexity by a
factor of 1.6 to 2.2 (91.50 to 125.76 against 188.26 to 200.52), and `acc_norm`
too (39.05 to 39.20 against 37.63 to 38.49). At 2 bits LAMBADA's perplexity
favors MRound by a factor of 1.7 (717.69 against 1,215.63; the original 25.50),
while its accuracy is level (9.96 against 10.01 percent) and `acc_norm` favors
the reference (35.10 against 35.38). At 4 bits they do not follow it: LAMBADA
favors the reference, 41.57 percent against 41.12 and a perplexity of 26.20
against 26.88, both arms above the original's 39.65 percent, while `acc_norm`
favors MRound, 43.57 against 43.25 (the
original 43.89). Why LAMBADA and wikitext2 disagree on that row has not been
looked into.

Until 2026-12-30 the 2 bit columns held MRound's checkpoint of its earlier rate
and rounding (row 323, of row 35), 0.14 points ahead on the mean at 36.32, with
15.18 percent on LAMBADA and a perplexity there of 402.93. The one that replaced
it scores 2.76 percent better on wikitext2 and 1.60 points worse on the suite,
one draw of each, which is how loosely the two measures are tied on this model
at this width.

One structural difference was reported here as one between the two allocators,
and it is one between their gradients. Given the same three candidate widths and
the same budget, the reference never allocated a single layer at the widest
option on either smaller model, spending the budget as a near binary choice
between 2 and 3 bits, while MRound with the widest gradients used all three.
Scored with the reference's gradients, MRound's allocator leaves the widest
option almost unused too, one layer at 4 bits at most, and agrees with the
reference's allocation on 183 to 187 of SmolLM2-135M-Instruct's 210 layers and
153 to 155 of Qwen2.5-0.5B-Instruct's 168, where with the widest gradients it
agrees on 160 to 164 and 91 to 94 (rows 207 to 224). At Qwen2.5-3B-Instruct
AutoScheme used all three widths, 86 layers at 4 bits, and MRound's allocator
given the reference's gradients agrees with it on 226 of 252 layers. With the
same gradients the two allocators nearly agree at every size measured; the plan
nearest the reference's is the better one at three billion parameters and the
worse one below.

## The reference at its stronger recipe

Every comparison above runs both sides at the reference's default recipe, 200
optimization steps over 128 calibration samples. The reference also ships a
stronger one, `auto-round-best`, 1,000 steps over 512 samples, and its
documentation pairs that recipe with `enable_alg_ext` (see The bar) for 2 bit
weights. The two together are the reference at its best at low widths, and they
are measured here on Qwen2.5-0.5B-Instruct at mixed 2.5 and at 2 bits, three
seeds each, with MRound at the same recipe (auto-round 0.15.0 on the Linux
machine's CPU in float32; original 14.3248):

| scheme | seed | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|---|
| mixed 2.5 | 42 | 23.6131 | 22.3231 | -5.46 percent | row 358 |
| | 43 | 24.4815 | 21.8879 | -10.59 percent | row 360 |
| | 44 | 23.9128 | 22.6026 | -5.48 percent | row 361 |
| | **mean** | 24.0025 | **22.2712** | **-7.21 percent** | |
| 2 bits | 42 | 37.5859 | 35.5005 | -5.55 percent | row 353 |
| | 43 | 37.6276 | 37.0661 | -1.49 percent | row 362 |
| | 44 | 34.3926 | 33.6753 | -2.09 percent | row 363 |
| | **mean** | 36.5354 | **35.4140** | **-3.07 percent** | |

MRound is ahead on every seed at both points, more firmly at one than at the
other. At mixed 2.5 the ranges stay apart: MRound's worst draw is 4.28 percent
below the reference's best, 1.01 points of perplexity. At 2 bits they overlap,
MRound's worst draw 7.77 percent above the reference's best, so that table
supports the paired statement, that MRound's checkpoint scored better on each of
three calibration draws, and not a separation. The means of the per seed ratios
are 7.18 and 3.04 percent, and a 95 percent Student interval on those three
points, quoted to show how little three points constrain, runs from 14.5 percent
ahead to 0.2 behind at mixed 2.5 and from 8.5 ahead to 2.4 behind at 2 bits. The
reference's three draws span 3.62 and 8.85 percent of their mean and MRound's
3.21 and 9.57. Size is +2.39 and +2.63 percent, as at the default recipe.

**What each of the two settings is worth**, one at a time and together, at seed
42:

| scheme | recipe | the option | reference | MRound | MRound against it | ledger |
|---|---|---|---|---|---|---|
| mixed 2.5 | 200 steps | off | 28.4685 | 23.4063 | -17.78 percent | row 216 |
| | 200 steps | on | 26.3575 | 23.4063 | -11.20 percent | row 215 |
| | 1,000 steps | off | 25.8199 | 22.3231 | -13.54 percent | rows 48, 359 |
| | 1,000 steps | on | 23.6131 | 22.3231 | -5.46 percent | rows 352, 358 |
| 2 bits | 200 steps | off | 57.0002 | 41.1546 | -27.80 percent | row 160 |
| | 200 steps | on | 47.7076 | 41.1546 | -13.74 percent | row 159 |
| | 1,000 steps | off | 44.8123 | 35.5005 | -20.78 percent | row 354 |
| | 1,000 steps | on | 37.5859 | 35.5005 | -5.55 percent | row 353 |

The reference gains from both, and from each about as much with the other on as
without it: the option alone takes 7.42 percent off its perplexity at mixed 2.5
and 16.30 at 2 bits, the recipe alone 9.30 and 21.38, and the two together 17.06
and 34.06, close to the 16.03 and 34.20 that the single figures multiply out to.
MRound runs its own SignRound v2 tuning in every row, so the recipe is the one
setting it has left to gain from, and at this seed it gains 4.63 percent at
mixed 2.5 and 13.74 at 2 bits. Over the three seeds, each side against its own
arms at the default recipe with the option on, the recipe lowers the reference's
mean by 6.52 percent at mixed 2.5 and MRound's by 1.29, and at 2 bits by 15.38
and 9.77 (rows 215, 219 and 223, and rows 159, 161 and
163), which is what narrows the margin from 12.13 percent to 7.21 at the one and
from 9.10 to 3.07 at the other. Read across recipes, which is a statement about
cost and not the bar, MRound at its default recipe is ahead of the reference's
best configuration at mixed 2.5, by 6.00 percent on the means and on every seed,
the first by 0.88 (22.5618 against 24.0025), and behind
it at 2 bits, by 7.43 percent (39.2499 against 36.5354). For the record, the
reference's six arms took 97,172 to 101,980 s on the Linux machine's CPU, the
longest holding a 69 minute scheme search that the others read from cache, and
MRound's 17,707 to 20,088 s on the Mac; two machines set no ratio.

**Zero shot tasks at that configuration**, on the pairs of checkpoints of the
first table, in the form of the tables above. At mixed 2.5 (rows 366, 368 and
369):

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 42.73 | 42.61 | -0.11 points | -1.01 to +0.43 |
| LAMBADA | 50.09 | 34.76 | 38.95 | +4.20 | +2.99 to +5.51 |
| ARC Easy | 65.57 | 57.04 | 59.47 | +2.43 | +1.85 to +3.03 |
| PIQA | 70.40 | 64.94 | 66.21 | +1.27 | 0.00 to +2.72 |
| Winogrande | 55.80 | 54.20 | 54.56 | +0.37 | -0.32 to +1.58 |
| TruthfulQA MC1 | 26.81 | 27.21 | 27.58 | +0.37 | -0.12 to +1.22 |
| HellaSwag | 40.59 | 34.53 | 34.76 | +0.23 | +0.10 to +0.47 |
| TruthfulQA MC2 | 41.82 | 42.71 | 42.75 | +0.04 | -0.89 to +0.61 |
| ARC Challenge | 30.80 | 25.26 | 24.91 | -0.34 | -1.79 to +2.30 |
| OpenBookQA | 24.00 | 20.87 | 20.20 | -0.67 | -2.20 to +1.60 |
| MMLU | 45.84 | 31.83 | 30.90 | -0.93 | -8.03 to +4.97 |
| RTE | 61.37 | 56.92 | 53.67 | -3.25 | -7.22 to +2.17 |
| BoolQ | 67.89 | 62.46 | 57.39 | -5.07 | -10.21 to +0.64 |

and at 2 bits (rows 356, 370 and 371):

| task | original | reference | MRound | MRound against it | per seed |
|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 39.16 | 39.27 | +0.11 points | +0.03 to +0.22 |
| LAMBADA | 50.09 | 23.77 | 26.20 | +2.43 | +0.95 to +4.25 |
| OpenBookQA | 24.00 | 17.47 | 18.47 | +1.00 | +0.60 to +1.40 |
| BoolQ | 67.89 | 61.15 | 61.92 | +0.76 | -0.43 to +1.56 |
| ARC Challenge | 30.80 | 22.18 | 22.72 | +0.54 | -0.43 to +1.79 |
| HellaSwag | 40.59 | 31.40 | 31.76 | +0.36 | +0.24 to +0.48 |
| PIQA | 70.40 | 61.59 | 61.79 | +0.20 | -0.71 to +1.90 |
| ARC Easy | 65.57 | 51.67 | 51.70 | +0.03 | -0.17 to +0.25 |
| TruthfulQA MC2 | 41.82 | 43.90 | 43.54 | -0.36 | -1.16 to +0.14 |
| MMLU | 45.84 | 23.44 | 23.01 | -0.43 | -1.33 to +0.04 |
| TruthfulQA MC1 | 26.81 | 27.42 | 26.72 | -0.69 | -2.20 to +0.86 |
| Winogrande | 55.80 | 52.07 | 50.96 | -1.10 | -1.97 to +0.16 |
| RTE | 61.37 | 53.91 | 52.47 | -1.44 | -3.25 to +0.36 |

The suite calls both a tie. At mixed 2.5 the means are 42.51, 42.56 and 42.77
for MRound against 43.51, 42.13 and 42.54, so it is behind on seed 42 by 1.01
points and ahead on the other two by 0.43 and 0.23, and it leads on five, nine
and seven of the twelve tasks. What puts the mean behind is the three tasks that
decided its sign at the default recipe, on which one side's own seeds differ by
more than the two sides do: MRound's BoolQ runs from 52.39 to 63.27 percent and
the reference's MMLU from 26.88 to 35.15, where no other task spreads by more
than 3.7 points on either side, and MRound's difference on MMLU goes from 8.03
points behind to 4.97 ahead, on BoolQ from 0.64 ahead to 10.21 behind and on RTE
from 7.22 behind to 2.17 ahead. The mean of the nine tasks without those three,
a rule taken from the default recipe's table (Mixed precision, above) before
these scores existed, puts MRound ahead on every seed, by 0.28, 1.44 and 0.91
points. The measures nearest to perplexity follow it: LAMBADA's accuracy favors
MRound at every seed, by 2.99 to 5.51 points, its perplexity does (24.42 to
27.01 against 30.47 to 35.81) and `acc_norm` does (44.67 to 44.75 against 43.20
to 44.57).

At 2 bits the means are 39.69, 38.64 and 39.48 against 39.61, 38.62 and 39.26:
MRound ahead on every seed, by less than a quarter of a point, on seven, eight
and six tasks. LAMBADA's accuracy favors it at every seed, by 0.95 to 4.25
points, and its perplexity does (71.24 to 79.96 against 94.70 to 124.96), while
`acc_norm` does on two seeds of three (40.16, 40.08 and 40.55 against 40.47,
39.80 and 39.68). So on the tasks the reference at its best matches MRound at
both points, as its SignRound v2 tuning came close to doing at the default
recipe (0.32 points behind at mixed 2.5 and 0.13 at 2 bits), while the
perplexity keeps MRound ahead at both. Against the default tuning at the same
recipe, one seed each, MRound leads
the suite by 0.35 points at mixed 2.5 and by 1.08 at 2 bits (rows 367 and 357,
of rows 359 and 354).

**On the tasks at the two recipes**, with the option off: the pair at the
stronger recipe (row 327, of row 48) beside
the pair at the default one (row 381, of row 216), accuracy in percent, the
differences taken before rounding:

| task | original | reference, 200 steps | MRound, 200 steps | MRound against it | reference, 1,000 steps | MRound, 1,000 steps | MRound against it |
|---|---|---|---|---|---|---|---|
| mean of the twelve | 48.42 | 41.46 | 41.97 | +0.51 points | 42.15 | 42.51 | +0.35 points |
| ARC Easy | 65.57 | 54.88 | 58.04 | +3.16 | 55.81 | 60.98 | +5.18 |
| LAMBADA | 50.09 | 32.02 | 37.49 | +5.47 | 34.15 | 38.17 | +4.02 |
| BoolQ | 67.89 | 51.68 | 63.98 | +12.29 | 59.33 | 63.27 | +3.94 |
| PIQA | 70.40 | 64.64 | 66.32 | +1.69 | 65.02 | 66.00 | +0.98 |
| Winogrande | 55.80 | 53.51 | 54.06 | +0.55 | 53.59 | 54.30 | +0.71 |
| TruthfulQA MC2 | 41.82 | 43.12 | 43.49 | +0.37 | 42.04 | 42.12 | +0.08 |
| TruthfulQA MC1 | 26.81 | 27.54 | 27.78 | +0.24 | 27.42 | 27.17 | -0.24 |
| HellaSwag | 40.59 | 34.21 | 34.57 | +0.37 | 34.95 | 34.65 | -0.30 |
| OpenBookQA | 24.00 | 22.00 | 18.40 | -3.60 | 20.40 | 19.20 | -1.20 |
| ARC Challenge | 30.80 | 25.26 | 24.32 | -0.94 | 26.62 | 25.09 | -1.54 |
| RTE | 61.37 | 54.51 | 49.46 | -5.05 | 54.15 | 51.99 | -2.17 |
| MMLU | 45.84 | 34.17 | 25.76 | -8.41 | 32.35 | 27.13 | -5.22 |

The suite moves as the perplexity does. The longer schedule raises the
reference's mean by 0.69 points and MRound's by 0.53, so MRound's lead narrows
from 0.51 points to 0.35, by a third, where the perplexity margin narrowed from
17.78 to 13.54 percent. MRound at its default recipe is 0.18 points behind the
reference at the stronger one (41.97 against 42.15), where the perplexity puts
it 9.35 percent ahead. MMLU favors the reference by 8.41 and 5.22 points at the
two recipes and BoolQ favors MRound by 12.29 and 3.94; at the
default recipe this seed's reference arm scores the highest MMLU of its three
seeds (Mixed precision, above). `acc_norm` and LAMBADA's own perplexity favor
MRound at both recipes (44.69 and 44.69 against 42.81 and 43.49; 29.16 and 27.01
against 44.84 and 35.66, the original 11.73).

## Which release of the reference

The reference's own version matters most at low widths, and at 4 bits it moves
the result by about as much as the 4 bit margin itself, which is worth knowing
before reading any of the above.

Every three seed table above faces auto-round 0.15.0, one release throughout:
the two mixed 2.5 tables since they were produced, the 2 bit table since
2026-09-26, when its seed 42 and seed 44 arms were reproduced under 0.15.0
(rows 88 and 89; seed 43 had been, row 33), and the two Qwen2.5-0.5B-Instruct
tables against the reference's own SignRound v2 tuning since they were produced
(rows 105 to 107, and 215, 219 and 223). The 4 bit SmolLM2 comparison was
rerun on 0.15.0 on the Linux machine's CPU, and the reference moved 0.12
percent from its August result under 0.14.2 on the Mac's CPU (rows 9 and 54,
both arms scored from the reference's dequantized export). The
Qwen2.5-1.5B-Instruct table faces 0.15.0 since 2026-09-27 (rows 92 to 94,
replacing row 36), the two Qwen2.5-3B-Instruct tables, one under each of the
reference's tunings, since they were produced (rows 124 to 129), and the 4 bit
Qwen2.5-0.5B row since 2026-09-28 (row 95,
replacing row 30), where the change of release and machine together moved the
reference by 0.94 percent. The single seed rows that still face 0.14.2 are the
2 bit SmolLM2 row (380, against row 35's reference arm) and the Apple GPU arms
(82, 83, 85 and 86), 0.14.2 being the release installed on the Mac.

**A later release, auto-round 0.16.0, writes the same checkpoints.** It was
published while the tables above were being completed. Seed 42's two 2 bit
reference arms, one under each of the reference's tunings, were produced again
under 0.16.0 on the machine and system of the controls of rows 117 and 118, in
an environment that differs from theirs in the release and in the version of
setuptools, and both came out the 0.15.0 checkpoints to the bit, all
357,826,560 weights, with the perplexities of rows 88 and 105 (rows 119 and
120, 2026-10-09). Read side by side, the two releases differ on the path these
comparisons take in nothing that computes a number at these settings: the scale
and rounding code, the optimizer and the calibration path are the same files.
So the tables here are tables of 0.16.0 as well at the point measured, and are
expected to be at the others, where no 0.16.0 arm has been run.

**Its patch release, auto-round 0.16.1, writes the same checkpoints as well.**
It was published on 2026-10-15 and read file by file against 0.16.0. On the path
these comparisons take, its one new option, a grid search for round-to-nearest,
is off by default and gated wherever it reaches; its other fixes concern the
GGUF export and mixture of experts models; and the rest is a pass of a linter
whose rewrites compute what the code computed before. Run side by side with
0.16.0 on SmolLM2-135M-Instruct at toy budgets, under both of the reference's
tunings, in bfloat16 and in float32, and at mixed 2.5, the two releases wrote
the same checkpoints, byte for byte, and the same scores in the reference's
scheme search. At the published recipe, row 88's and row 105's reference arms
produced again under 0.16.1 on the same machine came out the 0.16.0 checkpoints
to the bit, all 357,826,560 weights; scored against the MRound checkpoint of
rows 159 and 160, they repeat those rows to the last digit (rows 193 and 194,
2026-11-05), so the tables here are tables of 0.16.1 too at the point measured.

**The release after it, auto-round 0.17.0, tunes on another loss and cannot
write them.** It was published on 2026-11-26 and read against 0.16.1. Three of
its changes compute something else on the path these comparisons take. Its
block loss keeps the last position of each calibration sample, which 0.15.0,
0.16.0 and 0.16.1 multiplied out of the loss, so every reference arm in the
tables above tuned on a loss that left out one position in 2,048; MRound's
block loss has always kept every position, as 0.14.2's did and 0.17.0's does
again. Run side by side on SmolLM2-135M-Instruct at toy budgets in float32,
0.16.1 with that one line removed writes 0.17.0's checkpoint byte for byte
under the default tuning, so at those settings the last position is the whole
difference there. Under the reference's own SignRound v2 tuning, 0.17.0 also
compiles the block forward that the earlier releases ran eagerly. And its
scheme search gives q, k and v one width, and gate and up one width, in every
block: from the same per layer scores, at toy budgets, it put 102 layers at 2
bits where 0.16.1 put 95. The calibration samples, the learning rate rule and
the rounding code are unchanged.

How far this moves the reference at the published settings has been measured on
the 2 bit table's six arms, three seeds under each of the reference's tunings,
and on seed 42's mixed 2.5 arm. Each was produced again under 0.17.0
on the machine that made them, from the same calibration text, and scored
against the MRound checkpoint its 0.15.0 twin was scored against:

| scheme | the reference's tuning | seed | under 0.15.0 | under 0.17.0 | moved by | MRound | MRound against 0.17.0 | ledger |
|---|---|---|---|---|---|---|---|---|
| 2 bits | default | 42 | 57.0002 | 74.8621 | +31.34 percent | 41.1546 | -45.03 percent | rows 160, 364 |
| | | 43 | 49.3534 | 63.4638 | +28.59 percent | 37.3463 | -41.15 percent | rows 162, 376 |
| | | 44 | 63.1077 | 54.1520 | -14.19 percent | 39.2488 | -27.52 percent | rows 164, 377 |
| | | **mean** | 56.4871 | 64.1593 | +13.58 percent | **39.2499** | **-38.82 percent** | |
| | SignRound v2 | 42 | 47.7076 | 42.8506 | -10.18 percent | 41.1546 | -3.96 percent | rows 159, 365 |
| | | 43 | 40.2103 | 40.6345 | +1.05 percent | 37.3463 | -8.09 percent | rows 161, 378 |
| | | 44 | 41.6129 | 39.5014 | -5.07 percent | 39.2488 | -0.64 percent | rows 163, 379 |
| | | **mean** | 43.1769 | 40.9955 | -5.05 percent | **39.2499** | **-4.26 percent** | |
| mixed 2.5 | default | 42 | 28.4685 | 31.0726 | +9.15 percent | 23.4063 | -24.67 percent | rows 227, 372 |

MRound is ahead of every one of them. Against the default tuning at 2 bits it
leads by 38.82 percent on the means where it led 0.15.0's arms by 30.52, and the
ranges stand apart, MRound's worst seed 24.00 percent below the reference's
best. Against the SignRound v2 one it leads by 4.26 percent where it led by
9.10, and that lead is the thinner claim: seed 44's is 0.64 percent, the ranges
overlap, MRound's worst seed 4.19 percent above the reference's best, and a 95
percent Student interval on the three ratios runs from 13.5 percent ahead to 5.0
behind.

What the release does to the reference is a draw at each seed. Under the default
tuning two seeds came out 31.34 and 28.59 percent worse and the third 14.19
better, 13.58 percent worse on the means; under the SignRound v2 one two came
out 10.18 and 5.07 percent better and the third 1.05 worse, 5.05 percent better
on the means. With the option on, the reference's three seeds span 8.17 percent
of their mean, where 0.15.0's span 17.36, and with it off 32.28, where 0.15.0's
span 24.35. At mixed 2.5 the one arm is 9.15 percent worse, the highest
perplexity the reference has in the ledger on this model at that scheme. All
seven runs did what they were asked: every block tuned, and each export holds
the widths it claims. Read against 0.16.1's log of the same arm at seed 42,
block by block and on one scale, the default run at 2 bits
follows it for two blocks, parts from
it at the third and ends with losses 4.5 percent higher on average, where under
the SignRound v2 tuning the two logs stay within 2.2 percent of each other at
every block. The mixed arm has another plan as well as another loss: 0.17.0's
allocator gives the projections a runtime fuses, the query, key and value ones
and the gate and up ones, one width by default, which moved 24 of the 168 layers
and left 64 of them at 2 bits, where every arm of an earlier release here has
58.

On the task suite MRound is ahead of all seven arms on the mean of the twelve
(rows 373 to 375 and 389 to 392). Against the default ones at 2 bits it leads by
1.23, 2.18 and 1.74 points, 1.72 on the mean (38.67 against 36.95), the ranges
apart; against the SignRound v2 ones by 0.45, 0.42 and 0.11, 0.33 on the mean
(against 38.34), the ranges overlapping; and at mixed 2.5 by 0.87 (41.97 against
41.10). Against the 0.15.0 arms those leads are 1.70, 0.13 and 0.51. The suite
does not follow what the release did to the perplexity: the reference's default
arms at 2 bits, 31.34 and 28.59 percent worse and 14.19 better, moved by 0.13,
-0.33 and 0.13 points, and its SignRound v2 arms by -1.17, 0.80 and -0.20.

So what the 2 bit tables above claim on Qwen2.5-0.5B-Instruct holds against
0.17.0 as well, on the means and on every seed, by more against the default
tuning and by less against the SignRound v2 one. The other tables are of 0.15.0,
and of 0.16.0 and 0.16.1 at the points measured, and have not been measured
under 0.17.0.

**The version of torch moves it as much.** auto-round leaves torch to whoever
installs it, and every reference arm above whose torch is recorded ran on
2.13.0. The 2 bit table's six arms on Qwen2.5-0.5B-Instruct were made again on
2.16.0, the newest release since 2026-12-17, under auto-round 0.15.0, on the
machine that made them, from the same calibration text and with torch the one
thing moved that computes a number, and scored against the same MRound
checkpoints. Seed 42's default arm came first, made for its time, and its
perplexity is what asked for the other five. How they would be read was written
down before they ran: the tables stay on the torch they name, the three seeds go
beside them for both tunings, and what this document claims at 2 bits stays only
as far as both releases of torch bear it out.

| scheme | the reference's tuning | seed | on 2.13.0 | on 2.16.0 | moved by | MRound | MRound against 2.16.0 | ledger |
|---|---|---|---|---|---|---|---|---|
| 2 bits | default | 42 | 57.0002 | 48.5594 | -14.81 percent | 41.1546 | -15.25 percent | rows 160, 387 |
| | | 43 | 49.3534 | 48.6569 | -1.41 percent | 37.3463 | -23.25 percent | rows 162, 393 |
| | | 44 | 63.1077 | 51.4288 | -18.51 percent | 39.2488 | -23.68 percent | rows 164, 394 |
| | | **mean** | 56.4871 | 49.5484 | -12.28 percent | **39.2499** | **-20.78 percent** | |
| | SignRound v2 | 42 | 47.7076 | 43.2115 | -9.42 percent | 41.1546 | -4.76 percent | rows 159, 395 |
| | | 43 | 40.2103 | 48.5075 | +20.63 percent | 37.3463 | -23.01 percent | rows 161, 396 |
| | | 44 | 41.6129 | 46.6554 | +12.12 percent | 39.2488 | -15.88 percent | rows 163, 397 |
| | | **mean** | 43.1769 | 46.1248 | +6.83 percent | **39.2499** | **-14.91 percent** | |

They do. MRound is ahead on every seed of both tunings on 2.16.0, as it is on
2.13.0. On 2.16.0 the ranges are apart for both, its worst seed 15.25 percent
below the best of the default tuning's and 4.76 below the best of the SignRound
v2 one's. What does not carry over is the size of the lead. Against the default
tuning it is 20.78 percent on the means where 2.13.0's arms give 30.52, and
against the SignRound v2 one 14.91 where they give 9.10; the 95 percent Student
intervals on the three ratios run from 32.5 percent ahead to 8.9 ahead and from
37.4 ahead to 8.3 behind. Nor does the distance between the reference's own two
tunings: the option takes 6.91 percent off its mean perplexity on 2.16.0 and
23.56 on 2.13.0, so it closes 33 percent of the gap to MRound on the one and 77
on the other.

The moves have no direction. Four arms came out better, by 1.41 to 18.51
percent, and two worse, by 12.12 and 20.63, and in the weights they look like
draws as well: each pair of checkpoints sits 0.34 apart under the default tuning
and 0.30 under the other (the mean relative disagreement of
`scripts/compare_checkpoints.py`), where two seeds on 2.16.0 sit 0.32 and 0.29
apart. At toy budgets each release of torch repeats its own checkpoint to the
bit, and the two part inside the first block. The task suite has not been run on
the arms made on 2.16.0.

With auto-round 0.17.0's above, the reference has nine arms under each of its
tunings at this point, three seeds in each of three environments, and MRound's
three checkpoints are ahead in all eighteen pairs. The reference's means of
three seeds run from 49.55 to 64.16 under the default tuning and from 41.00 to
46.12 under the SignRound v2 one, so MRound's lead runs from 20.78 to 38.82
percent and from 4.26 to 14.91, and no one of those figures is the lead at 2
bits. MRound's own checkpoints come from one environment, MLX 0.32.0 on one Mac,
and its side moves with its framework too: at a toy budget on MLX's CPU backend,
0.33.0 writes another checkpoint than 0.32.0, each release the same one twice.
What that is worth here has not been measured.

**How much the release is worth depends on the width, and at 2 bits it is not
small.** At mixed 2.5 the release has been measured as worth about three
percent in either direction, on two seeds. At 2 bits the three seeds now
measured under both releases moved by 2.30 percent one way (58.3402 to
57.0002), 0.22 percent (49.4642 to 49.3534) and 25.35 percent the other way
(50.3438 to 63.1077, seed 44, rows 37 and 89). Between 0.15.0 and 0.17.0 the
same three moved by 31.34 and 28.59 percent one way and 14.19 the other, and
between torch 2.13.0 and 2.16.0 by 14.81, 1.41 and 18.51 (both above). Until
2026-09-26 this document quoted the 0.22 as what the release is worth at 2 bits;
it was one draw. The reading that fits all of it is the one the checkpoint
comparisons give above: a change of release, of auto-round or of torch, like a
change of seed or of device, produces a different
reference checkpoint, and at 2 bits the perplexity of a different checkpoint
can sit a quarter away or more. At its default tuning the reference's own three
seeds under one release span 24.35 percent of their mean at 2 bits on
Qwen2.5-0.5B-Instruct (9.92 at 1.5 billion and 2.24 at 3 billion), against 2.5
percent at mixed 2.5; at 0.5 billion it is 5.79 on torch 2.16.0 and 32.28 under
0.17.0, so the span is a draw too. That is why this document quotes the per seed
ratios and their range beside the ratio of the means at 2 bits.

## Nineteen model families at the defaults

To say which models MRound handles, one small current dense member of each of
nineteen families, each from its official repository, was quantized by `mround
quantize`'s own defaults: 4 bits, group size 64, symmetric, the scale from the
observed range, the embeddings and an untied output head kept at the model's
own precision, 128 calibration sequences of 2,048 tokens (GPT-2's 1,024, its
positions) and 200 steps a block. Each is set against round-to-nearest at the
same scheme and coverage, nothing learned, and against the original, all three
at float32 on 65,536 tokens of WikiText-2 in windows of the member's length.
Every checkpoint was then loaded by stock `mlx-lm` 0.31.3 and generated from,
an instruction model through its chat template.

| model | architecture | sequences | original | round-to-nearest | MRound | MRound against round-to-nearest | bits per weight | hours | peak GB | row |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `meta-llama/Llama-3.2-1B-Instruct` | llama | staggered | 13.718 | 16.462 | 14.613 | -11.23% | 6.94 | 1.81 | 23.3 | 304 |
| `Qwen/Qwen2.5-0.5B-Instruct` | qwen2 | filter | 14.325 | 17.056 | 15.120 | -11.35% | 7.67 | 0.92 | 10.4 | 288 |
| `Qwen/Qwen3-0.6B` | qwen3 | filter | 21.144 | 25.703 | 22.473 | -12.57% | 7.50 | 1.14 | 12.1 | 291 |
| `Qwen/Qwen3.5-0.8B` | qwen3_5 | filter | 17.379 | 20.479 | 18.368 | -10.31% | 8.39 | 1.70 | 14.5 | 289 |
| `google/gemma-3-1b-it` | gemma3_text | staggered | 28.868 | 35.630 | 30.045 | -15.67% | 7.97 | 1.27 | 10.5 | 313 |
| `microsoft/Phi-4-mini-instruct` | phi3 | filter | 9.663 | 10.850 | 10.032 | -7.54% | 6.34 | 5.09 | 29.6 | 301 |
| `mistralai/Ministral-3-3B-Instruct-2512-BF16` | mistral3 | staggered | 8.531 | 9.089 | 8.751 | -3.72% | 5.85 | 4.99 | 22.4 | 321 |
| `HuggingFaceTB/SmolLM3-3B` | smollm3 | filter | 9.120 | 9.729 | 9.379 | -3.61% | 5.48 | 4.18 | 19.9 | 300 |
| `allenai/OLMo-2-0425-1B-Instruct` | olmo2 | filter | 13.289 | 14.907 | 13.859 | -7.03% | 7.68 | 1.50 | 17.4 | 294 |
| `ibm-granite/granite-3.3-2b-instruct` | granite | filter | 8.254 | 8.566 | 8.638 | +0.84% | 4.96 | 4.62 | 24.5 | 299 |
| `LGAI-EXAONE/EXAONE-4.0-1.2B` | exaone4 | filter | 57.604 | 63.276 | 57.215 | -9.58% | 6.39 | 2.54 | 22.1 | 295 |
| `baidu/ERNIE-4.5-0.3B-PT` | ernie4_5 | filter | 15.676 | 20.508 | 17.149 | -16.38% | 7.88 | 0.72 | 11.3 | 286 |
| `tencent/Hunyuan-0.5B-Instruct` | hunyuan_v1_dense | filter | 2,337.94 | 2,895.19 | 2,384.79 | -17.63% | 7.14 | 1.05 | 12.1 | 290 |
| `internlm/internlm2_5-1_8b-chat` | internlm2 | staggered | 21.263 | 33.746 | 22.097 | -34.52% | 6.81 | 2.38 | 18.3 | 317 |
| `stabilityai/stablelm-2-1_6b-chat` | stablelm | filter | 16.163 | 18.512 | 17.028 | -8.01% | 11.75 | 2.40 | 23.3 | 296 |
| `microsoft/phi-2` | phi | filter | 9.846 | 10.662 | 10.152 | -4.78% | 5.59 | 4.23 | 28.9 | 298 |
| `LiquidAI/LFM2.5-350M` | lfm2 | staggered | 1,809.11 | 3,377.61 | 1,909.54 | -43.46% | 6.68 | 0.48 | 11.6 | 303 |
| `openai-community/gpt2` | gpt2 | filter | 31.139 | 33.982 | 32.121 | -5.47% | 13.57 | 0.13 | 3.5 | 284 |
| `EleutherAI/pythia-160m` | gpt_neox | filter | 27.940 | 46.000 | 30.646 | -33.38% | 9.98 | 0.34 | 8.7 | 285 |

The sequences column says how the calibration corpus became sequences:
`filter`, Intel AutoRound's, keeps each long document's opening tokens;
`staggered` starts every other sequence a few tokens into its document without
the beginning of sequence token, which is `quantize`'s default for the five
tokenizers that put that token before every text. Calibrated only on sequences
that open with it, Llama 3.2 1B lost one window of the evaluation in eight, at
8.8 times round-to-nearest's perplexity there, and ended 22.6 percent behind
round-to-nearest; staggered, it is 11.2 percent ahead, and the other four
models of that kind are better staggered too, by 0.06 to 41.3 percent. On the
fourteen whose tokenizer puts no such token, staggering moved MRound from 4.3
percent better to 2.5 percent worse, six better and eight worse, so they keep
AutoRound's sequences. Bits per weight are the whole checkpoint's: the kept
embeddings and head make a small model with a large vocabulary store far more
than 4.5, GPT-2 13.57 and Pythia 9.98. Hours are the tuning's and peak GB the
run's, on a 32 GB MacBook Pro with M5; Ministral 3 ran each step in two pieces
to fit.

MRound is ahead of round-to-nearest on eighteen of the nineteen, by 3.61 to
43.46 percent, and level on Granite 3.3 2B, 0.84 percent behind, inside the
1.17 percent the reference's own 4 bit productions span on
Qwen2.5-0.5B-Instruct. Two models are far from raw WikiText-2 whatever is done
to them, LFM2.5 350M and Hunyuan 0.5B, whose originals score 1,809 and 2,338
there, so their rows read against round-to-nearest rather than against the
others. Qwen3.5's gated delta rule has no gradient as `mlx-lm` computes it, so
MRound tunes through its chunked form. Gemma 4 is the twentieth family: it loads
only from `mlx-lm` 0.32, and its blocks hand keys and values on to later
blocks, which the block loop cannot carry yet.

These rows have no reference arm and one calibration seed each. They say which
architectures MRound quantizes and how far it moves each from round-to-nearest
at 4 bits; the bar against the reference is in the tables above. The rules that
predict memory and time miss on two of them: Qwen3.5 took 1.6 times the
predicted time and 1.8 times the memory, and Phi-4-mini peaked at 29.6 GB
against 27.5 predicted. `python scripts/support_matrix.py --stage table` prints
this table from the ledger, and a test holds this copy to it.

## What these numbers do not show

Against the reference they are five models, of seven billion parameters at most,
on one evaluation corpus, scored by perplexity, and thirty one comparisons of
them by a zero shot task suite as well, on the four models up to three billion
parameters (What is measured, and how, lists them). Every other table rests on
perplexity alone, the 7 billion ones among them: in float32, as the suite scores
it, that model is about 30 GB of weights, more than the 32 GB Mac that runs the
suite can hold beside its batches. The nineteen families of the section above
are set against round-to-nearest alone, on one seed each. Against methods other
than the one MRound implements there is that one point, on one seed, so nothing
here places the method among others at any other width or size. On the twenty
seven comparisons against the reference, the suite confirms the perplexity lead
clearly at 2 bits against the reference's default tuning at every size from 0.5
to 3 billion parameters, at 3 bits on Qwen2.5-0.5B-Instruct and at mixed 2.5 on
Qwen2.5-3B-Instruct, each on every seed with the ranges apart, and equivocally
at mixed 2.5 on Qwen2.5-0.5B-Instruct; against its own SignRound v2 tuning
MRound is ahead on the mean of all five tables at the default recipe, by 0.13 to
1.40 points, with the ranges overlapping in all five, and level at both points
at the stronger one, 0.11 points behind and 0.11 ahead; at 4 bits on Qwen2.5 the
suite calls ties at every size, as the perplexity does; and on
SmolLM2-135M-Instruct it does not show the perplexity margins at any width and
favors the reference by 1.46 points at 2 bits, that
model scoring near chance on most of the suite. Outside eight
tables every reference arm ran AutoRound's default tuning, without the option
that turns on its own SignRound v2 tuning (The bar). On the six measured
both ways the margin with that option on is, at 2 bits and MRound's current
rate, 9.10, 6.38, 3.43 and 2.05 percent from 0.5 to 7 billion parameters, MRound
ahead on every seed and the ranges apart only at 1.5 billion, where it is 30.52,
17.21, 15.42 and 1.96 with the option off; 12.13 percent at mixed 2.5 on
Qwen2.5-0.5B-Instruct, the ranges still apart, where it is 20.00; and at mixed
2.5 on Qwen2.5-3B-Instruct, as MRound ships, 2.02 percent on every seed with the
ranges overlapping, where it is 6.71 with the option off; before MRound's
default took the reference's gradients at that size it was 3.46 percent behind
there, on two seeds of three. In the Qwen2.5-0.5B-Instruct and
Qwen2.5-1.5B-Instruct tables the reference arms with the option on were produced
under a different operating system release from their default twins, and arms
produced again on the new system came out the same checkpoints to the bit (both
tunings of one seed on the CPU, rows 117 and 118, and a default arm on the
integrated GPU, row 123); the 3 and 7 billion pairs were produced on one system.
The other margins have not been measured against it. The reference's best
configuration at low widths, the option together with its stronger recipe, has
been met on one model, Qwen2.5-0.5B-Instruct: MRound at the same recipe is 7.21
percent ahead of it at mixed 2.5, the ranges apart, and 3.07 percent at 2 bits,
the ranges overlapping, on every seed of both. That 2 bit margin is a third of
what it is at the default recipe, and on a larger model no margin here says how
MRound compares with that configuration. Only one of these tables has been
measured again under auto-round 0.17.0, the release a reader installs since
2026-11-26: Qwen2.5-0.5B-Instruct's at 2 bits, where MRound is 38.82 percent
ahead of the default tuning and 4.26 ahead of the SignRound v2 one, on every
seed of both, with 30.52 and 9.10 against 0.15.0. The same table alone has been
measured on another torch than 2.13.0, which every other reference arm whose
torch is recorded ran on: on 2.16.0 the two leads are 20.78 and 14.91 percent,
on every seed of both (Which release of the reference). At this width and size
MRound is ahead in every environment tried, by an amount that moves with each,
and what the environment is worth on the larger models is not measured. The
largest model measured is Qwen2.5-7B, against the reference at 2 bits only:
MRound is 1.96 percent ahead of the reference's default tuning there and 2.05
ahead of its own SignRound v2 tuning, on every seed with the ranges overlapping;
at 4 bits every row from 1.5 to 7 billion is a tie: MRound 0.57 percent ahead on
the means of three seeds a side at 1.5 billion, inside the reference's own
spread over them (rows 245, 250 and 251), and the reference 0.54 and 0.25
percent ahead at 3 and 7 billion on
one seed a side (rows 246 and 247); and against the method MRound implements the
2 bit lead shrinks as the model grows, so nothing here should be read as a claim
about larger models, or as MRound leading at 4 bits above half a billion
parameters, or about 3 bits on any model but Qwen2.5-0.5B-Instruct, or about
mixed precision above three. MRound's default chooses its mixed precision
scoring gradients by size, and the threshold, 2.5 billion weights in the scored
layers, lies between the two models measured on either side of it, 0.36 and 2.77
billion, with nothing measured between them. At 1.5 billion MRound's block loop
once used four fifths of the Mac it ran on at the standard recipe; the current
tree's 2 bit runs peak at 10.93, 14.14 and 20.07 GB from 0.5 to 3 billion
parameters (rows 159, 165 and 151) and at 28.84 GB at 7 billion with every step
in four pieces (rows 171 and 173), as its 4 bit run did, which took 57,008 s
(row 232), on a 32 GB Mac, and a 3B mixed 2.5 run peaked at 23.95 GB in its
scoring pass in a two step memory probe, which is not a ledger row.

Cost is not reported as a ratio in any table, as above: every comparison in
the tables crosses a device or a machine, and the pairs that share one GPU are
single seeds, stated there with what qualifies them.

Perplexity is a proxy. It is the standard one in this literature and it is what
makes these results comparable to published work, but a model that scores well
on it can still be worse in ways a user notices. At 4 bits on
SmolLM2-135M-Instruct, where wikitext2 puts MRound 14.59 percent ahead,
LAMBADA's own perplexity puts the reference 2.58 percent ahead and the task
suite puts it 0.68 points ahead on the mean; at 2 bits on the same model
wikitext2 puts MRound 34.64 percent ahead and the suite puts the reference 1.46
points ahead.

## Reproducing any of this

Every row names its model, scheme, calibration seed and recipe, and every run
writes a configuration file beside its checkpoint that reproduces it. The
reference arms were produced with Intel AutoRound, on the Linux machine for most
rows, on the Mac's own CPU for rows 9, 29, 30 and 35 (and row 44, which repeats
row 30 with its cost corrected) and on the Mac's GPU for rows 82, 83, 85 and
86; each row's `cost.reference_host` says which, and for row 9 its provenance
row, 55, does. For the rows written before 2026-09-23 the
provenance row that cites it (rows 55 to 79, `source: "row N"`) restates the
producing machine's release, torch build, interpreter, system and device in
one block, and every row since carries that block itself
(`reference_environment`); that machine's package inventory is recorded in
`benchmarks/environments/` under the hash the rows cite. A row's own
`environment` block is the machine that scored it, which for every head to
head row is the Mac. MRound's side reproduces exactly: the same configuration
produced twice on the Mac (rows 86 and 95) gave the same checkpoint file, byte
for byte, and the same perplexity to every digit. The scoring harness
that produced the comparisons is not part of this repository, because it drives
the reference implementation; what is here is enough to reproduce MRound's side
and to score any two checkpoints against each other. The head to head arms
call `mround.api.quantize` with `dense_remainder=True`, the matched coverage
described above, and `scale_init="searched"` at every width, including 4 bits,
where the default is the observed range; the command line exposes neither, so
the commands below show the workflow rather than reproduce a row. The zero
shot suite is `mround eval --zeroshot` (with the `eval` extra), and the check
of MRound's evaluator against `lm_eval`'s own is `scripts/check_zeroshot.py`.

```bash
mround quantize mlx-community/SmolLM2-135M-Instruct -o ./smollm2-4bit --bits 4
mround eval ./smollm2-4bit
mround eval ./smollm2-4bit --zeroshot
```
