# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""``api.keep_remainder_dense``: a checkpoint's remainder kept dense, nothing tuned (D-080).

A run's blocks do not depend on what it does with the tensors outside its block
loop, so a checkpoint made with them rounded holds every block layer a run at
today's default tunes. What is held here is that the checkpoint written from it
is the one that run writes, tensor for tensor and bit for bit, its block layers
the source's and everything else the original's, and that what cannot be
written exactly is refused. Run on a tiny ``mlx-lm`` Llama built in memory, as
the run record's tests are, with the host check and the loader replaced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("mlx.core", reason="the checkpoints are MLX's")
pytest.importorskip("mlx_lm", reason="the tiny model is an mlx-lm architecture")

import mlx.core as mx
from mlx_lm.models import llama

from mround import api
from mround.exceptions import ExportError
from mround.pipeline import loader
from mround.schemes import TuningConfig

if TYPE_CHECKING:
    from collections.abc import Iterator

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
BLOCK_LAYERS = 14  # two blocks of q, k, v, o and the gated MLP's three


class _Tokenizer:
    bos_token_id = None
    eos_token_id = 1

    def encode(self, text: str, **_: Any) -> list[int]:
        return [2 + (ord(c) % 60) for c in text]

    def save_pretrained(self, _: Any) -> None:
        return None


class _Tiny:
    """The model every load hands back, at a configuration and a width the test sets."""

    def __init__(self) -> None:
        self.config = dict(CONFIG)
        self.dtype = mx.float32
        self.path: Path | None = None
        self.asked: list[str] = []

    def load(self, source: Any, **_: Any) -> loader.ModelBundle:
        self.asked.append(str(source))
        mx.random.seed(0)
        model = llama.Model(llama.ModelArgs(**self.config))
        if self.dtype != mx.float32:
            model.set_dtype(self.dtype)
        mx.eval(model.parameters())
        return loader.ModelBundle(
            model=model,
            tokenizer=_Tokenizer(),
            config=dict(self.config),
            source=str(source),
            dtype=self.dtype,
            path=self.path,
        )


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Tiny:
    held = _Tiny()
    monkeypatch.setattr(api, "_require_supported_host", lambda: None)
    monkeypatch.setattr(loader, "load_model", held.load)
    monkeypatch.setattr(loader, "read_config", lambda *_: dict(held.config))
    (tmp_path / "corpus.txt").write_text(
        "the quick brown fox jumps over the lazy dog " * 40, encoding="utf-8"
    )
    return held


@pytest.fixture
def on_the_cpu() -> Iterator[None]:
    """The CPU stream for one test, where the same run made twice is the same to the bit.

    Two runs set against each other are two tunings, and the GPU's run to run
    agreement is not what is compared; on the CPU it is exact.
    """
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _quantize(tmp_path: Path, name: str, **kwargs: Any) -> Path:
    result = api.quantize(
        "tiny",
        output_dir=tmp_path / name,
        tuning=TUNING,
        calibration=str(tmp_path / "corpus.txt"),
        **kwargs,
    )
    return result.output_dir


def _tensors(directory: Path) -> dict[str, Any]:
    return dict(mx.load(str(directory / "model.safetensors")))


def _record(directory: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((directory / "mround_run.json").read_text("utf-8"))
    return loaded


@pytest.mark.usefixtures("on_the_cpu")
@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("width", ["float32", "bfloat16"])
def test_the_checkpoint_is_the_one_a_run_at_the_default_writes(
    tiny: _Tiny, tmp_path: Path, tied: bool, width: str
) -> None:
    tiny.config["tie_word_embeddings"] = tied
    tiny.dtype = getattr(mx, width)
    rounded = _quantize(tmp_path, "rounded", dense_remainder=False)
    kept = api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
    made = _quantize(tmp_path, "made")
    assert _record(made)["dense_remainder"] is True, "today's default keeps them"

    ours, theirs = _tensors(kept.output_dir), _tensors(made)
    assert sorted(ours) == sorted(theirs)
    for name, tensor in theirs.items():
        assert ours[name].dtype == tensor.dtype, name
        assert mx.array_equal(ours[name], tensor).item(), name
    configuration = json.loads((kept.output_dir / "config.json").read_text("utf-8"))
    assert configuration == json.loads((made / "config.json").read_text("utf-8"))

    record, expected = _record(kept.output_dir), _record(made)
    assert record["dense_remainder"] is True
    for key in ("bits_per_weight", "stored_bytes", "skipped"):
        assert record["result"][key] == expected["result"][key], key
    assert kept.blocks == BLOCK_LAYERS
    assert kept.storage.bits_per_weight == pytest.approx(expected["result"]["bits_per_weight"])
    assert kept.skipped == tuple(tuple(entry) for entry in expected["result"]["skipped"])
    # How it was made, beside what the source held.
    provenance = record["kept_remainder"]
    assert provenance["from"] == str(rounded)
    assert provenance["block_layers"] == BLOCK_LAYERS
    before = _record(rounded)["result"]
    assert provenance["rounded"]["bits_per_weight"] == before["bits_per_weight"]
    assert provenance["rounded"]["bits_per_weight"] < record["result"]["bits_per_weight"]
    # The tuning run's own measurements stand, its recipe and data included.
    assert record["result"]["total_seconds"] == before["total_seconds"]
    assert record["calibration"] == _record(rounded)["calibration"]
    # The embedding left dense, and an untied head beside it.
    left = 1 if tied else 2
    assert kept.describe().startswith(
        f"{BLOCK_LAYERS} block layers carried over, {left} left dense"
    )


@pytest.mark.parametrize("tied", [True, False])
def test_the_block_layers_are_the_source_s_and_the_rest_the_original_s(
    tiny: _Tiny, tmp_path: Path, tied: bool
) -> None:
    # On whatever device the tests run on: one tuning, read back.
    from mlx.utils import tree_flatten  # noqa: PLC0415

    tiny.config["tie_word_embeddings"] = tied
    rounded = _quantize(tmp_path, "rounded", dense_remainder=False)
    kept = api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
    ours, source = _tensors(kept.output_dir), _tensors(rounded)
    original = dict(tree_flatten(tiny.load("tiny").model.parameters()))
    outside = [name for name in ours if not name.startswith("model.layers.")]
    assert outside, "the embedding at least is outside the blocks"
    for name, tensor in ours.items():
        expected = source[name] if name.startswith("model.layers.") else original[name]
        assert mx.array_equal(tensor, expected).item(), name
    # Rounded in the source, dense here.
    assert "model.embed_tokens.scales" in source
    assert not any(name.endswith(".scales") for name in outside)


def test_the_original_is_read_where_the_record_says_unless_given(
    tiny: _Tiny, tmp_path: Path
) -> None:
    rounded = _quantize(tmp_path, "rounded", dense_remainder=False)
    tiny.asked.clear()
    api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
    assert tiny.asked == ["tiny"]
    api.keep_remainder_dense(rounded, output_dir=tmp_path / "again", model="elsewhere")
    assert tiny.asked[-1] == "elsewhere"
    assert _record(tmp_path / "again")["kept_remainder"]["model"] == "elsewhere"


class TestRefusals:
    """What cannot be written exactly is refused, and says why."""

    def _rounded(self, tmp_path: Path, **changes: Any) -> Path:
        rounded = _quantize(tmp_path, "rounded", dense_remainder=False)
        record = {**_record(rounded), **changes}
        (rounded / "mround_run.json").write_text(json.dumps(record), encoding="utf-8")
        return rounded

    def test_a_directory_with_no_run_record(self, tiny: _Tiny, tmp_path: Path) -> None:
        del tiny
        with pytest.raises(ExportError, match=r"no mround_run\.json"):
            api.keep_remainder_dense(tmp_path, output_dir=tmp_path / "kept")

    def test_the_source_itself_as_the_destination(self, tiny: _Tiny, tmp_path: Path) -> None:
        del tiny
        rounded = self._rounded(tmp_path)
        with pytest.raises(ExportError, match="cannot go there"):
            api.keep_remainder_dense(rounded, output_dir=rounded)

    @pytest.mark.parametrize(
        ("changes", "says"),
        [
            ({"dense_remainder": True}, "already keeps"),
            ({"mixed": {"remainder_bits": 3}}, "mixed run"),
            (
                {
                    "scheme": {
                        "bits": 4,
                        "group_size": 64,
                        "symmetry": "asym",
                        "scale_init": "observed_range",
                    }
                },
                "asymmetric",
            ),
        ],
    )
    def test_a_run_whose_remainder_cannot_be_kept_this_way(
        self, tiny: _Tiny, tmp_path: Path, changes: dict[str, Any], says: str
    ) -> None:
        del tiny
        rounded = self._rounded(tmp_path, **changes)
        with pytest.raises(ExportError, match=says):
            api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
        assert not (tmp_path / "kept").exists()

    def test_another_snapshot_of_the_model(self, tiny: _Tiny, tmp_path: Path) -> None:
        rounded = self._rounded(tmp_path, model_revision="ab12cd34")
        tiny.path = tmp_path / "hub" / "snapshots" / "ffff0000"
        with pytest.raises(ExportError, match="snapshot ab12cd34"):
            api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
        # The same snapshot, or a source with none to compare, is taken.
        tiny.path = tmp_path / "hub" / "snapshots" / "ab12cd34"
        api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")

    def test_a_layer_whose_stored_tensors_a_symmetric_export_would_not_write(
        self, tiny: _Tiny, tmp_path: Path
    ) -> None:
        del tiny
        rounded = self._rounded(tmp_path)
        stored = _tensors(rounded)
        name = "model.layers.0.self_attn.q_proj.biases"
        stored[name] = stored[name] + 1
        # Read whole before the file they are read from is written over.
        mx.eval(list(stored.values()))
        mx.save_safetensors(str(rounded / "model.safetensors"), stored)
        with pytest.raises(ExportError, match="q_proj's biases"):
            api.keep_remainder_dense(rounded, output_dir=tmp_path / "kept")
