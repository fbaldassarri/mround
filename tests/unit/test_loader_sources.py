# Copyright 2026 The MRound Authors
# SPDX-License-Identifier: Apache-2.0
"""Where a model was read from, how many positions it has, and what a failed load says.

Three things A1's probe of 2026-11-28 showed the loader did not know or say
(log0385): which snapshot of a repository it read, since every report's
revision came back empty; how many positions a model has, which GPT-2's 1,024
make matter at the default recipe's 2,048 tokens; and, when ``mlx-lm`` refuses a
checkpoint's parameters, which ones, which the first line of its error does not
name. None of it needs MLX but the last test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mround.exceptions import ArchitectureError
from mround.pipeline import loader


class TestPositions:
    def test_gpt2_s_table_of_positions(self) -> None:
        assert loader.model_positions({"model_type": "gpt2", "n_positions": 1024}) == 1024

    def test_a_rotary_model_s_trained_length(self) -> None:
        assert loader.model_positions({"max_position_embeddings": 131072}) == 131072

    def test_a_multimodal_configuration_through_its_text_model(self) -> None:
        config = {"max_position_embeddings": 77, "text_config": {"max_position_embeddings": 4096}}
        assert loader.model_positions(config) == 4096

    def test_nothing_declared_is_nothing_known(self) -> None:
        assert loader.model_positions({"model_type": "mystery"}) is None
        assert loader.model_positions({"n_positions": True}) is None

    def test_longer_sequences_are_refused_and_equal_ones_are_not(self) -> None:
        loader.require_positions({"n_positions": 1024}, 1024, what="calibration sequences")
        loader.require_positions({}, 1 << 20, what="calibration sequences")
        with pytest.raises(ArchitectureError, match=r"2048 tokens are longer than the 1024"):
            loader.require_positions({"n_positions": 1024}, 2048, what="calibration sequences")


class TestSourceDirectory:
    def test_a_local_directory_is_itself(self, tmp_path: Path) -> None:
        assert loader.source_directory(tmp_path) == tmp_path
        assert loader.source_directory(str(tmp_path)) == tmp_path

    def test_a_repository_is_the_snapshot_its_configuration_is_cached_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        huggingface_hub = pytest.importorskip("huggingface_hub")
        snapshot = tmp_path / "models--org--name" / "snapshots" / "ab12cd34"
        asked: list[tuple[str, str]] = []

        def cached(repo: str, filename: str, **_: Any) -> str:
            asked.append((repo, filename))
            return str(snapshot / filename)

        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cached)
        assert loader.source_directory("org/name") == snapshot
        assert asked == [("org/name", "config.json")]

    def test_a_repository_not_in_the_cache_has_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        huggingface_hub = pytest.importorskip("huggingface_hub")
        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *_, **__: None)
        assert loader.source_directory("org/absent") is None

    def test_the_revision_is_a_snapshot_s_name_and_nothing_else_s(self, tmp_path: Path) -> None:
        def bundle(path: Path | None) -> loader.ModelBundle:
            return loader.ModelBundle(
                model=None, tokenizer=None, config={}, source="x", dtype=None, path=path
            )

        assert bundle(tmp_path / "snapshots" / "ab12cd34").revision == "ab12cd34"
        assert bundle(tmp_path / "my-model").revision is None
        assert bundle(None).revision is None


class TestLoadErrors:
    def test_the_parameters_mlx_lm_lists_are_named(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # What Gemma 4 E2B's load said on 2026-11-28, cut to six names.
        mlx_lm = pytest.importorskip("mlx_lm")
        names = [f"language_model.model.layers.{i}.self_attn.k_proj.weight" for i in range(15, 21)]

        def refuses(*_: Any, **__: Any) -> None:
            listed = ",\n".join(names)
            msg = f"Received 6 parameters not in model: \n{listed}."
            raise ValueError(msg)

        monkeypatch.setattr(loader, "require_apple_silicon", lambda: None)
        monkeypatch.setattr(mlx_lm, "load", refuses)
        with pytest.raises(ArchitectureError) as info:
            loader.load_model("google/gemma-4-E2B-it")
        message = str(info.value)
        assert (
            f"not in model: {names[0]}, {names[1]}, {names[2]}, {names[3]}, and 2 more" in message
        )
