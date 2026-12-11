"""Unit tests for `WeiChow/FlowPPO` checkpoint registry and local `ckpt/` resolution."""

from __future__ import annotations

from pathlib import Path
import pytest

from flowppo.core.checkpoints import DEFAULT_HF_REPO, RELEASED_CHECKPOINTS, resolve_lora_source


def test_released_hf_checkpoint_registry_matches_paper_table1():
    assert DEFAULT_HF_REPO == "WeiChow/FlowPPO"
    expected_scores = {
        "pickscore": 27.19,
        "clipscore": 0.334,
        "hpsv2": 0.411,
        "aesthetic": 14.12,
        "imagereward": 1.88,
        "hpsv3": 15.67,
        "deqa": 4.86,
    }
    assert set(RELEASED_CHECKPOINTS) == set(expected_scores)
    for reward, score in expected_scores.items():
        spec = RELEASED_CHECKPOINTS[reward]
        assert spec.subfolder == f"checkpoints/{reward}"
        assert spec.paper_drawbench_score == score
        assert spec.lora_rank == 32 and spec.lora_alpha == 64


def test_resolve_lora_source_supports_hf_subfolders_and_local_ckpt_mirror(tmp_path: Path):
    # Without local ckpt mirror -> resolves to (WeiChow/FlowPPO, checkpoints/pickscore)
    repo, sub = resolve_lora_source("pickscore", local_ckpt_root=tmp_path / "ckpt")
    assert repo == "WeiChow/FlowPPO"
    assert sub == "checkpoints/pickscore"

    # With downloaded ckpt mirror -> resolves directly to local directory
    mirror = tmp_path / "ckpt" / "checkpoints" / "pickscore"
    mirror.mkdir(parents=True)
    (mirror / "adapter_config.json").write_text("{}", encoding="utf-8")
    local_path, local_sub = resolve_lora_source("pickscore", local_ckpt_root=tmp_path / "ckpt")
    assert local_path == str(mirror.resolve())
    assert local_sub is None

    with pytest.raises(FileNotFoundError):
        resolve_lora_source("nonexistent_checkpoint", local_ckpt_root=tmp_path / "ckpt")
