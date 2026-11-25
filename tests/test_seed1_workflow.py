import csv
import json
from collections import Counter

import pytest
import torch

from PSM import run
from PSM.data import BOUNDARIES, load_protocol
from PSM.run import evaluate_checkpoint, train


def test_bundled_protocol_matches_seed1():
    stream, image_hashes = load_protocol()
    assert stream["class_order_seed"] == 1
    assert stream["task_sizes"] == [10, 5, 5, 5]
    assert len(image_hashes) == 75
    assert {
        split: sum(row["count"] for key, row in image_hashes.items() if key.startswith(split + "/"))
        for split in ("train", "val", "test")
    } == {"train": 8834, "val": 2211, "test": 8161}


class TinyImageFeatures:
    feature_dim = 32
    class_ids = [str(i) for i in range(25)]
    identity = {"stream": "fixture", "checkpoint_sha256": "fixture"}

    def __init__(self):
        self.calls = []

    def extract(self, split, first, stop):
        self.calls.append((split, first, stop))
        generator = torch.Generator().manual_seed(10)
        all_labels = torch.arange(25).repeat_interleave(24)
        all_features = torch.eye(self.feature_dim, dtype=torch.float64)[all_labels]
        all_features += 0.01 * torch.randn(all_features.shape, generator=generator, dtype=torch.float64)
        mask = (first <= all_labels) & (all_labels < stop)
        ids = [str(index) for index in mask.nonzero().flatten().tolist()]
        return all_features[mask], all_labels[mask], ids


def test_four_stages_and_independent_checkpoint_test(tmp_path):
    run_dir = tmp_path / "run"
    training = TinyImageFeatures()
    train(training, run_dir)
    assert [call for call in training.calls if call[0] == "train"] == [
        ("train", lo, hi) for lo, hi in zip(BOUNDARIES[:-1], BOUNDARIES[1:])
    ]
    assert Counter(call for call in training.calls if call[0] == "val") == {("val", 0, 10): 1}
    assert len(list(run_dir.glob("task_*.pth"))) == 4
    with (run_dir / "accuracy_matrix.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[1] == ["0", "100.0", "", "", ""]
    assert rows[-1] == ["3", "100.0", "100.0", "100.0", "100.0"]

    testing = TinyImageFeatures()
    test_dir = tmp_path / "evaluation"
    result = evaluate_checkpoint(testing, run_dir / "task_3.pth", test_dir)
    assert testing.calls == [("test", 0, 25)]
    assert result["top1"] == 100.0
    assert result["count"] == 600
    assert json.loads((test_dir / "metrics.json").read_text()) == result
    assert [
        row["count"] for row in result["per_task"].values()
    ] == [240, 120, 120, 120]
    with pytest.raises(FileExistsError):
        train(training, run_dir)


def test_checkpoint_rejects_mismatched_data_before_extraction(tmp_path):
    source = TinyImageFeatures()
    run_dir = tmp_path / "run"
    train(source, run_dir)
    other_data = TinyImageFeatures()
    other_data.identity = {**source.identity, "checkpoint_sha256": "different"}
    with pytest.raises(ValueError, match="identity"):
        evaluate_checkpoint(other_data, run_dir / "task_3.pth", tmp_path / "evaluation")
    assert other_data.calls == []


def test_cli_preserves_original_cuda_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)

    def images(*_):
        assert not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cuda.matmul.allow_tf32
        return TinyImageFeatures()

    monkeypatch.setattr(run, "SeedOneImages", images)
    assert run.main(["train", "--device", "cpu", "--output-dir", str(tmp_path / "run")]) == 0
