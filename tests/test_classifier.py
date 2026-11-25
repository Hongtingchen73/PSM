from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def experiment():
    config = {
        "method_params": {
            "ppca": {"K": 2, "temperature_candidates": [0.25, 0.5, 1.0, 2.0], "score_batch_size": 5}
        }
    }
    classes = SimpleNamespace(class_ids=["zebra", "ant", "mouse"])
    labels = torch.arange(3).repeat_interleave(12)
    generator = torch.Generator().manual_seed(17)
    features = torch.eye(8, dtype=torch.float64)[labels]
    features += 0.03 * torch.randn(36, 8, generator=generator, dtype=torch.float64)
    validation = features + 0.02 * torch.randn(36, 8, generator=generator, dtype=torch.float64)
    return config, classes, features, labels, validation


def test_package_matches_sealed_psm_and_accepts_its_checkpoint(experiment):
    from PSM import PSM

    VisualPPCA = pytest.importorskip("DUIBIFANGFA.HIVIT.ppca").VisualPPCA
    config, classes, features, labels, validation = experiment
    legacy = VisualPPCA(8, config, ["cpu"])
    psm = PSM(8, config, ["cpu"])
    bounds = [0, 2, 3]
    for learner in (legacy, psm):
        learner.bind_data(classes)
        learner.fit(features[:24], labels[:24], 0, bounds, None)

    torch.testing.assert_close(psm.scores(validation), legacy.scores(validation), rtol=0, atol=0)
    assert psm.calibrate_initial(validation[:24], labels[:24]) == legacy.calibrate_initial(
        validation[:24], labels[:24]
    )
    assert psm.prior == legacy.prior
    old_scores = psm.scores(validation)

    resumed = PSM(8, {}, ["cpu"])
    resumed.bind_data(classes)
    resumed.load_state_dict(legacy.state_dict())
    assert resumed.score_batch_size == legacy.score_batch_size
    for learner in (legacy, psm, resumed):
        learner.fit(features[24:], labels[24:], 1, bounds, None)

    torch.testing.assert_close(psm.scores(validation), legacy.scores(validation), rtol=0, atol=0)
    torch.testing.assert_close(resumed.scores(validation), psm.scores(validation), rtol=0, atol=0)
    torch.testing.assert_close(psm.scores(validation)[:, :2], old_scores, rtol=0, atol=0)
    assert psm.column_labels() == [0, 1, 2]
    assert psm.scores(features[:0]).shape == (0, 3)

    legacy_reader = VisualPPCA(8, config, ["cpu"])
    legacy_reader.bind_data(classes)
    legacy_reader.load_state_dict(psm.state_dict())
    torch.testing.assert_close(legacy_reader.scores(validation), psm.scores(validation), rtol=0, atol=0)


def test_failed_increment_preserves_old_memories_and_allows_retry(experiment):
    from PSM import PSM

    config, classes, features, labels, validation = experiment
    psm = PSM(8, config, ["cpu"])
    psm.bind_data(classes)
    bounds = [0, 1, 3]
    psm.fit(features[:12], labels[:12], 0, bounds, None)
    prior = psm.prior.copy()
    calibration = psm.calibrate_initial(validation[:12], labels[:12])
    scores = psm.scores(validation)

    invalid = features[12:].clone()
    invalid[12:] = invalid[12].clone()
    with pytest.raises(ValueError, match="cannot support K=2"):
        psm.fit(invalid, labels[12:], 1, bounds, None)
    torch.testing.assert_close(psm.scores(validation), scores, rtol=0, atol=0)
    assert psm.column_labels() == [0]

    psm.fit(features[12:], labels[12:], 1, bounds, None)
    assert psm.column_labels() == [0, 1, 2]
    assert psm.prior == prior
    assert psm.calibration == calibration
    with pytest.raises(ValueError, match="initial-only"):
        psm.calibrate_initial(validation[:12], labels[:12])


def test_package_uses_native_psm_config(experiment):
    from PSM import PSM

    config, classes, features, labels, _ = experiment
    learner = PSM(8, {"method_params": {"psm": config["method_params"]["ppca"]}}, ["cpu"])
    learner.bind_data(classes)
    learner.fit(features[:24], labels[:24], 0, [0, 2, 3], None)
    assert learner.state_dict()["model"]["memories"]["ant"]["basis"].shape == (8, 2)
    assert learner.score_batch_size == 5


@pytest.mark.parametrize("temperature", [float("nan"), float("inf")])
def test_initial_calibration_rejects_nonfinite_temperature(experiment, temperature):
    from PSM import PSM

    config, classes, features, labels, validation = experiment
    config["method_params"]["ppca"]["temperature_candidates"] = [temperature, 1.0]
    learner = PSM(8, config, ["cpu"])
    learner.bind_data(classes)
    learner.fit(features[:24], labels[:24], 0, [0, 2, 3], None)

    with pytest.raises(ValueError, match="finite"):
        learner.calibrate_initial(validation[:24], labels[:24])
    assert learner.calibration is None
