"""Run or independently evaluate the SAR-VSA seed-1 PSM experiment."""

import argparse
import math
import time
from pathlib import Path

import torch

from .artifacts import save_snapshot, write_json, write_matrix
from .classifier import PSM
from .data import BOUNDARIES, HISTORICAL_IMAGE_DIGEST, PACKAGE, SeedOneImages
from .metrics import evaluate_scores

FORMAT = "psm_seed1_v1"
WEIGHTS_PATH = Path("pretrained/SARATR-X/weight/186K_notest/checkpoint-600.pth")


def learner_for(data):
    model = PSM(data.feature_dim, {"seed": 1, "method_params": {"psm": {"K": 20}}}, ["cpu"])
    model.bind_data(data)
    return model


def score_test(data, model, stage):
    boundaries = BOUNDARIES[:stage + 2]
    features, labels, sample_ids = data.extract("test", 0, boundaries[-1])
    metrics = evaluate_scores(model.scores(features), labels, boundaries, model.column_labels(),
                              temperature=model.calibration["temperature"])
    predictions = {"sample_ids": sample_ids, "labels": labels.tolist(),
                   "predictions": metrics.pop("predictions")}
    return metrics, predictions


def train(data, output):
    output.mkdir(parents=True)
    model = learner_for(data)
    history = []
    for stage, (first, stop) in enumerate(zip(BOUNDARIES[:-1], BOUNDARIES[1:])):
        print(f"Task {stage}: extracting TRAIN features and fitting classes {first}-{stop - 1}", flush=True)
        torch.manual_seed(1 + stage)
        started = time.perf_counter()
        features, labels, _ = data.extract("train", first, stop)
        model.fit(features, labels, stage, BOUNDARIES)
        training_seconds = time.perf_counter() - started
        del features, labels
        if stage == 0:
            features, labels, _ = data.extract("val", first, stop)
            write_json(output / "calibration.json", model.calibrate_initial(features, labels))
            del features, labels

        snapshot = {"format": FORMAT, "identity": data.identity, "stage": stage,
                    "boundaries": BOUNDARIES, "class_order": data.class_ids,
                    "learner": model.state_dict()}
        save_snapshot(output / f"task_{stage}.pth", snapshot)

        metrics, predictions = score_test(data, model, stage)
        history.append({"stage": stage, "metrics": metrics, "train_extract_fit_seconds": training_seconds})
        write_json(output / f"task_{stage}_predictions.json", predictions)
        write_json(output / "metrics.json", history)
        rows = [[entry["stage"], *(m["accuracy"] for m in entry["metrics"]["per_task"].values())]
                for entry in history]
        write_matrix(output / "accuracy_matrix.csv", rows, len(BOUNDARIES) - 1)
        print_accuracy(stage, metrics)
    return history


def evaluate_checkpoint(data, checkpoint, output):
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
    checkpoint_format = snapshot.get("format")
    if checkpoint_format == FORMAT:
        matches = snapshot.get("identity") == data.identity
    elif checkpoint_format == "duibifangfa_v2":
        historical = snapshot["identity"]["data"]
        matches = (historical["stream"] == data.identity["stream"]
                   and historical["checkpoint_sha256"] == data.identity["checkpoint_sha256"]
                   and historical["image_bytes"] == HISTORICAL_IMAGE_DIGEST)
    else:
        raise ValueError("Expected a seed-1 PSM stage snapshot (task_0.pth through task_3.pth)")
    if (not matches or snapshot["class_order"] != data.class_ids
            or tuple(snapshot["boundaries"]) != BOUNDARIES):
        raise ValueError("Checkpoint identity does not match the seed-1 data and HiViT weights")
    stage = snapshot["stage"]
    if type(stage) is not int or not 0 <= stage < len(BOUNDARIES) - 1:
        raise ValueError("Invalid checkpoint stage")
    learner_state = snapshot["learner"]
    if (learner_state["stage"] != stage or learner_state["seed"] != 1
            or tuple(learner_state["boundaries"]) != BOUNDARIES
            or learner_state["seen_classes"] != BOUNDARIES[stage + 1]
            or learner_state["params"]["K"] != 20 or learner_state["model"]["b"] != 0):
        raise ValueError("Inconsistent checkpoint learner or seed-1 protocol")
    model = learner_for(data)
    model.load_state_dict(learner_state)
    calibration = model.calibration
    if (not calibration or calibration["source"] != "initial_validation_only"
            or not math.isfinite(calibration["temperature"]) or calibration["temperature"] <= 0):
        raise ValueError("Checkpoint lacks a valid Task 0 validation calibration")

    output.mkdir(parents=True)
    metrics, predictions = score_test(data, model, stage)
    write_json(output / "metrics.json", metrics)
    write_json(output / "predictions.json", predictions)
    write_json(output / "evaluation.json", {
        "checkpoint": str(checkpoint.resolve()), "stage": stage, "identity": data.identity,
    })
    print_accuracy(stage, metrics)
    return metrics


def print_accuracy(stage, metrics):
    tasks = "  ".join(f"Task {task} {value['accuracy']:.2f}%" for task, value in metrics["per_task"].items())
    print(f"After stage {stage}: {tasks}  micro {metrics['top1']:.2f}%  macro {metrics['macro']:.2f}%",
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train_parser = commands.add_parser("train", help="Fit all four stages and save each stage")
    test_parser = commands.add_parser("test", help="Evaluate a saved stage on the fixed TEST set")
    test_parser.add_argument("--model", type=Path, required=True, help="A task_N.pth stage snapshot")
    for command in (train_parser, test_parser):
        command.add_argument("--data-root", type=Path, default=PACKAGE.parent / "data/SARVSA")
        command.add_argument("--weights", type=Path, default=PACKAGE.parent / WEIGHTS_PATH)
        command.add_argument("--device", nargs="+", default=["cuda:0" if torch.cuda.is_available() else "cpu"])
        command.add_argument("--batch-size", type=int, default=64)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--output-dir", type=Path, required=True, help="A new output directory")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers nonnegative")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.action == "test" and not args.model.is_file():
        parser.error(f"model snapshot not found: {args.model}")
    devices = [torch.device(value) for value in args.device]
    if (len(set(devices)) != len(devices)
            or any(device.type not in ("cpu", "cuda") for device in devices)
            or (len(devices) > 1 and any(device.type != "cuda" or device.index is None for device in devices))):
        parser.error("--device accepts cpu or distinct indexed CUDA devices such as cuda:0 cuda:1")
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    data = SeedOneImages(args.data_root, args.weights, devices, args.batch_size, args.workers)
    if args.action == "train":
        train(data, args.output_dir)
    else:
        evaluate_checkpoint(data, args.model, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
