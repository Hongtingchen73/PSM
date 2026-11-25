"""Original SAR-VSA seed-1 splits and frozen HiViT feature extraction."""

import hashlib
import json
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .artifacts import file_sha256, json_digest
from .encoder import WEIGHT_SHA256, load_frozen_encoder

PACKAGE = Path(__file__).resolve().parent
BOUNDARIES = (0, 10, 15, 20, 25)
STREAM_DIGEST = "ccca233f674b2aff3ec8e568102b69e7684cd91bddf77d387af6f76270af44ef"
IMAGE_HASHES_DIGEST = "5c4c2645fd0849ac4093806e7aef80160cfb2515f2ed7d3d9ea6f91c832ebe31"
HISTORICAL_IMAGE_DIGEST = "6a7a8c5002b6ca862dd51a9225b390e041f95181c684e4670506a69523d549c2"
SPLITS = ("train", "val", "test")


def load_protocol():
    stream = json.loads((PACKAGE / "protocol/class_order.json").read_text(encoding="utf-8"))
    digest = stream.pop("digest")
    if digest != STREAM_DIGEST or json_digest(stream) != digest:
        raise ValueError("The bundled seed-1 class and split manifest differs from the original")
    stream["digest"] = digest
    image_hashes = json.loads((PACKAGE / "protocol/image_hashes.json").read_text(encoding="utf-8"))
    if json_digest(image_hashes) != IMAGE_HASHES_DIGEST:
        raise ValueError("The bundled seed-1 image hashes differ from the original")
    return stream, image_hashes


def build_transforms():
    from open_clip.transform import PreprocessCfg, image_transform_v2

    grayscale = transforms.Grayscale(num_output_channels=3)
    preprocessing = PreprocessCfg(size=(224, 224), mode="RGB", mean=(0.,) * 3, std=(1.,) * 3,
                                  interpolation="bicubic", resize_mode="shortest", fill_color=0)
    # Both grayscale conversions are retained from the seed-1 pipeline.
    train = transforms.Compose([
        grayscale, transforms.Compose([grayscale, image_transform_v2(preprocessing, is_train=True)]),
    ])
    evaluation = transforms.Compose([
        grayscale, transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
    ])
    return train, evaluation


class SplitImages(Dataset):
    def __init__(self, root, records, transform, augment):
        self.root = root
        self.records = records
        self.transform = transform
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        relative = record["path"]
        with Image.open(self.root / relative) as source:
            image = source.convert("RGB")
        if self.augment:
            digest = hashlib.sha256(f"1|{relative}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "big") % (2**63)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                image = self.transform(image)
        else:
            image = self.transform(image)
        return image, record["label"], relative


class SeedOneImages:
    feature_dim = 512

    def __init__(self, data_root, weights, devices, batch_size, workers):
        self.root = Path(data_root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"SAR-VSA directory not found: {self.root}")
        self.batch_size = batch_size
        self.workers = workers
        self.device = devices[0]
        stream, self.expected_images = load_protocol()
        self.class_ids = stream["class_order"]
        self.records = {split: [[] for _ in self.class_ids] for split in SPLITS}
        for task in stream["tasks"]:
            for split in SPLITS:
                for record in task[split + "_records"]:
                    self.records[split][record["label"]].append(record)
        self.net, self.backbone = load_frozen_encoder(weights, self.device, WEIGHT_SHA256)
        if len(devices) > 1:
            self.net = nn.DataParallel(self.net, device_ids=devices).eval()
        self.train_transform, self.eval_transform = build_transforms()
        self.identity = {
            "stream": stream["digest"],
            "checkpoint_sha256": self.backbone["checkpoint_sha256"],
            "image_hashes_sha256": IMAGE_HASHES_DIGEST,
            "encoder_code_revision": self.backbone["code_revision"],
        }
        self.verified = set()

    def verify_split(self, split, first, stop):
        for label in range(first, stop):
            key = f"{split}/{self.class_ids[label]}"
            if key in self.verified:
                continue
            records = self.records[split][label]
            digest = hashlib.sha256()
            for record in records:
                relative = record["path"]
                digest.update(relative.encode("utf-8"))
                digest.update(bytes.fromhex(file_sha256(self.root / relative)))
            if {"count": len(records), "sha256": digest.hexdigest()} != self.expected_images[key]:
                raise ValueError(f"Image contents differ from the original seed-1 run: {key}")
            self.verified.add(key)

    @torch.inference_mode()
    def extract(self, split, first, stop):
        self.verify_split(split, first, stop)
        augment = split == "train"
        transform = self.train_transform if augment else self.eval_transform
        records = [record for group in self.records[split][first:stop] for record in group]
        dataset = SplitImages(self.root, records, transform, augment)
        batches = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                             num_workers=self.workers, pin_memory=self.device.type == "cuda")
        features, labels, ids = [], [], []
        for images, targets, paths in batches:
            values = self.net(images.to(self.device)).to(device="cpu", dtype=torch.float64)
            if (values.shape != (len(images), self.feature_dim) or not torch.isfinite(values).all()
                    or (values.norm(dim=1) <= 0).any()):
                raise ValueError("Expected finite, nonzero 512-dimensional HiViT features")
            features.append(nn.functional.normalize(values, dim=1))
            labels.append(targets)
            ids.extend(paths)
        return torch.cat(features), torch.cat(labels), ids
