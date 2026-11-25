"""Strict official SARATR-X HiViT-Base encoder, without downstream random heads."""
import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch import nn
from .artifacts import file_sha256

REPO_ID = 'waterdisappear/SARATR-X'
WEIGHT_FILE = 'weight/186K_notest/checkpoint-600.pth'
WEIGHT_REVISION = '32cc9ecca6c33832579b189221841cc52e4d45e3'
WEIGHT_SHA256 = '19ecfde1f17b85cece5df7d51540c0809b2f238e7976d68758a645ca45ed46c7'
CODE_REVISION = '8f110555e32e5777034c5ab6729d23bcf9741936'


class FrozenGAP(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def features(self, images):
        tokens = self.backbone.forward_features(images)
        if tokens.ndim != 3 or not torch.isfinite(tokens).all():
            raise ValueError('Expected finite HiViT patch tokens')
        return tokens.mean(dim=1)

    def forward(self, images):
        return self.features(images)


def verify_vendor():
    root = Path(__file__).parent/'vendor'
    manifest = json.loads((root/'source.json').read_text(encoding='utf-8'))
    if manifest['commit'] != CODE_REVISION:
        raise ValueError('Official HiViT source revision differs')
    for name, record in manifest['files'].items():
        if file_sha256(root/name) != record['sha256']:
            raise ValueError(f'Official HiViT source hash differs: {name}')
    return manifest


def build_architecture():
    verify_vendor()
    from .vendor.hivit import HiViT
    net = HiViT(embed_dim=512, depths=[2,2,20], num_heads=8, stem_mlp_ratio=3.,
                in_chans=3, mlp_ratio=4., num_classes=0, ape=True, rpe=False,
                norm_layer=partial(nn.LayerNorm, eps=1e-6))
    # The checkpoint has no downstream fc_norm. Its 3584-D norm belongs to
    # multi-scale reconstruction, not the 512-D final token features.
    net.fc_norm = nn.Identity()
    net.head = nn.Identity()
    return net


def load_encoder_state(net, state):
    if not isinstance(state,dict): raise ValueError('Expected model state dictionary')
    mapped = {}
    for key,value in state.items():
        name=key.removeprefix('module.')
        if name in mapped: raise ValueError(f'Duplicate encoder key: {name}')
        mapped[name]=value
    required=net.state_dict()
    missing=sorted(set(required)-set(mapped))
    extra=sorted(set(mapped)-set(required))
    allowed={'mask_token','norm.weight','norm.bias'}
    unexpected=[k for k in extra if k not in allowed and not k.startswith(('decoder_','hogs2.','hogs3.','hogs4.'))]
    if missing or unexpected:
        raise ValueError(f'Incompatible HiViT checkpoint: missing={missing}; unexpected={unexpected}')
    for key,template in required.items():
        value=mapped[key]
        if not torch.is_tensor(value) or value.shape != template.shape:
            raise ValueError(f'Encoder shape mismatch: {key}')
        if not torch.isfinite(value).all(): raise ValueError(f'Nonfinite weight: {key}')
    net.load_state_dict({k:mapped[k] for k in required},strict=True)
    return {'loaded_keys':sorted(required),'ignored_reconstruction_keys':extra,'required_parameter_coverage':1.0}


def load_frozen_encoder(path, device, expected_sha256=None):
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing official HiViT weight: {path}; point --weights to the SARATR-X 186K_notest checkpoint-600.pth')
    digest=file_sha256(path)
    if digest != WEIGHT_SHA256 or (expected_sha256 is not None and digest != expected_sha256):
        raise ValueError('Official HiViT checkpoint SHA256 mismatch')
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    net=build_architecture()
    report=load_encoder_state(net,checkpoint['model'])
    report.update(architecture='official SARATR-X HiViT-Base', feature_dim=512,
                  feature_layer='GAP_before_fc_norm_and_head', code_revision=CODE_REVISION,
                  checkpoint_sha256=digest, checkpoint_epoch=checkpoint.get('epoch'),
                  pretrained_data_variant='186K_notest (publisher designation; upstream split not independently audited)',
                  official_source={'repo_id':REPO_ID,'filename':WEIGHT_FILE,'revision':WEIGHT_REVISION},
                  encoder_parameter_count=sum(p.numel() for p in net.parameters()), text_used=False)
    return FrozenGAP(net).to(device),report
