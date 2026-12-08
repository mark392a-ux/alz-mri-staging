"""All experiment settings. Fix these BEFORE looking at any test result."""
from dataclasses import dataclass, asdict
import hashlib, json

# Fixed ordinal order (ImageFolder's alphabetical order would scramble severity).
CLASS_NAMES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
MODEL_NAMES = ["mobilenet_v2", "resnet18", "efficientnet_b0"]
DISPLAY = {"mobilenet_v2": "MobileNetV2", "resnet18": "ResNet-18",
           "efficientnet_b0": "EfficientNet-B0"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

@dataclass
class Config:
    data_root: str = "data"
    output_dir: str = "outputs"
    manifest: str = ""            # optional CSV: path,label,patient_id[,split]
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    split_seed: int = 42          # data partition; identical for every run
    val_frac: float = 0.15
    test_frac: float = 0.15       # only used if there is no official test set
    head_epochs: int = 5          # stage 1
    finetune_epochs: int = 25     # stage 2 maximum
    patience: int = 6             # early stopping (stage 2 / frozen-only)
    lr_head: float = 1e-3         # stage 1
    lr_head_ft: float = 1e-4      # stage 2 head
    lr_backbone: float = 1e-5     # stage 2 backbone
    weight_decay: float = 1e-2
    dropout: float = 0.2          # same head dropout for all architectures
    hflip: bool = False           # left-right flips alter anatomical laterality
    pretrained: bool = True
    bootstrap: int = 1000

@dataclass(frozen=True)
class Condition:
    name: str = "baseline"
    finetune: bool = True
    class_weights: bool = True
    augment: bool = True

# One factor changed at a time, relative to baseline.
ABLATIONS = [
    Condition("frozen_backbone", finetune=False),
    Condition("no_class_weights", class_weights=False),
    Condition("no_augmentation", augment=False),
]

def fingerprint(cfg, cond, split_id):
    """Identifies a run so that stale results are never silently reused."""
    d = asdict(cfg)
    for k in ("output_dir", "data_root", "num_workers", "manifest"):
        d.pop(k)
    d.update(asdict(cond)); d["split_id"] = split_id
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]
