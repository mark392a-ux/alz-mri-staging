"""Models and two-stage training."""
import copy, os, random, time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def build_model(name, num_classes, dropout, pretrained=True):
    zoo = {"mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V1),
           "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
           "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1)}
    fn, weights = zoo[name]
    m = fn(weights=weights if pretrained else None)
    in_f = m.fc.in_features if name == "resnet18" else m.classifier[-1].in_features
    head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    if name == "resnet18":
        m.fc = head
    else:
        m.classifier = head
    return m.to(DEVICE)

def head_of(model):
    return model.fc if hasattr(model, "fc") else model.classifier

def target_layer(model):
    return model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]

def _split_params(model):
    # Select the head by object identity. Name matching on "fc" would also catch
    # EfficientNet's squeeze-excitation layers (fc1/fc2).
    head = list(head_of(model).parameters())
    ids = {id(p) for p in head}
    return [p for p in model.parameters() if id(p) not in ids], head

def _run_epoch(model, loader, criterion, optimizer=None, scaler=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if training and frozen:       # keep frozen BatchNorm statistics unchanged
        model.eval(); head_of(model).train()
    loss_sum, weight_sum, preds, gts = 0.0, 0.0, [], []
    use_amp = DEVICE.type == "cuda"
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; lower the learning rate.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer); scaler.update()
            # exact (weighted) mean over the epoch
            w = criterion.weight[y].sum().item() if criterion.weight is not None else len(y)
            loss_sum += loss.item() * w; weight_sum += w
            preds += logits.argmax(1).cpu().tolist(); gts += y.cpu().tolist()
    return (loss_sum / weight_sum, accuracy_score(gts, preds),
            f1_score(gts, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))

def class_weight_tensor(labels, k=4):
    counts = np.bincount(labels, minlength=k)
    if (counts == 0).any():
        raise ValueError("A class is absent from the training split")
    return torch.tensor(len(labels) / (k * counts), dtype=torch.float32, device=DEVICE)

def train_model(model, loaders, cfg, cond):
    """Returns best-validation-Macro-F1 model, history, summary. Never sees test."""
    weight = class_weight_tensor(loaders["train"].dataset.labels) if cond.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    backbone, head = _split_params(model)
    history, best = [], {"f1": -1.0, "state": None, "epoch": 0, "stage": ""}
    start = time.perf_counter()

    def stage(label, epochs, groups, frozen, early_stop):
        opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        stale, stage_best = 0, -1.0
        for _ in range(epochs):
            ep = len(history) + 1
            lr = opt.param_groups[-1]["lr"]
            tr = _run_epoch(model, loaders["train"], criterion, opt, scaler, frozen)
            va = _run_epoch(model, loaders["val"], criterion)
            sched.step()
            history.append(dict(epoch=ep, stage=label, lr_head=lr, train_loss=tr[0], train_acc=tr[1],
                                train_f1=tr[2], val_loss=va[0], val_acc=va[1], val_f1=va[2]))
            print(f"  [{label}] ep {ep:02d} train_loss {tr[0]:.4f} val_loss {va[0]:.4f} "
                  f"val_acc {va[1]:.4f} val_F1 {va[2]:.4f}", flush=True)
            if va[2] > best["f1"]:
                best.update(f1=va[2], epoch=ep, stage=label, state=copy.deepcopy(model.state_dict()))
            if va[2] > stage_best:
                stage_best, stale = va[2], 0
            else:
                stale += 1
            if early_stop and stale >= cfg.patience:
                print("  early stopping"); break

    for p in backbone:
        p.requires_grad_(False)
    head_group = [{"params": head, "lr": cfg.lr_head}]
    if cond.finetune:
        stage("head", cfg.head_epochs, head_group, frozen=True, early_stop=False)
        model.load_state_dict(best["state"])
        for p in backbone:
            p.requires_grad_(True)
        stage("finetune", cfg.finetune_epochs,
              [{"params": backbone, "lr": cfg.lr_backbone}, {"params": head, "lr": cfg.lr_head_ft}],
              frozen=False, early_stop=True)
    else:   # same maximum epoch budget as the two-stage condition
        stage("head", cfg.head_epochs + cfg.finetune_epochs, head_group, frozen=True, early_stop=True)

    model.load_state_dict(best["state"])
    summary = dict(train_time_s=time.perf_counter() - start, best_epoch=best["epoch"],
                   best_stage=best["stage"], val_macro_f1=best["f1"], epochs_run=len(history))
    return model, history, summary
