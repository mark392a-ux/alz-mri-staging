"""Metrics, bootstrap intervals, timing."""
import time

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from config import CLASS_NAMES
from engine import DEVICE

K = list(range(len(CLASS_NAMES)))

@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, gts = [], []
    for x, y in loader:   # full precision, one pass: all metrics share these outputs
        probs.append(torch.softmax(model(x.to(DEVICE)).float(), 1).cpu().numpy())
        gts.append(y.numpy())
    return np.concatenate(gts), np.concatenate(probs)

def compute_metrics(y, probs):
    pred = probs.argmax(1)
    cm = confusion_matrix(y, pred, labels=K)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=K, zero_division=0)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i].sum() - tp
        tn = cm.sum() - tp - fp - fn
        per_class[name] = dict(
            precision=float(p[i]), sensitivity=float(r[i]), specificity=float(tn / (tn + fp)),
            f1=float(f[i]), support=int(n[i]),
            roc_auc=float(roc_auc_score(y == i, probs[:, i])),
            average_precision=float(average_precision_score(y == i, probs[:, i])))
    mean = lambda key: float(np.mean([c[key] for c in per_class.values()]))
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        precision=mean("precision"), recall=mean("sensitivity"),
        sensitivity=mean("sensitivity"), specificity=mean("specificity"),
        macro_f1=mean("f1"),
        weighted_f1=float(f1_score(y, pred, labels=K, average="weighted", zero_division=0)),
        macro_auc=mean("roc_auc"), macro_ap=mean("average_precision"),
        per_class=per_class, confusion_matrix=cm.tolist())

def report_text(y, probs):
    return classification_report(y, probs.argmax(1), labels=K, target_names=CLASS_NAMES,
                                 digits=4, zero_division=0)

def bootstrap_ci(y, probs, n_boot, seed=0):
    """Stratified image-level percentile bootstrap. Too narrow if slices share subjects."""
    rng = np.random.default_rng(seed)
    pred = probs.argmax(1)
    by_class = [np.where(y == i)[0] for i in K]
    scores = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(c, len(c)) for c in by_class])
        scores.append(f1_score(y[idx], pred[idx], labels=K, average="macro", zero_division=0))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]

@torch.no_grad()
def inference_ms(model, img_size, n=100, warmup=10):
    """Median single-image forward-pass latency (excludes image loading)."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=DEVICE)
    times = []
    for i in range(n + warmup):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))
