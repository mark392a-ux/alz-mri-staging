"""Grad-CAM (Selvaraju et al., 2017). A qualitative tool, not clinical evidence."""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from config import CLASS_NAMES, DISPLAY, IMAGENET_MEAN, IMAGENET_STD
from engine import DEVICE, target_layer

def gradcam(model, x):
    """x: (3,H,W). Returns heatmap (H,W) in [0,1] for the predicted class."""
    model.eval()
    store = {}
    handle = target_layer(model).register_forward_hook(lambda m, i, o: store.update(a=o))
    try:
        with torch.enable_grad():
            inp = x[None].to(DEVICE).requires_grad_(True)  # works with frozen backbones
            logits = model(inp)
            idx = int(logits.argmax(1))
            grad = torch.autograd.grad(logits[0, idx], store["a"])[0]
    finally:
        handle.remove()
    cam = F.relu((grad.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    conf = float(torch.softmax(logits.detach().float(), 1)[0, idx])
    return cam.detach().cpu().numpy(), idx, conf

def to_image(x):
    img = x.numpy().transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img, 0, 1)

def select_examples(y, probs, seed=0, per_class=1):
    """Random (not hand-picked) correct and incorrect examples for each true class."""
    rng = np.random.default_rng(seed)
    pred, chosen = probs.argmax(1), []
    for correct in (True, False):
        for c in range(len(CLASS_NAMES)):
            pool = np.where((y == c) & ((pred == y) == correct))[0]
            if len(pool):
                chosen += rng.choice(pool, min(per_class, len(pool)), replace=False).tolist()
            else:
                print(f"  no {'correct' if correct else 'incorrect'} example for {CLASS_NAMES[c]}")
    return chosen

def detail_figure(model, dataset, indices, tag, path):
    fig, axes = plt.subplots(len(indices), 3, figsize=(7.16, 2.35 * len(indices)), squeeze=False)
    for row, i in enumerate(indices):
        x, y = dataset[i]
        cam, pred, conf = gradcam(model, x)
        img = to_image(x)
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"True: {CLASS_NAMES[y]}")
        axes[row, 1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[row, 1].set_title("Grad-CAM")
        axes[row, 2].imshow(img)
        axes[row, 2].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        axes[row, 2].set_title(f"Pred: {CLASS_NAMES[pred]} ({conf:.2f})\n"
                               f"{'correct' if pred == y else 'INCORRECT'}")
    fig.suptitle(tag)
    fig.tight_layout()
    fig.savefig(path, dpi=300); plt.close(fig)

def comparison_figure(loaded, dataset, indices, path):
    """Same test images for every model."""
    cols = 1 + len(loaded)
    fig, axes = plt.subplots(len(indices), cols, figsize=(7.16, 2.1 * len(indices)), squeeze=False)
    for row, i in enumerate(indices):
        x, y = dataset[i]
        img = to_image(x)
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"True: {CLASS_NAMES[y]}", fontsize=7)
        for col, (name, model) in enumerate(loaded.items(), 1):
            cam, pred, _ = gradcam(model, x)
            axes[row, col].imshow(img)
            axes[row, col].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[row, col].set_title(f"{DISPLAY[name]}\nPred: {CLASS_NAMES[pred]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300); plt.close(fig)
