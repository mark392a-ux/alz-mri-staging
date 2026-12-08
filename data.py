"""Discovery, integrity checks, duplicate reporting, splitting, loading."""
import hashlib, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_norm = lambda s: "".join(c for c in s.lower() if c.isalnum())
LABELS = {_norm(c): i for i, c in enumerate(CLASS_NAMES)}

def _scan_class_dirs(folder):
    dirs = {_norm(d.name): d for d in folder.iterdir() if d.is_dir()}
    if not set(LABELS) <= set(dirs):
        return None
    rows = []
    for key, label in LABELS.items():
        files = sorted(p for p in dirs[key].rglob("*") if p.suffix.lower() in EXTS)
        if not files:
            raise ValueError(f"No images in {dirs[key]}")
        rows += [(str(p), label) for p in files]
    return rows

def discover(root):
    """Finds train/+test/ or four class folders, at any depth. Refuses ambiguity."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Data root not found: {root.resolve()}")
    candidates = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    split_roots, flat_roots = [], []
    for c in candidates:
        subs = {d.name.lower(): d for d in c.iterdir() if d.is_dir()}
        if "train" in subs and "test" in subs and _scan_class_dirs(subs["train"]):
            split_roots.append((c, subs))
        elif c.name.lower() not in ("train", "test") and _scan_class_dirs(c):
            flat_roots.append(c)
    if len(split_roots) + len(flat_roots) != 1:
        raise ValueError("Expected exactly one dataset layout; found "
                         f"{[str(s[0]) for s in split_roots] + [str(f) for f in flat_roots]}."
                         " Point --data-root at the one you intend to use.")
    if split_roots:
        base, subs = split_roots[0]
        rows = []
        for split in ("train", "test"):
            found = _scan_class_dirs(subs[split])
            if found is None:
                raise ValueError(f"{subs[split]} lacks the four class folders")
            rows += [(p, y, split) for p, y in found]
        print(f"Layout: official train/test under {base}")
    else:
        rows = [(p, y, "pool") for p, y in _scan_class_dirs(flat_roots[0])]
        print(f"Layout: class folders under {flat_roots[0]} (script creates splits)")
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    df["patient_id"] = ""
    return df

def read_manifest(csv_path, root):
    df = pd.read_csv(csv_path, dtype={"patient_id": str})
    need = {"path", "label", "patient_id"}
    if not need <= set(df.columns) or df["patient_id"].isna().any():
        raise ValueError(f"Manifest needs complete columns {sorted(need)}")
    df["path"] = [p if Path(p).is_absolute() else str(Path(root) / p) for p in df["path"]]
    unknown = [x for x in df["label"].unique() if _norm(str(x)) not in LABELS]
    if unknown:
        raise ValueError(f"Unknown labels in manifest: {unknown}")
    df["label"] = [LABELS[_norm(str(x))] for x in df["label"]]
    if "split" not in df.columns:
        df["split"] = "pool"
    return df[["path", "label", "split", "patient_id"]]

def inspect_images(df, metrics_dir):
    """Drops unreadable files (reported) and hashes decoded pixels."""
    hashes, thumbs, bad, keep = [], [], [], []
    for i, p in enumerate(df["path"]):
        try:
            with Image.open(p) as im:
                g = im.convert("L")
                hashes.append(hashlib.sha256(str(g.size).encode() + g.tobytes()).hexdigest())
                t = np.asarray(g.resize((32, 32)), dtype=np.float32).ravel()
                t -= t.mean()
                thumbs.append(t / (np.linalg.norm(t) + 1e-8))
            keep.append(i)
        except Exception as e:   # corrupted / truncated / missing
            bad.append({"path": p, "error": repr(e)})
        if (i + 1) % 1000 == 0:
            print(f"  inspected {i + 1}/{len(df)}")
    pd.DataFrame(bad, columns=["path", "error"]).to_csv(metrics_dir / "corrupted_images.csv", index=False)
    print(f"Unreadable images excluded: {len(bad)}")
    df = df.iloc[keep].reset_index(drop=True)
    df["hash"] = hashes
    return df, np.stack(thumbs)

def handle_duplicates(df, thumbs, metrics_dir):
    df["_row"] = np.arange(len(df))
    dup = df[df.duplicated("hash", keep=False)].sort_values("hash")
    dup[["hash", "path", "label", "split"]].to_csv(metrics_dir / "exact_duplicates.csv", index=False)
    conflicts = set(df.groupby("hash")["label"].nunique().loc[lambda s: s > 1].index)
    test_hashes = set(df.loc[df.split == "test", "hash"])
    # The official test set is preserved; contaminating non-test copies are removed.
    drop = (df.split != "test") & (df.hash.isin(test_hashes) | df.hash.isin(conflicts))
    print(f"Exact-duplicate files: {len(dup)} | label-conflicting hashes: {len(conflicts)} | "
          f"non-test images removed: {int(drop.sum())}")
    df = df[~drop].reset_index(drop=True)
    thumbs = thumbs[df.pop("_row").values]
    # Official test vs the rest: near-duplicate REPORT only (adjacent slices look alike).
    te, tr = np.where(df.split == "test")[0], np.where(df.split != "test")[0]
    if len(te) and len(tr):
        sim = thumbs[te] @ thumbs[tr].T
        best = sim.argmax(1)
        near = [{"test_path": df.path[i], "train_path": df.path[tr[j]], "correlation": float(s)}
                for i, j, s in zip(te, best, sim.max(1)) if s > 0.98]
        pd.DataFrame(near, columns=["test_path", "train_path", "correlation"]).to_csv(
            metrics_dir / "near_duplicates_train_test.csv", index=False)
        print(f"Test images with a near-duplicate (r>0.98) outside test: {len(near)}/{len(te)}")
    return df

def _group_ids(df):
    """Union-find: images sharing a pixel hash OR a patient ID stay together."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for h, pid in zip(df.hash, df.patient_id):
        if pid:
            parent[find("h" + h)] = find("p" + pid)
        else:
            find("h" + h)
    return pd.factorize(np.array([find("h" + h) for h in df.hash], dtype=object))[0]

def _holdout(df, idx, frac, seed):
    k = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    keep, held = next(sgkf.split(idx, df.label.values[idx], df.group.values[idx]))
    return idx[keep], idx[held]

def make_splits(df, cfg, metrics_dir):
    df = df.sort_values("path").reset_index(drop=True)
    df["group"] = _group_ids(df)
    if set(df.split) <= {"train", "val", "test"} and {"train", "val", "test"} <= set(df.split):
        print("Using the splits supplied in the manifest")
    else:
        pool = np.where(df.split != "test")[0]
        if not (df.split == "test").any():
            pool, test = _holdout(df, pool, cfg.test_frac, cfg.split_seed)
            df.loc[test, "split"] = "test"
        train, val = _holdout(df, pool, cfg.val_frac, cfg.split_seed)
        df.loc[train, "split"] = "train"
        df.loc[val, "split"] = "val"
    # Leakage assertions
    for col in ("group", "hash", "patient_id"):
        sub = df[df[col] != ""] if col == "patient_id" else df
        leaked = sub.groupby(col)["split"].nunique().gt(1).sum()
        if leaked:
            raise RuntimeError(f"{leaked} '{col}' values cross splits. Fix the data/manifest.")
    dist = pd.crosstab(df.split, df.label).reindex(columns=range(4), fill_value=0)
    dist.columns = CLASS_NAMES
    print("\nClass distribution:\n", dist.to_string(), "\n")
    if (dist == 0).any().any():
        raise RuntimeError("A split is missing a class; metrics would be undefined.")
    dist.to_csv(metrics_dir / "class_distribution.csv")
    df[["path", "label", "split", "patient_id", "hash"]].to_csv(
        metrics_dir / "split_manifest.csv", index=False)
    if not (df.patient_id != "").all():
        print("WARNING: no patient IDs. This is IMAGE-LEVEL validation only; "
              "slices of one subject may be in several splits.\n")
    root_free = "".join(sorted(f"{Path(p).parent.name}/{Path(p).name}:{s}:{y};"
                               for p, s, y in zip(df.path, df.split, df.label)))
    return df, hashlib.sha256(root_free.encode()).hexdigest()[:12]

def prepare(cfg, metrics_dir):
    df = read_manifest(cfg.manifest, cfg.data_root) if cfg.manifest else discover(cfg.data_root)
    df, thumbs = inspect_images(df, metrics_dir)
    return make_splits(handle_duplicates(df, thumbs, metrics_dir), cfg, metrics_dir)

# ---------- loading ----------
class PadToSquare:
    """Keeps aspect ratio (source slices are typically not square)."""
    def __call__(self, im):
        side = max(im.size)
        return ImageOps.pad(im, (side, side), color=(0, 0, 0))

def build_transform(cfg, train):
    ops = [PadToSquare(), transforms.Resize((cfg.img_size, cfg.img_size))]
    if train:
        if cfg.hflip:
            ops.append(transforms.RandomHorizontalFlip())
        ops.append(transforms.RandomAffine(10, translate=(0.05, 0.05), scale=(0.95, 1.05)))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)

class MRIDataset(Dataset):
    """Each instance owns its transform, so splits cannot overwrite each other."""
    def __init__(self, frame, transform):
        self.paths, self.labels = frame.path.tolist(), frame.label.tolist()
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), self.labels[i]

def _seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s); np.random.seed(s)

def make_loaders(df, cfg, seed, augment):
    loaders = {}
    for split in ("train", "val", "test"):
        is_train = split == "train"
        ds = MRIDataset(df[df.split == split], build_transform(cfg, is_train and augment))
        loaders[split] = DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=is_train, num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(seed),
            drop_last=is_train and len(ds) % cfg.batch_size == 1)  # BatchNorm safety
    return loaders
