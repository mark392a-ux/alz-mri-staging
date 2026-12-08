"""Entry point:  python main.py --data-root data --output-dir outputs"""
import argparse, json, platform
from pathlib import Path

import numpy as np
import torch
import torchvision
import sklearn

import data, report
from config import ABLATIONS, CLASS_NAMES, DISPLAY, MODEL_NAMES, Condition, Config, fingerprint
from engine import DEVICE, build_model, set_seed, train_model
from evaluate import bootstrap_ci, compute_metrics, inference_ms, predict, report_text
from gradcam import comparison_figure, detail_figure, select_examples

SUBDIRS = ["models", "figures", "confusion_matrices", "gradcam", "roc_curves",
           "training_logs", "metrics", "tables"]

def parse_args():
    d = Config()
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", default=d.data_root)
    a.add_argument("--output-dir", default=d.output_dir)
    a.add_argument("--manifest", default="", help="CSV path,label,patient_id[,split]")
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2025])
    a.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    a.add_argument("--ablation-models", nargs="*", default=["resnet18"], choices=MODEL_NAMES)
    a.add_argument("--batch-size", type=int, default=d.batch_size)
    a.add_argument("--head-epochs", type=int, default=d.head_epochs)
    a.add_argument("--finetune-epochs", type=int, default=d.finetune_epochs)
    a.add_argument("--num-workers", type=int, default=d.num_workers)
    a.add_argument("--img-size", type=int, default=d.img_size)
    a.add_argument("--hflip", action="store_true")
    a.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    a.add_argument("--prepare-only", action="store_true", help="check data, then stop")
    return a.parse_args()

def run_one(name, seed, cond, df, split_id, cfg, out):
    run_id = f"{cond.name}__{name}__seed{seed}"
    result_path = out / "metrics" / f"{run_id}.json"
    fp = fingerprint(cfg, cond, split_id)
    if result_path.exists() and (out / "metrics" / f"{run_id}.npz").exists():
        old = json.loads(result_path.read_text())
        if old["fingerprint"] != fp:
            raise RuntimeError(f"{result_path} was produced with different settings or data. "
                               "Use a new --output-dir.")
        print(f"Skipping completed run {run_id}")
        return
    print(f"\n{'=' * 60}\n{run_id}\n{'=' * 60}")
    set_seed(seed)   # before head initialisation, so run order does not matter
    loaders = data.make_loaders(df, cfg, seed, cond.augment)
    model = build_model(name, len(CLASS_NAMES), cfg.dropout, cfg.pretrained)
    params = sum(p.numel() for p in model.parameters())
    model, history, summary = train_model(model, loaders, cfg, cond)
    torch.save(model.state_dict(), out / "models" / f"{run_id}.pt")
    (out / "training_logs" / f"{run_id}.json").write_text(json.dumps(history, indent=2))

    y, probs = predict(model, loaders["test"])   # test touched once, after selection
    test = compute_metrics(y, probs)
    text = report_text(y, probs)
    print(text)
    (out / "metrics" / f"{run_id}_report.txt").write_text(text)
    paths = np.array(loaders["test"].dataset.paths)
    np.savez_compressed(out / "metrics" / f"{run_id}.npz", y=y, probs=probs, paths=paths)
    result = dict(condition=cond.name, model=name, seed=seed, fingerprint=fp, params=params,
                  inference_ms=inference_ms(model, cfg.img_size), device=str(DEVICE),
                  test=test, macro_f1_ci=bootstrap_ci(y, probs, cfg.bootstrap), **summary)
    result_path.write_text(json.dumps(result, indent=2))  # written last = run complete

def make_outputs(df, cfg, args, out):
    runs = []
    wanted = [(Condition(), m) for m in args.models]
    wanted += [(c, m) for c in ABLATIONS for m in args.ablation_models]
    for cond, m in wanted:
        for s in args.seeds:
            runs.append(json.loads((out / "metrics" / f"{cond.name}__{m}__seed{s}.json").read_text()))
    frame = report.individual_runs(runs)
    report.tables(frame, out / "tables")
    report.bar_charts(frame, out / "figures")

    loaded, first_preds = {}, None
    test_ds = data.make_loaders(df, cfg, 0, False)["test"].dataset
    for m in args.models:
        mine = [r for r in runs if r["model"] == m and r["condition"] == "baseline"]
        ids = [f"baseline__{m}__seed{s}" for s in args.seeds]
        histories = {s: json.loads((out / "training_logs" / f"{i}.json").read_text())
                     for s, i in zip(args.seeds, ids)}
        preds = []
        for i in ids:
            z = np.load(out / "metrics" / f"{i}.npz")
            preds.append((z["y"], z["probs"]))
        report.training_curves(m, histories, out / "figures")
        report.confusion_figure(m, mine, out / "confusion_matrices")
        report.roc_pr_figures(m, preds, out / "roc_curves")
        # Grad-CAM always uses the FIRST seed (pre-specified, not the best on test)
        model = build_model(m, len(CLASS_NAMES), cfg.dropout, pretrained=False)
        model.load_state_dict(torch.load(out / "models" / f"{ids[0]}.pt", map_location=DEVICE))
        loaded[m] = model
        y, probs = preds[0]
        first_preds = first_preds or (y, probs)
        detail_figure(model, test_ds, select_examples(y, probs), DISPLAY[m],
                      out / "gradcam" / f"gradcam_{m}.png")
    # Shared images: correct/incorrect as judged by the first listed model
    comparison_figure(loaded, test_ds, select_examples(*first_preds),
                      out / "gradcam" / "gradcam_comparison.png")

def main():
    args = parse_args()
    if len(args.seeds) < 3:
        print("WARNING: fewer than 3 seeds; do not report these results in a paper.")
    missing = set(args.ablation_models) - set(args.models)
    if missing:
        raise SystemExit(f"--ablation-models must be a subset of --models: {missing}")
    cfg = Config(data_root=args.data_root, output_dir=args.output_dir, manifest=args.manifest,
                 batch_size=args.batch_size, head_epochs=args.head_epochs,
                 finetune_epochs=args.finetune_epochs, num_workers=args.num_workers,
                 img_size=args.img_size, hflip=args.hflip, pretrained=not args.no_pretrained)
    if cfg.head_epochs < 1:
        raise SystemExit("--head-epochs must be at least 1")
    out = Path(cfg.output_dir)
    for s in SUBDIRS:
        (out / s).mkdir(parents=True, exist_ok=True)
    env = dict(python=platform.python_version(), torch=torch.__version__,
               torchvision=torchvision.__version__, sklearn=sklearn.__version__,
               numpy=np.__version__,
               device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    (out / "metrics" / "run_config.json").write_text(
        json.dumps(dict(args=vars(args), config=vars(cfg), environment=env), indent=2))
    print("Environment:", env)

    df, split_id = data.prepare(cfg, out / "metrics")
    print("Split ID:", split_id)
    if args.prepare_only:
        return
    for m in args.models:
        for s in args.seeds:
            run_one(m, s, Condition(), df, split_id, cfg, out)
    for cond in ABLATIONS:
        for m in args.ablation_models:
            for s in args.seeds:
                run_one(m, s, cond, df, split_id, cfg, out)
    make_outputs(df, cfg, args, out)
    print(f"\nDone. Everything is in {out.resolve()}")

if __name__ == "__main__":
    main()
