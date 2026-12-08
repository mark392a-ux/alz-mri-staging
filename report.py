"""Aggregation across seeds, tables and figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from config import CLASS_NAMES, DISPLAY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})

COLUMNS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1", "macro_auc": "AUC",
           "specificity": "Specificity", "params": "Parameters",
           "train_time_s": "Training Time (s)", "inference_ms": "Inference (ms)"}

def _save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)

def individual_runs(runs):
    rows = []
    for r in runs:
        row = {"condition": r["condition"], "model": r["model"], "seed": r["seed"],
               "val_macro_f1": r["val_macro_f1"], "best_epoch": r["best_epoch"],
               "macro_f1_ci_low": r["macro_f1_ci"][0], "macro_f1_ci_high": r["macro_f1_ci"][1]}
        row.update({k: r["test"].get(k, r.get(k)) for k in COLUMNS})
        for cls, vals in r["test"]["per_class"].items():
            for k in ("f1", "sensitivity", "specificity", "roc_auc"):
                row[f"{cls}_{k}"] = vals[k]
        rows.append(row)
    return pd.DataFrame(rows)

def _fmt(values, key):
    m = values.mean()
    sd = values.std(ddof=1) if len(values) > 1 else None
    if key == "params":
        return f"{int(m):,}"
    d = 1 if key == "train_time_s" else 2 if key == "inference_ms" else 4
    return f"{m:.{d}f}" if sd is None else f"{m:.{d}f} ± {sd:.{d}f}"

def _write_table(table, stem):
    table.to_csv(stem.with_suffix(".csv"), index=False)
    cells = [list(table.columns)] + table.astype(str).values.tolist()
    md = ["| " + " | ".join(row) + " |" for row in cells]
    md.insert(1, "|" + "---|" * len(table.columns))
    stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: s.replace("_", r"\_").replace("±", r"$\pm$")
    body = [" & ".join(esc(c) for c in row) + r" \\" for row in cells]
    tex = ([r"\begin{tabular}{" + "l" * len(table.columns) + "}", r"\hline", body[0], r"\hline"]
           + body[1:] + [r"\hline", r"\end{tabular}"])
    stem.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

def tables(df, outdir):
    df.to_csv(outdir / "individual_runs.csv", index=False)
    for stem, sub, keys in (("model_comparison", df[df.condition == "baseline"], ["model"]),
                            ("ablation_study", df, ["model", "condition"])):
        if stem == "ablation_study":
            if not (df.condition != "baseline").any():
                continue
            sub = df[df.model.isin(df[df.condition != "baseline"].model)]
        rows = []
        for key, g in sub.groupby(keys, sort=False):
            key = key if isinstance(key, tuple) else (key,)
            row = {"Model": DISPLAY[key[0]]}
            if len(key) > 1:
                row["Condition"] = key[1]
            row["Seeds"] = len(g)
            row.update({label: _fmt(g[k], k) for k, label in COLUMNS.items()})
            rows.append(row)
        table = pd.DataFrame(rows)
        _write_table(table, outdir / stem)
        print(f"\n{stem} (mean ± SD over seeds):\n{table.to_string(index=False)}")
    cls_cols = [c for c in df.columns if c.split("_")[0] in CLASS_NAMES]
    df.groupby(["condition", "model"])[cls_cols].agg(["mean", "std"]).T.to_csv(
        outdir / "per_class_summary.csv")

def training_curves(model, histories, outdir):
    specs = [(("train_loss", "val_loss"), "Loss"), (("val_acc",), "Validation accuracy"),
             (("val_f1",), "Validation Macro-F1")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    for ax, (keys, title) in zip(axes, specs):
        for n, (seed, h) in enumerate(histories.items()):
            for key, style in zip(keys, ("-", "--")):
                ax.plot([e["epoch"] for e in h], [e[key] for e in h], style, color=f"C{n}",
                        lw=1, label=f"seed {seed} {key.split('_')[0] if len(keys) > 1 else ''}")
        first_ft = next((e["epoch"] for e in next(iter(histories.values()))
                         if e["stage"] == "finetune"), None)
        if first_ft:
            ax.axvline(first_ft - 0.5, color="grey", ls=":", lw=1)
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=5)
    fig.suptitle(f"{DISPLAY[model]} (dotted line: backbone unfrozen)")
    fig.tight_layout()
    _save(fig, outdir / f"curves_{model}")

def confusion_figure(model, runs, outdir):
    cms = np.array([r["test"]["confusion_matrix"] for r in runs], dtype=float)
    norm = (cms / cms.sum(2, keepdims=True)).mean(0)
    mean_counts = cms.mean(0)
    labels = np.array([[f"{norm[i, j]:.2f}\n({mean_counts[i, j]:.1f})" for j in range(4)]
                       for i in range(4)])
    short = ["Non", "VeryMild", "Mild", "Moderate"]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    sns.heatmap(norm, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1,
                xticklabels=short, yticklabels=short, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True",
           title=f"{DISPLAY[model]}: row fraction (mean count), n={len(runs)} seeds")
    _save(fig, outdir / f"cm_{model}")

def roc_pr_figures(model, preds, outdir):
    """preds: list of (y, probs), one per seed."""
    grid = np.linspace(0, 1, 501)
    fig_r, ax_r = plt.subplots(figsize=(3.5, 3.2))
    fig_p, ax_p = plt.subplots(figsize=(3.5, 3.2))
    for c, name in enumerate(CLASS_NAMES):
        tprs, aucs, aps = [], [], []
        for y, p in preds:
            fpr, tpr, _ = roc_curve(y == c, p[:, c])
            tprs.append(np.interp(grid, fpr, tpr)); aucs.append(auc(fpr, tpr))
            prec, rec, _ = precision_recall_curve(y == c, p[:, c])
            aps.append(-np.sum(np.diff(rec) * prec[:-1]))
            ax_p.step(rec, prec, where="post", color=f"C{c}", lw=0.8, alpha=0.7)
        ax_r.plot(grid, np.mean(tprs, 0), color=f"C{c}", label=f"{name} ({np.mean(aucs):.3f})")
        ax_p.plot([], [], color=f"C{c}", label=f"{name} (AP {np.mean(aps):.3f})")
    ax_r.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax_r.set(xlabel="False positive rate", ylabel="True positive rate",
             title=f"{DISPLAY[model]} ROC (mean over seeds)")
    ax_p.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02),
             title=f"{DISPLAY[model]} precision-recall (each seed)")
    ax_r.legend(); ax_p.legend()
    _save(fig_r, outdir / f"roc_{model}")
    _save(fig_p, outdir / f"pr_{model}")

def bar_charts(df, outdir):
    metrics = ["accuracy", "macro_f1", "weighted_f1", "macro_auc"]
    def plot(sub, group, title, name):
        order = list(dict.fromkeys(sub[group]))
        fig, ax = plt.subplots(figsize=(7.16, 3.0))
        width = 0.8 / len(order)
        for i, g in enumerate(order):
            part = sub[sub[group] == g][metrics]
            ax.bar(np.arange(len(metrics)) + i * width, part.mean(), width,
                   yerr=part.std(ddof=1) if len(part) > 1 else None, capsize=2,
                   label=DISPLAY.get(g, g))
        ax.set_xticks(np.arange(len(metrics)) + width * (len(order) - 1) / 2,
                      [COLUMNS[m] for m in metrics])
        ax.set(ylim=(0, 1.05), title=title, ylabel="Test score (error bars: SD)")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        _save(fig, outdir / name)
    plot(df[df.condition == "baseline"], "model", "Main model comparison", "model_comparison")
    for model in df[df.condition != "baseline"].model.unique():
        plot(df[df.model == model], "condition", f"Ablation: {DISPLAY[model]}", f"ablation_{model}")
