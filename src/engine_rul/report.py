"""Full analysis: model comparison, maintenance simulation, charts and a fleet health page."""

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import maintenance as mx  # noqa: E402
from .data import DATASET_INFO, DATASETS, SENSORS, load_test, load_train, split_units  # noqa: E402
from .models import MODEL_NAMES, RULModel, evaluate  # noqa: E402

REPORT_DIR = Path("reports")
DEFAULT_MODEL = "random_forest"
THRESHOLD, INTERVAL = mx.RED, 10
COLORS = {"linear": "#9aa5b1", "random_forest": "#2f6fdf", "gradient_boosting": "#e07a2f"}

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------- analysis steps

def compare_models(datasets=DATASETS, log=print) -> pd.DataFrame:
    rows = []
    for fd in datasets:
        train = load_train(fd)
        test, true_rul = load_test(fd)
        for name in MODEL_NAMES:
            model = RULModel.train(train, fd, name)
            rows.append(evaluate(model, test, true_rul))
            log(f"  {fd} {name:<18} RMSE {rows[-1]['rmse']:>6}")
            if name == DEFAULT_MODEL:
                model.save()
    return pd.DataFrame(rows)


def maintenance_study(dataset: str, log=print):
    """Train on 80% of engines, simulate both strategies on the held-out 20%."""
    train = load_train(dataset)
    fit, hold = split_units(train)
    model = RULModel.train(fit, dataset, DEFAULT_MODEL)
    pred = model.predict_all(hold)
    preds = hold.loc[pred.index, ["unit", "cycle", "RUL"]].assign(pred_RUL=pred)
    lives = hold.groupby("unit")["cycle"].max()
    safe_life = int(fit.groupby("unit")["cycle"].max().min())
    fixed = mx.fixed_interval(lives, safe_life)
    predictive = mx.predictive(preds, THRESHOLD, INTERVAL)
    sweep = mx.threshold_sweep(preds, interval=INTERVAL)
    log(f"  {dataset}: fixed uses {fixed.life_used_pct}% of life, "
        f"predictive {predictive.life_used_pct}% ({predictive.failures} failures)")
    return preds, fixed, predictive, sweep, model


# ----------------------------------------------------------------------- charts

def plot_sensors(train: pd.DataFrame, out: Path) -> Path:
    sensors = ["T30", "T50", "Ps30", "phi"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
    rul = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    sample = train[train["unit"] <= 30]
    for ax, s in zip(axes, sensors, strict=True):
        ax.scatter(rul[sample.index], sample[s], s=2, alpha=0.25, color="#2f6fdf")
        trend = train.groupby(rul.clip(upper=300) // 5 * 5)[s].mean()
        ax.plot(trend.index, trend.to_numpy(), color="#d62828", lw=1.8)
        ax.set_title(f"{s}: {SENSORS[s].split(' (')[0]}", fontsize=8)
        ax.set_xlabel("Cycles before failure")
        ax.invert_xaxis()
    fig.suptitle("Sensor drift as engines approach failure (FD001)", fontsize=10)
    return _save(fig, out)


def plot_pred_vs_true(model: RULModel, test, true_rul, out: Path) -> Path:
    pred = model.predict_latest(test).sort_index()
    truth = np.minimum(true_rul.loc[pred.index], model.cap)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.scatter(truth, pred, s=14, color="#2f6fdf", alpha=0.8)
    ax.plot([0, 130], [0, 130], color="#555", lw=1, ls="--")
    ax.set_xlabel("True RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(f"Predicted vs true RUL, {model.dataset} test engines")
    ax = axes[1]
    order = np.argsort(truth.to_numpy())
    ax.plot(truth.to_numpy()[order], color="#222", lw=1.5, label="True RUL")
    ax.plot(pred.to_numpy()[order], color="#2f6fdf", lw=1, marker="o", ms=2.5, label="Predicted")
    ax.set_xlabel("Test engines (sorted by true RUL)")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(frameon=False)
    ax.set_title("Prediction for each engine")
    return _save(fig, out)


def plot_trajectories(preds: pd.DataFrame, out: Path) -> Path:
    units = preds["unit"].unique()[:4]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
    for ax, u in zip(axes, units, strict=True):
        g = preds[preds["unit"] == u]
        ax.plot(g["cycle"], g["RUL"], color="#222", lw=1.5, label="True RUL (capped)")
        ax.plot(g["cycle"], g["pred_RUL"], color="#2f6fdf", lw=1, label="Predicted")
        ax.axhline(THRESHOLD, color="#d62828", lw=0.8, ls="--", label=f"Removal at {THRESHOLD}")
        ax.set_title(f"Held-out engine {u}")
        ax.set_xlabel("Cycle")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Predicted remaining life over each engine's whole life", fontsize=10)
    return _save(fig, out)


def plot_comparison(results: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    x = np.arange(len(DATASETS))
    for i, name in enumerate(MODEL_NAMES):
        r = results[results["model"] == name].set_index("dataset").loc[list(DATASETS)]
        for ax, metric in zip(axes, ["rmse", "phm_score"], strict=True):
            ax.bar(x + (i - 1) * 0.27, r[metric], width=0.27, color=COLORS[name],
                   label=name.replace("_", " "))
    axes[0].set_title("RMSE (cycles, lower is better)")
    axes[1].set_title("NASA PHM score (lower is better)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xticks(x, DATASETS)
    axes[0].legend(frameon=False)
    return _save(fig, out)


def plot_policy(sweep: pd.DataFrame, fixed: mx.PolicyResult, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(sweep["threshold"], sweep["life_used_pct"], marker="o", color="#2f6fdf",
            label="Predictive maintenance")
    ax.axhline(fixed.life_used_pct, color="#9aa5b1", ls="--",
               label=f"Fixed interval: {fixed.life_used_pct}% used, 0 failures")
    for _, r in sweep[sweep["failures"] > 0].iterrows():
        ax.annotate(f"{int(r.failures)} failure{'s' if r.failures > 1 else ''}",
                    (r.threshold, r.life_used_pct), textcoords="offset points", xytext=(-8, 9),
                    color="#d62828", fontsize=8)
    ax.set_ylim(top=max(103, sweep["life_used_pct"].max() + 4))
    ax.axvline(THRESHOLD, color="#d62828", lw=0.8, ls=":")
    ax.set_xlabel("Removal threshold: predicted RUL (cycles)")
    ax.set_ylabel("Engine life used before removal (%)")
    ax.set_title("Predictive vs fixed-interval maintenance (FD001 held-out engines)")
    ax.legend(frameon=False, loc="lower left")
    return _save(fig, out)


def plot_importance(model: RULModel, out: Path) -> Path:
    imp = pd.Series(model.model.feature_importances_, index=model.features.feature_names)
    top = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top.index, top.to_numpy(), color="#2f6fdf")
    ax.set_title("Most important features (random forest, FD001)")
    ax.set_xlabel("Importance")
    return _save(fig, out)


# ----------------------------------------------------------------------- fleet page

def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def fleet_health_page(model: RULModel, test: pd.DataFrame, true_rul: pd.Series,
                      metrics: dict, fixed, predictive, figs: dict, out: Path) -> Path:
    pred = model.predict_latest(test).sort_index()
    cycles = test.groupby("unit")["cycle"].max()
    fleet = pd.DataFrame({"cycles_flown": cycles, "pred_RUL": pred.round().astype(int),
                          "true_RUL": true_rul.loc[pred.index]})
    fleet["status"] = fleet["pred_RUL"].map(mx.status)
    fleet = fleet.sort_values("pred_RUL")
    counts = fleet["status"].value_counts()
    badge = {"Remove": "red", "Plan": "amber", "Serviceable": "green"}

    rows = "\n".join(
        f"<tr><td>ESN-{u:03d}</td><td>{r.cycles_flown}</td><td><b>{r.pred_RUL}</b></td>"
        f"<td>{r.true_RUL}</td><td><span class='b {badge[r.status]}'>{r.status}</span></td></tr>"
        for u, r in fleet.iterrows()
    )
    cards = [
        ("Engines monitored", len(fleet), ""),
        ("Remove now", counts.get("Remove", 0), "red"),
        ("Plan maintenance", counts.get("Plan", 0), "amber"),
        ("Serviceable", counts.get("Serviceable", 0), "green"),
        ("Prediction error (RMSE)", f"{metrics['rmse']} cycles", ""),
        ("Life used vs fixed interval", f"{predictive.life_used_pct}% vs {fixed.life_used_pct}%",
         ""),
    ]
    card_html = "".join(f"<div class='card {c}'><div class='v'>{html.escape(str(v))}</div>"
                        f"<div class='k'>{k}</div></div>" for k, v, c in cards)
    imgs = "".join(f"<figure><img src='{_img(p)}' alt='{html.escape(t)}'></figure>"
                   for t, p in figs.items())
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Engine Fleet Health Report</title>
<style>
body{{font-family:"Segoe UI",system-ui,sans-serif;margin:0;background:#f5f7fa;color:#1d2733}}
header{{background:#0f2540;color:#fff;padding:22px 36px}}
header h1{{margin:0;font-size:22px}} header p{{margin:4px 0 0;opacity:.75;font-size:13px}}
main{{padding:24px 36px;max-width:1200px;margin:auto}}
.cards{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:22px}}
.card{{background:#fff;border-radius:8px;padding:14px;box-shadow:0 1px 3px #0001;
border-top:4px solid #2f6fdf}}
.card.red{{border-color:#d62828}} .card.amber{{border-color:#f4a261}}
.card.green{{border-color:#2a9d8f}}
.v{{font-size:22px;font-weight:600}} .k{{font-size:12px;color:#5b6775;margin-top:4px}}
.grid{{display:grid;grid-template-columns:420px 1fr;gap:20px;align-items:start}}
table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px;border-radius:8px;
overflow:hidden;box-shadow:0 1px 3px #0001}}
th,td{{padding:6px 10px;text-align:left;border-bottom:1px solid #eef1f4;white-space:nowrap}}
th{{background:#e9eef5;position:sticky;top:0}}
.tbl{{max-height:820px;overflow:auto;border-radius:8px}}
.b{{padding:2px 8px;border-radius:10px;font-size:12px;color:#fff}}
.red{{background:#d62828}} .amber{{background:#f4a261}} .green{{background:#2a9d8f}}
.card.red,.card.amber,.card.green{{background:#fff}}
figure{{margin:0 0 16px;background:#fff;padding:10px;border-radius:8px;
box-shadow:0 1px 3px #0001}}
figure img{{width:100%}} .note{{font-size:12px;color:#5b6775}}
</style></head><body>
<header><h1>Engine Fleet Health Report</h1>
<p>Remaining useful life predicted from sensor data · NASA C-MAPSS {model.dataset}
({DATASET_INFO[model.dataset]}) · {model.model_name.replace('_', ' ')} model</p></header>
<main>
<div class="cards">{card_html}</div>
<div class="grid">
<div><h3>Fleet status</h3>
<p class="note">Remove: predicted RUL &le; {mx.RED} cycles · Plan: &le; {mx.AMBER} ·
True RUL is NASA's answer key, shown for comparison.</p>
<div class="tbl"><table><thead><tr><th>Engine</th><th>Cycles flown</th>
<th>Predicted RUL</th><th>True RUL</th><th>Status</th></tr></thead>
<tbody>{rows}</tbody></table></div></div>
<div><h3>Analysis</h3>{imgs}</div>
</div></main></body></html>"""
    out.write_text(page, encoding="utf-8")
    return out


# ----------------------------------------------------------------------- entry point

def build_report(report_dir: Path = REPORT_DIR, log=print) -> dict:
    figdir = report_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    log("Comparing models on all four datasets...")
    results = compare_models(log=log)

    log("Simulating maintenance strategies on held-out engines...")
    studies = {fd: maintenance_study(fd, log=log) for fd in DATASETS}
    policy_rows = []
    for fd, (_, fixed, pred, _, _) in studies.items():
        policy_rows += [{"dataset": fd, **fixed.as_dict()}, {"dataset": fd, **pred.as_dict()}]
    policy = pd.DataFrame(policy_rows)

    log("Drawing charts...")
    train = load_train("FD001")
    test, true_rul = load_test("FD001")
    model = RULModel.load("FD001", DEFAULT_MODEL)
    preds, fixed, predictive, sweep, _ = studies["FD001"]
    figs = {
        "Sensor drift": plot_sensors(train, figdir / "sensor_drift.png"),
        "Predicted vs true": plot_pred_vs_true(model, test, true_rul,
                                               figdir / "predicted_vs_true.png"),
        "Maintenance policy": plot_policy(sweep, fixed, figdir / "maintenance_policy.png"),
        "Engine trajectories": plot_trajectories(preds, figdir / "engine_trajectories.png"),
        "Model comparison": plot_comparison(results, figdir / "model_comparison.png"),
        "Feature importance": plot_importance(model, figdir / "feature_importance.png"),
    }
    metrics = results[(results.dataset == "FD001") & (results.model == DEFAULT_MODEL)].iloc[0]
    page = fleet_health_page(model, test, true_rul, metrics.to_dict(), fixed, predictive, figs,
                             report_dir / "fleet_health.html")

    summary = {"model_comparison": results.to_dict("records"),
               "maintenance": policy.to_dict("records"),
               "threshold": THRESHOLD, "inspection_interval": INTERVAL}
    (report_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (report_dir / "results.md").write_text(
        "## Model comparison (test set)\n\n" + results.to_markdown(index=False)
        + "\n\n## Maintenance strategies (held-out engines)\n\n"
        + policy.to_markdown(index=False) + "\n", encoding="utf-8")
    log(f"Report written to {page}")
    return summary
