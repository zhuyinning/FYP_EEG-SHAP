"""Step 15: Within-Subject Classification Performance Evaluation, Re-inference Audit,
Confusion Matrices, ROC Curves, and Precision-Recall Curves.

Evaluates Baseline and Selected checkpoints strictly on each patient's Testing
split (split == "test"), dynamically supporting any number of valid patients P >= 1.

Outputs saved to 15_performance_evaluation/.
"""
from importlib import import_module
from pathlib import Path
import math

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from chbmit_pipeline import BASE, plt, readcsv, savecsv, savejson
from week8_utils import (
    audit_predictions_and_keys,
    compute_full_metrics,
    input_fingerprints,
    load_predictions,
    load_split_info,
    load_week8_config,
    mean_sd_ddof1,
)

ds_mod = import_module("08_spectrogram_dataset")
cnn_mod = import_module("10_cnn_model")

CELLS = [
    ("clean", "clean", "A→A (Clean→Clean)", "#1f77b4"),
    ("clean", "contaminated", "A→B (Clean→Cont.)", "#ff7f0e"),
    ("contaminated", "clean", "B→A (Cont.→Clean)", "#2ca02c"),
    ("contaminated", "contaminated", "B→B (Cont.→Cont.)", "#d62728"),
]


def _load_ckpt_cpu(ckpt_path: Path, expected_transform: str, expected_outer: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_cfg = ckpt.get("input_config", {})
    if in_cfg.get("transform") != expected_transform:
        raise ValueError(f"Checkpoint {ckpt_path} transform={in_cfg.get('transform')} != {expected_transform}")
    if in_cfg.get("outer_config") != expected_outer:
        raise ValueError(f"Checkpoint {ckpt_path} outer_config={in_cfg.get('outer_config')} != {expected_outer}")
    model = cnn_mod.build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt


def reinfer_and_verify(cfg: dict, pred_rows: list, valid_patients: list, test_wids_by_pid: dict, split_hash: str) -> tuple:
    """Re-load all 4P checkpoints on CPU, re-infer ONLY on Testing split, and verify probabilities."""
    oc = cfg["outer_config"]
    tf = cfg["transform"]
    bsz = int(cfg["batch_size"])
    thr = float(cfg["threshold"])
    ce_none = nn.CrossEntropyLoss(reduction="none")

    pred_lookup = {
        (r["stage"], r["train_condition"], r["test_condition"], r["patient_id"], r["pair_id"]): r
        for r in pred_rows
    }

    ckpt_audit_rows = []
    max_prob_diff = 0.0
    loss_by_key = {}

    for pid in valid_patients:
        test_wids = test_wids_by_pid[pid]
        ds_clean = ds_mod.SpectrogramDataset(
            BASE / "07_tf_tensors", oc, tf, patients=[pid], mode="clean", window_ids=test_wids
        )
        ds_cont = ds_mod.SpectrogramDataset(
            BASE / "07_tf_tensors", oc, tf, patients=[pid], mode="contaminated", window_ids=test_wids
        )
        assert len(ds_clean) == len(test_wids)
        assert len(ds_cont) == 9 * len(test_wids)

        dl_clean = DataLoader(ds_clean, batch_size=bsz, shuffle=False, num_workers=0)
        dl_cont = DataLoader(ds_cont, batch_size=bsz, shuffle=False, num_workers=0)

        for stage in cfg["stages"]:
            ckpt_dir = BASE / cfg["checkpoint_dirs"][stage]
            for train_cond in cfg["train_conditions"]:
                ckpt_path = ckpt_dir / f"{pid}_{train_cond}.pt"
                model, ckpt = _load_ckpt_cpu(ckpt_path, tf, oc)
                assert ckpt["patient_id"] == pid
                assert ckpt["train_condition"] == train_cond
                assert ckpt["split_manifest_hash"] == split_hash
                assert set(ckpt.get("test_window_ids", [])) == test_wids, (
                    f"Checkpoint test_window_ids mismatch in {ckpt_path}"
                )
                use_bn = bool(ckpt["model_config"]["architecture"]["use_batchnorm"])

                p_max_diff = 0.0
                for test_cond, loader in [("clean", dl_clean), ("contaminated", dl_cont)]:
                    with torch.inference_mode():
                        for batch in loader:
                            x = batch["x"]
                            y = batch["y"]
                            assert list(x.shape[1:]) == list(cfg["input_shape"])
                            assert set(batch["window_id"]) <= test_wids
                            logits = model(x)
                            probs = torch.softmax(logits, dim=1)[:, 1].numpy().astype(np.float64)
                            losses = ce_none(logits, y).numpy().astype(np.float64)
                            for i in range(len(probs)):
                                pair_id = str(batch["pair_id"][i])
                                k = (stage, train_cond, test_cond, pid, pair_id)
                                rec = pred_lookup[k]
                                assert int(y[i].item()) == rec["y_true"]
                                diff = abs(float(probs[i]) - rec["p_ictal"])
                                p_max_diff = max(p_max_diff, diff)
                                max_prob_diff = max(max_prob_diff, diff)
                                if diff > 1e-6:
                                    raise ValueError(
                                        f"Re-inference mismatch for {k}: new={probs[i]} vs csv={rec['p_ictal']} (diff={diff})"
                                    )
                                assert int(probs[i] >= thr) == rec["y_pred"]
                                loss_by_key[k] = float(losses[i])

                ckpt_audit_rows.append(
                    {
                        "stage": stage,
                        "patient_id": pid,
                        "train_condition": train_cond,
                        "checkpoint": str(ckpt_path.relative_to(BASE)),
                        "experiment": str(ckpt.get("experiment", "")),
                        "best_epoch": int(ckpt.get("best_epoch", 0)),
                        "use_batchnorm": use_bn,
                        "input_transform": str(ckpt["input_config"]["transform"]),
                        "max_abs_prob_diff": p_max_diff,
                        "status": "PASS",
                    }
                )
        del ds_clean, ds_cont, dl_clean, dl_cont

    assert len(loss_by_key) == len(pred_rows), f"Re-inferred {len(loss_by_key)} != {len(pred_rows)}"
    return ckpt_audit_rows, loss_by_key, max_prob_diff


def verify_against_stage14(perf_rows: list) -> dict:
    """Cross-check Stage 15 metrics against Stage 14 cross_testing_results.csv."""
    s14_path = BASE / "14_model_evaluation" / "cross_testing_results.csv"
    s14_rows = readcsv(s14_path)
    s14_map = {
        (r["stage"], r["patient_id"], r["train_condition"], r["test_condition"]): r
        for r in s14_rows
    }
    max_float_err = 0.0
    checked = 0
    for r in perf_rows:
        k = (r["stage"], r["patient_id"], r["train_condition"], r["test_condition"])
        ref = s14_map[k]
        for ik in ("tn", "fp", "fn", "tp"):
            assert int(r[ik]) == int(ref[ik]), f"Stage 14 integer mismatch on {k} {ik}: {r[ik]} != {ref[ik]}"
        for fk in ("accuracy", "precision", "recall", "specificity", "macro_f1", "roc_auc"):
            if r[fk] == "" and ref[fk] == "":
                continue
            err = abs(float(r[fk]) - float(ref[fk]))
            max_float_err = max(max_float_err, err)
            assert err <= 1e-9, f"Stage 14 float mismatch on {k} {fk}: {r[fk]} vs {ref[fk]} (err={err})"
        checked += 1
    assert checked == len(perf_rows)
    return {
        "stage14_csv": str(s14_path.relative_to(BASE)),
        "rows_verified": checked,
        "integer_confusion_exact_match": True,
        "max_float_error_vs_stage14": max_float_err,
        "status": "PASS",
    }


def plot_stage_performance_figures(
    stage: str,
    fig_dir: Path,
    stage_perf: list,
    stage_curves: list,
    patients: list,
    dpi: int = 300,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_p = len(patients)

    for pid in patients:
        p_perf = [r for r in stage_perf if r["patient_id"] == pid]

        # 1a. Raw 2x2 Confusion Matrices
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6), constrained_layout=True)
        for idx, (tr_c, te_c, title, _) in enumerate(CELLS):
            ax = axes[idx // 2, idx % 2]
            row = [r for r in p_perf if r["train_condition"] == tr_c and r["test_condition"] == te_c][0]
            cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, f"{cm[i, j]}",
                        ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() * 0.55 else "#111111",
                    )
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Nonictal (0)", "Pred Ictal (1)"], fontsize=8.5)
            ax.set_yticklabels(["True Nonictal (0)", "True Ictal (1)"], fontsize=8.5)
            ax.set_title(
                f"{title}\nAcc={float(row['accuracy']):.3f}, F1={float(row['macro_f1']):.3f}, N={row['n_predictions']}",
                fontsize=9.0, fontweight="bold",
            )
        fig.suptitle(f"Step 15 ({stage}) | Patient {pid} Raw Confusion Matrices (Testing Split)", fontsize=11, fontweight="bold")
        fig.savefig(fig_dir / f"{pid}_confusion_raw.png", dpi=dpi)
        plt.close(fig)

        # 1b. Row-Normalized 2x2 Confusion Matrices
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.6), constrained_layout=True)
        for idx, (tr_c, te_c, title, _) in enumerate(CELLS):
            ax = axes[idx // 2, idx % 2]
            row = [r for r in p_perf if r["train_condition"] == tr_c and r["test_condition"] == te_c][0]
            cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]], dtype=np.float64)
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
            for i in range(2):
                if row_sums[i, 0] > 0:
                    assert abs(cm_norm[i].sum() - 1.0) < 1e-9
            ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, f"{cm_norm[i, j]:.3f}\n({int(cm[i, j])})",
                        ha="center", va="center", fontsize=10.5, fontweight="bold",
                        color="white" if cm_norm[i, j] > 0.55 else "#111111",
                    )
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Nonictal (0)", "Pred Ictal (1)"], fontsize=8.5)
            ax.set_yticklabels(["True Nonictal (0)", "True Ictal (1)"], fontsize=8.5)
            ax.set_title(
                f"{title}\nSens={float(row['recall']):.3f}, Spec={float(row['specificity']):.3f}",
                fontsize=9.0, fontweight="bold",
            )
        fig.suptitle(f"Step 15 ({stage}) | Patient {pid} Row-Normalized Confusion Matrices (Testing Split)", fontsize=11, fontweight="bold")
        fig.savefig(fig_dir / f"{pid}_confusion_normalized.png", dpi=dpi)
        plt.close(fig)

        # 2. ROC Curves
        fig, ax = plt.subplots(figsize=(6.8, 5.6), constrained_layout=True)
        for tr_c, te_c, lbl, col in CELLS:
            row = [r for r in p_perf if r["train_condition"] == tr_c and r["test_condition"] == te_c][0]
            pts = [
                c for c in stage_curves
                if c["curve_type"] == "roc" and c["patient_id"] == pid
                and c["train_condition"] == tr_c and c["test_condition"] == te_c
            ]
            xs = [float(c["x"]) for c in pts]
            ys = [float(c["y"]) for c in pts]
            ax.plot(xs, ys, color=col, lw=1.8, label=f"{lbl} (AUC={float(row['roc_auc']):.3f})")
            ax.scatter([float(row["fpr"])], [float(row["recall"])], color=col, edgecolor="#111111", s=45, zorder=5)
        ax.plot([0, 1], [0, 1], color="#777777", ls="--", lw=1.0, label="Chance (AUC=0.500)")
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
        ax.set_title(f"Step 15 ({stage}) | Patient {pid} ROC Curves (dots = thr 0.5)", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower right")
        ax.grid(alpha=0.3)
        fig.savefig(fig_dir / f"{pid}_roc_curves.png", dpi=dpi)
        plt.close(fig)

        # 3. PR Curves
        fig, ax = plt.subplots(figsize=(6.8, 5.6), constrained_layout=True)
        prev = None
        for tr_c, te_c, lbl, col in CELLS:
            row = [r for r in p_perf if r["train_condition"] == tr_c and r["test_condition"] == te_c][0]
            prev = int(row["n_pos"]) / int(row["n_predictions"])
            pts = [
                c for c in stage_curves
                if c["curve_type"] == "pr" and c["patient_id"] == pid
                and c["train_condition"] == tr_c and c["test_condition"] == te_c
            ]
            xs = [float(c["x"]) for c in pts]
            ys = [float(c["y"]) for c in pts]
            ax.plot(xs, ys, color=col, lw=1.8, label=f"{lbl} (AP={float(row['ap']):.3f})")
            ax.scatter([float(row["recall"])], [float(row["precision"])], color=col, edgecolor="#111111", s=45, zorder=5)
        if prev is not None:
            ax.axhline(prev, color="#777777", ls="--", lw=1.0, label=f"Prevalence Baseline ({prev:.3f})")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Recall (Sensitivity)")
        ax.set_ylabel("Precision")
        ax.set_title(f"Step 15 ({stage}) | Patient {pid} Precision-Recall Curves (dots = thr 0.5)", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left")
        ax.grid(alpha=0.3)
        fig.savefig(fig_dir / f"{pid}_pr_curves.png", dpi=dpi)
        plt.close(fig)

    # 4. Per-Patient Performance Summary (Accuracy, Macro-F1, ROC-AUC, AP)
    fig, axes = plt.subplots(2, 2, figsize=(max(9.6, 5.0 * n_p), 7.6), constrained_layout=True)
    x = np.arange(n_p)
    w = 0.19
    for ax, (mk, ttl) in zip(
        axes.ravel(),
        [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC"), ("ap", "Average Precision (AP)")],
    ):
        for c_i, (tr_c, te_c, lbl, col) in enumerate(CELLS):
            vals = [
                float([r for r in stage_perf if r["patient_id"] == pid and r["train_condition"] == tr_c and r["test_condition"] == te_c][0][mk])
                for pid in patients
            ]
            ax.bar(x + (c_i - 1.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Patient {p}" for p in patients], fontsize=9)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel(ttl)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(fontsize=7.8, loc="lower right")
    fig.suptitle(f"Step 15 ({stage}): Within-Subject Testing Performance Summary", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "per_patient_performance.png", dpi=dpi)
    plt.close(fig)

    # 5. Sensitivity vs Specificity Comparison (no SD error bars when P == 1)
    fig, ax = plt.subplots(figsize=(9.2, 5.0), constrained_layout=True)
    x_c = np.arange(len(CELLS))
    w_c = 0.34
    for idx, (mk, lbl, col) in enumerate([("recall", "Sensitivity (Recall)", "#e45756"), ("specificity", "Specificity", "#4c78a8")]):
        means, sds = [], []
        for c_i, (tr_c, te_c, _, _) in enumerate(CELLS):
            vals = [float(r[mk]) for r in stage_perf if r["train_condition"] == tr_c and r["test_condition"] == te_c]
            mu, sd, _ = mean_sd_ddof1(vals)
            means.append(mu)
            sds.append(0.0 if sd == "" else sd)
            if n_p > 1:
                ax.scatter([c_i + (idx - 0.5) * w_c] * len(vals), vals, color="#111111", s=22, zorder=5)
        yerr = sds if n_p > 1 else None
        bars = ax.bar(x_c + (idx - 0.5) * w_c, means, yerr=yerr, width=w_c, color=col, alpha=0.84, capsize=4 if n_p > 1 else 0, label=lbl)
        for bar, mv in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mv + 0.015, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x_c)
    ax.set_xticklabels([c[2] for c in CELLS], fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Rate")
    scope_lbl = f"Patient {patients[0]}" if n_p == 1 else f"{n_p}-Patient Mean ± SD"
    ax.set_title(f"Step 15 ({stage}): Sensitivity vs Specificity ({scope_lbl})", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(fig_dir / "sensitivity_specificity_comparison.png", dpi=dpi)
    plt.close(fig)


def main() -> None:
    cfg = load_week8_config()
    thr = float(cfg["threshold"])
    dpi = int(cfg["figure_dpi"])
    out_root = BASE / "15_performance_evaluation"
    out_root.mkdir(parents=True, exist_ok=True)

    valid_patients, test_wids_by_pid, _, s_audit = load_split_info(cfg)
    split_hash = s_audit["split_manifest_hash"]
    P = len(valid_patients)
    N = sum(len(v) for v in test_wids_by_pid.values())

    pred_rows = load_predictions(cfg)
    _, _, _, _, key_audit = audit_predictions_and_keys(pred_rows, cfg)
    assert key_audit["total_prediction_rows"] == 40 * N
    assert key_audit["clean_prediction_rows"] == 4 * N
    assert key_audit["contaminated_prediction_rows"] == 36 * N

    ckpt_audit_rows, loss_by_key, max_prob_diff = reinfer_and_verify(
        cfg, pred_rows, valid_patients, test_wids_by_pid, split_hash
    )

    perf_rows = []
    pr_rows = []
    curve_rows = []

    for stage in cfg["stages"]:
        for pid in valid_patients:
            for train_cond in cfg["train_conditions"]:
                for test_cond in ("clean", "contaminated"):
                    sub = [
                        r for r in pred_rows
                        if r["stage"] == stage and r["patient_id"] == pid
                        and r["train_condition"] == train_cond and r["test_condition"] == test_cond
                    ]
                    y_true = np.array([r["y_true"] for r in sub], dtype=np.int64)
                    p_ictal = np.array([r["p_ictal"] for r in sub], dtype=np.float64)
                    losses = np.array(
                        [loss_by_key[(stage, train_cond, test_cond, pid, r["pair_id"])] for r in sub],
                        dtype=np.float64,
                    )
                    m = compute_full_metrics(y_true, p_ictal, threshold=thr, losses=losses)
                    n_sources = len({r["window_id"] for r in sub})

                    perf_rows.append(
                        {
                            "stage": stage,
                            "patient_id": pid,
                            "train_condition": train_cond,
                            "test_condition": test_cond,
                            "n_sources": n_sources,
                            **m,
                        }
                    )
                    pr_rows.append(
                        {
                            "stage": stage,
                            "patient_id": pid,
                            "train_condition": train_cond,
                            "test_condition": test_cond,
                            "n_sources": n_sources,
                            "n_predictions": m["n_predictions"],
                            "positive_prevalence": float(m["n_pos"] / m["n_predictions"]),
                            "average_precision": m["ap"],
                            "precision_at_0.5": m["precision"],
                            "recall_at_0.5": m["recall"],
                            "ictal_f1_at_0.5": m["ictal_f1"],
                            "no_predicted_positives": m["no_predicted_positives"],
                        }
                    )

                    fpr_arr, tpr_arr, roc_thrs = roc_curve(y_true, p_ictal)
                    for idx_pt in range(len(fpr_arr)):
                        tv = float(roc_thrs[idx_pt])
                        curve_rows.append(
                            {
                                "stage": stage,
                                "patient_id": pid,
                                "train_condition": train_cond,
                                "test_condition": test_cond,
                                "curve_type": "roc",
                                "point_index": idx_pt,
                                "x": float(fpr_arr[idx_pt]),
                                "y": float(tpr_arr[idx_pt]),
                                "threshold": "" if not math.isfinite(tv) else tv,
                            }
                        )
                    prec_arr, rec_arr, pr_thrs = precision_recall_curve(y_true, p_ictal)
                    for idx_pt in range(len(prec_arr)):
                        tv = "" if idx_pt >= len(pr_thrs) else float(pr_thrs[idx_pt])
                        curve_rows.append(
                            {
                                "stage": stage,
                                "patient_id": pid,
                                "train_condition": train_cond,
                                "test_condition": test_cond,
                                "curve_type": "pr",
                                "point_index": idx_pt,
                                "x": float(rec_arr[idx_pt]),
                                "y": float(prec_arr[idx_pt]),
                                "threshold": tv,
                            }
                        )

    assert len(perf_rows) == 8 * P, f"Expected {8 * P} performance_by_patient rows, got {len(perf_rows)}"
    s14_check = verify_against_stage14(perf_rows)

    metric_keys = [
        "loss", "accuracy", "precision", "recall", "specificity",
        "ictal_f1", "macro_f1", "balanced_accuracy", "fpr", "fnr", "roc_auc", "ap",
    ]
    mean_std_rows = []
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for test_cond in ("clean", "contaminated"):
                sub = [
                    r for r in perf_rows
                    if r["stage"] == stage and r["train_condition"] == train_cond and r["test_condition"] == test_cond
                ]
                row = {
                    "stage": stage,
                    "train_condition": train_cond,
                    "test_condition": test_cond,
                    "n_patients": len(sub),
                }
                for mk in metric_keys:
                    mu, sd, nv = mean_sd_ddof1([r[mk] for r in sub])
                    row[f"{mk}_mean"] = mu
                    row[f"{mk}_sd"] = sd
                    row[f"{mk}_n_valid"] = nv
                mean_std_rows.append(row)

    pr_summary_rows = list(pr_rows)
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for test_cond in ("clean", "contaminated"):
                sub = [
                    r for r in pr_rows
                    if r["stage"] == stage and r["train_condition"] == train_cond and r["test_condition"] == test_cond
                ]
                for tag, pick in [("mean_patients", 0), ("sample_sd_ddof1", 1)]:
                    pr_summary_rows.append(
                        {
                            "stage": stage,
                            "patient_id": tag,
                            "train_condition": train_cond,
                            "test_condition": test_cond,
                            "n_sources": "",
                            "n_predictions": "",
                            "positive_prevalence": mean_sd_ddof1([r["positive_prevalence"] for r in sub])[pick],
                            "average_precision": mean_sd_ddof1([r["average_precision"] for r in sub])[pick],
                            "precision_at_0.5": mean_sd_ddof1([r["precision_at_0.5"] for r in sub])[pick],
                            "recall_at_0.5": mean_sd_ddof1([r["recall_at_0.5"] for r in sub])[pick],
                            "ictal_f1_at_0.5": mean_sd_ddof1([r["ictal_f1_at_0.5"] for r in sub])[pick],
                            "no_predicted_positives": "",
                        }
                    )

    savecsv(out_root / "performance_by_patient.csv", perf_rows)
    savecsv(out_root / "performance_mean_std.csv", mean_std_rows)
    savecsv(out_root / "precision_recall_metrics.csv", pr_summary_rows)
    savecsv(out_root / "curve_points.csv", curve_rows)

    for stage in cfg["stages"]:
        plot_stage_performance_figures(
            stage=stage,
            fig_dir=out_root / "figures" / stage,
            stage_perf=[r for r in perf_rows if r["stage"] == stage],
            stage_curves=[c for c in curve_rows if c["stage"] == stage],
            patients=valid_patients,
            dpi=dpi,
        )

    audit_payload = {
        "input_fingerprints_sha256": input_fingerprints(cfg, valid_patients),
        "key_and_manifest_audit": key_audit,
        "reinference_audit": {
            "total_predictions_reverified": len(pred_rows),
            "max_abs_prob_diff": max_prob_diff,
            "atol": 1e-6,
            "status": "PASS",
        },
        "stage14_cross_check": s14_check,
        "checkpoints": ckpt_audit_rows,
        "status": "PASS",
    }
    savejson(out_root / "evaluation_audit.json", audit_payload)
    print(
        f"[Step 15] PASS: P={P}, N={N} | max_reinfer_diff={max_prob_diff:.3e}, "
        f"max_stage14_diff={s14_check['max_float_error_vs_stage14']:.3e}"
    )
    print(f"Step 15 completed: {out_root}")


if __name__ == "__main__":
    main()
