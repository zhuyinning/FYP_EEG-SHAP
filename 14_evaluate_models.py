"""Stage 14: Within-Subject 4-Way Cross-Testing & Artifact-SNR Evaluation.

Strictly evaluates each patient's Baseline (Stage 12) and Selected (Stage 13)
checkpoints ONLY on that patient's held-out Testing split (split == "test").

Dynamic acceptance invariants (for P valid patients, N total test source windows):
  - 8P cross-testing rows
  - 36P artifact x SNR rows
  - 40N window prediction rows (4N clean + 36N contaminated)

Outputs saved to 14_model_evaluation/.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from chbmit_pipeline import (
    BASE,
    get_valid_patients_from_split,
    load_split_audit,
    load_split_manifest,
    load_week7_config,
    plt,
    readcsv,
    savecsv,
)
from week7_training import (
    ARTIFACT_TYPES,
    CONDITIONS_9,
    SNR_LEVELS,
    build_patient_loaders,
    compute_metrics,
    load_checkpoint,
    predict,
    resolve_device,
)

OUT_ROOT = BASE / "14_model_evaluation"
PRED_DIR = OUT_ROOT / "predictions"
FIG_DIR = OUT_ROOT / "figures"

STAGE_DIRS = {
    "baseline": BASE / "12_baseline_training" / "checkpoints",
    "selected": BASE / "13_convergence_optimization" / "checkpoints",
}


def _mean_sd(values: list):
    clean = [float(v) for v in values if v is not None and v != "" and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return "", ""
    mu = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1)) if n > 1 else ""
    return mu, sd


def _plot_stage_figures(stage_name: str, cross_rows: list, art_rows: list, patients: list, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_p = len(patients)
    cells = [
        ("clean", "clean", "A→A\n(Clean→Clean)", "#1f77b4"),
        ("clean", "contaminated", "A→B\n(Clean→Cont.)", "#ff7f0e"),
        ("contaminated", "clean", "B→A\n(Cont.→Clean)", "#2ca02c"),
        ("contaminated", "contaminated", "B→B\n(Cont.→Cont.)", "#d62728"),
    ]

    # 1. 4-Way Cross-Testing Bar Chart (Accuracy, Macro-F1, ROC-AUC, AP)
    fig, ax = plt.subplots(figsize=(10.2, 5.0), constrained_layout=True)
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC"), ("average_precision", "AP")]
    x = np.arange(len(cells))
    w = 0.19
    for m_i, (mk, mlbl) in enumerate(metrics):
        means, sds = [], []
        for tr_c, te_c, _, _ in cells:
            vals = [r[mk] for r in cross_rows if r["train_condition"] == tr_c and r["test_condition"] == te_c]
            mu, sd = _mean_sd(vals)
            means.append(0.0 if mu == "" else mu)
            sds.append(0.0 if sd == "" else sd)
        yerr = sds if n_p > 1 else None
        bars = ax.bar(x + (m_i - 1.5) * w, means, yerr=yerr, width=w, capsize=3 if n_p > 1 else 0, alpha=0.88, label=mlbl)
        for bar, mv in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mv + 0.015, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cells], fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    scope_lbl = f"Patient {patients[0]}" if n_p == 1 else f"{n_p}-Patient Equal-Weight Mean ± SD"
    ax.set_title(f"Stage 14 ({stage_name}): Within-Subject 4-Way Cross-Testing ({scope_lbl})", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", ncol=4, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(out_dir / "cross_testing_summary.png", dpi=300)
    plt.close(fig)

    # 2. Artifact x SNR Accuracy Heatmap (Model A vs Model B)
    snrs_plot = [5, 0, -5]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, tr_c, ttl in [(axes[0], "clean", "Model A (Clean-Trained)"), (axes[1], "contaminated", "Model B (Contaminated-Trained)")]:
        mat = np.zeros((len(ARTIFACT_TYPES), len(snrs_plot)), dtype=np.float64)
        for r_i, art in enumerate(ARTIFACT_TYPES):
            for c_i, snr in enumerate(snrs_plot):
                vals = [
                    r["accuracy"] for r in art_rows
                    if r["train_condition"] == tr_c and r["artifact_type"] == art and int(r["snr_db"]) == snr
                ]
                mu, _ = _mean_sd(vals)
                mat[r_i, c_i] = 0.0 if mu == "" else mu
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        for r_i in range(len(ARTIFACT_TYPES)):
            for c_i in range(len(snrs_plot)):
                v = mat[r_i, c_i]
                ax.text(c_i, r_i, f"{v:.3f}", ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if v > 0.62 else "#111111")
        ax.set_xticks(range(len(snrs_plot)))
        ax.set_xticklabels([f"{s:+d} dB" for s in snrs_plot])
        ax.set_yticks(range(len(ARTIFACT_TYPES)))
        ax.set_yticklabels([a.upper() for a in ARTIFACT_TYPES])
        ax.set_xlabel("SNR Level (Weak → Strong)")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, label="Test Accuracy")
    fig.suptitle(f"Stage 14 ({stage_name}): Artifact × SNR Test Accuracy ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(out_dir / "artifact_snr_heatmap.png", dpi=300)
    plt.close(fig)


def main() -> None:
    w7_cfg = load_week7_config()
    split_audit = load_split_audit()
    split_rows = load_split_manifest(verify_hash=True)
    valid_patients = get_valid_patients_from_split(split_audit)
    split_hash = split_audit["split_manifest_hash"]
    window_time_meta = {
        (str(r["patient_id"]), str(r["window_id"])): (
            int(r["start_sample"]),
            int(r["stop_sample"]),
            float(r.get("start_seconds", int(r["start_sample"]) / 256.0)),
            float(r.get("stop_seconds", int(r["stop_sample"]) / 256.0)),
        )
        for r in split_rows
    }
    thr = float(w7_cfg["threshold"])
    # Unify final inference device to CPU so Stage 14 and Stage 15 re-inference match bit-for-bit
    device = torch.device("cpu")

    best_hp = json.loads((BASE / "13_convergence_optimization" / "best_hyperparameters.json").read_text(encoding="utf-8"))

    for d in (OUT_ROOT, PRED_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cross_rows = []
    art_snr_rows = []
    robustness_rows = []
    export_pred_rows = []
    total_test_source_windows = 0

    # Load and release one patient's Dataset at a time to keep memory bounded for multi-patient runs
    for pid in valid_patients:
        bundle = build_patient_loaders(pid, w7_cfg, split_manifest=split_rows)
        w_tr = set(bundle["splits"]["train"]["window_ids"])
        w_va = set(bundle["splits"]["validation"]["window_ids"])
        test_wids_set = set(bundle["splits"]["test"]["window_ids"])
        assert test_wids_set.isdisjoint(w_tr) and test_wids_set.isdisjoint(w_va), f"Test leakage for {pid}"
        assert len(bundle["test_clean_loader"].dataset) == len(test_wids_set)
        assert len(bundle["test_cont_loader"].dataset) == 9 * len(test_wids_set)
        total_test_source_windows += len(test_wids_set)

        rec_map = bundle["index_info"]["record_ids"]
        ev_map = bundle["index_info"]["event_ids"]

        for stage_name in ("baseline", "selected"):
            ckpt_root = STAGE_DIRS[stage_name]
            reused_flag = (
                bool(best_hp["per_patient"][pid]["reused_from_baseline"])
                if stage_name == "selected"
                else False
            )

            eval_cache = {}
            for train_cond in ("clean", "contaminated"):
                ckpt_path = ckpt_root / f"{pid}_{train_cond}.pt"
                model, ckpt = load_checkpoint(ckpt_path, device=device)
                assert ckpt["patient_id"] == pid, f"Checkpoint patient mismatch: {ckpt['patient_id']} != {pid}"
                assert ckpt["split_manifest_hash"] == split_hash, f"Split hash mismatch in {ckpt_path}"
                assert set(ckpt.get("test_window_ids", [])) == test_wids_set, (
                    f"Checkpoint test_window_ids mismatch in {ckpt_path}"
                )
                exp_name = str(ckpt["experiment"])

                for test_cond, loader in [
                    ("clean", bundle["test_clean_loader"]),
                    ("contaminated", bundle["test_cont_loader"]),
                ]:
                    out = predict(model, loader, device)
                    assert set(out["patient_id"]) == {pid}
                    assert set(out["window_id"]) <= test_wids_set, f"Non-test window evaluated for {pid}"

                    m = compute_metrics(out["y_true"], out["p_ictal"], out["losses"], threshold=thr)
                    eval_cache[(train_cond, test_cond)] = m

                    c_row = {
                        "stage": stage_name,
                        "patient_id": pid,
                        "experiment": exp_name,
                        "train_condition": train_cond,
                        "test_condition": test_cond,
                        "n_samples": m["n_samples"],
                        "tn": m["tn"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "tp": m["tp"],
                        "loss": m["loss"],
                        "accuracy": m["accuracy"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "specificity": m["specificity"],
                        "macro_f1": m["macro_f1"],
                        "roc_auc": "" if m["roc_auc"] is None else m["roc_auc"],
                        "average_precision": "" if m["average_precision"] is None else m["average_precision"],
                        "reused_from_baseline": reused_flag,
                    }
                    cross_rows.append(c_row)

                    y_preds = (out["p_ictal"] >= thr).astype(np.int64)
                    rel_ckpt = str(ckpt_path.relative_to(BASE))
                    for idx_row in range(len(out["y_true"])):
                        wid = out["window_id"][idx_row]
                        snr_raw = out["snr_db"][idx_row]
                        snr_str = "" if not math.isfinite(snr_raw) else int(round(snr_raw))
                        st_samp, sp_samp, st_sec, sp_sec = window_time_meta[(pid, wid)]
                        export_pred_rows.append(
                            {
                                "stage": stage_name,
                                "patient_id": pid,
                                "experiment": exp_name,
                                "split": "test",
                                "checkpoint": rel_ckpt,
                                "train_condition": train_cond,
                                "test_condition": test_cond,
                                "record_id": rec_map[(pid, wid)],
                                "window_id": wid,
                                "event_id": ev_map.get((pid, wid), ""),
                                "start_sample": st_samp,
                                "stop_sample": sp_samp,
                                "start_seconds": st_sec,
                                "stop_seconds": sp_sec,
                                "pair_id": out["pair_id"][idx_row],
                                "artifact_type": out["artifact_type"][idx_row],
                                "snr_db": snr_str,
                                "y_true": int(out["y_true"][idx_row]),
                                "y_pred": int(y_preds[idx_row]),
                                "p_ictal": float(out["p_ictal"][idx_row]),
                                "loss": float(out["losses"][idx_row]),
                                "reused_from_baseline": reused_flag,
                            }
                        )

                    if test_cond == "contaminated":
                        art_arr = np.asarray(out["artifact_type"])
                        snr_arr = np.asarray([int(round(v)) for v in out["snr_db"]], dtype=np.int64)
                        for art, snr in CONDITIONS_9:
                            mask = (art_arr == art) & (snr_arr == snr)
                            sub_m = compute_metrics(out["y_true"][mask], out["p_ictal"][mask], out["losses"][mask], threshold=thr)
                            a_row = {
                                "stage": stage_name,
                                "patient_id": pid,
                                "experiment": exp_name,
                                "train_condition": train_cond,
                                "artifact_type": art,
                                "snr_db": snr,
                                "n_samples": sub_m["n_samples"],
                                "tn": sub_m["tn"],
                                "fp": sub_m["fp"],
                                "fn": sub_m["fn"],
                                "tp": sub_m["tp"],
                                "loss": sub_m["loss"],
                                "accuracy": sub_m["accuracy"],
                                "precision": sub_m["precision"],
                                "recall": sub_m["recall"],
                                "specificity": sub_m["specificity"],
                                "macro_f1": sub_m["macro_f1"],
                                "roc_auc": "" if sub_m["roc_auc"] is None else sub_m["roc_auc"],
                                "average_precision": "" if sub_m["average_precision"] is None else sub_m["average_precision"],
                            }
                            art_snr_rows.append(a_row)

            for train_cond in ("clean", "contaminated"):
                mc = eval_cache[(train_cond, "clean")]
                ma = eval_cache[(train_cond, "contaminated")]
                robustness_rows.append(
                    {
                        "stage": stage_name,
                        "patient_id": pid,
                        "train_condition": train_cond,
                        "clean_accuracy": mc["accuracy"],
                        "cont_accuracy": ma["accuracy"],
                        "accuracy_drop_pp": 100.0 * (mc["accuracy"] - ma["accuracy"]),
                        "clean_macro_f1": mc["macro_f1"],
                        "cont_macro_f1": ma["macro_f1"],
                        "macro_f1_drop_pp": 100.0 * (mc["macro_f1"] - ma["macro_f1"]),
                        "clean_roc_auc": "" if mc["roc_auc"] is None else mc["roc_auc"],
                        "cont_roc_auc": "" if ma["roc_auc"] is None else ma["roc_auc"],
                        "clean_ap": "" if mc["average_precision"] is None else mc["average_precision"],
                        "cont_ap": "" if ma["average_precision"] is None else ma["average_precision"],
                    }
                )

        del bundle
        gc.collect()

    for stage_name in ("baseline", "selected"):
        stage_cross = [r for r in cross_rows if r["stage"] == stage_name]
        stage_art = [r for r in art_snr_rows if r["stage"] == stage_name]
        _plot_stage_figures(stage_name, stage_cross, stage_art, valid_patients, FIG_DIR / stage_name)

    # Patient-level equal-weight Mean +/- Sample SD summary (SD blank when P == 1)
    metric_cols = ["loss", "accuracy", "precision", "recall", "specificity", "macro_f1", "roc_auc", "average_precision"]
    mean_std_rows = []
    for stage_name in ("baseline", "selected"):
        for tr_c in ("clean", "contaminated"):
            for te_c in ("clean", "contaminated"):
                sub = [
                    r for r in cross_rows
                    if r["stage"] == stage_name and r["train_condition"] == tr_c and r["test_condition"] == te_c
                ]
                row = {
                    "stage": stage_name,
                    "train_condition": tr_c,
                    "test_condition": te_c,
                    "n_patients": len(sub),
                }
                for mk in metric_cols:
                    mu, sd = _mean_sd([r[mk] for r in sub])
                    row[f"{mk}_mean"] = mu
                    row[f"{mk}_sd"] = sd
                mean_std_rows.append(row)

    # Dynamic acceptance assertions (P patients, N total test source windows)
    P = len(valid_patients)
    N = total_test_source_windows
    assert len(cross_rows) == 8 * P, f"Expected {8 * P} cross-testing rows, got {len(cross_rows)}"
    assert len(art_snr_rows) == 36 * P, f"Expected {36 * P} artifact_snr rows, got {len(art_snr_rows)}"
    assert len(export_pred_rows) == 40 * N, f"Expected {40 * N} prediction rows, got {len(export_pred_rows)}"

    savecsv(OUT_ROOT / "cross_testing_results.csv", cross_rows)
    savecsv(OUT_ROOT / "artifact_snr_results.csv", art_snr_rows)
    savecsv(OUT_ROOT / "robustness_summary.csv", robustness_rows)
    savecsv(OUT_ROOT / "mean_std_summary.csv", mean_std_rows)
    savecsv(PRED_DIR / "window_predictions.csv", export_pred_rows)

    # Reload prediction CSV and verify exact count & split == "test"
    reloaded = readcsv(PRED_DIR / "window_predictions.csv")
    assert len(reloaded) == 40 * N
    assert all(r["split"] == "test" for r in reloaded)

    print(
        f"[Stage 14] PASS: P={P} patients, N={N} test source windows | "
        f"{len(cross_rows)} cross-test rows, {len(art_snr_rows)} artifact_snr rows, "
        f"{len(export_pred_rows)} prediction rows"
    )
    print(f"Stage 14 completed: {OUT_ROOT}")


if __name__ == "__main__":
    main()
