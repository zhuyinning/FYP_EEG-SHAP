"""Stage 12: Within-Subject Baseline Model Training (E0) for Clean (A) and Contaminated (B) CNNs.

For each valid patient from Stage 11b:
  - Trains Model A (clean) and Model B (contaminated) synchronously using only
    that patient's Training and Validation splits (Testing is never touched).
  - Selects best_epoch >= min_epochs by minimum joint validation loss.
  - Saves CPU-portable checkpoints, training logs, convergence plots, and audit metadata.

Outputs saved to 12_baseline_training/.
"""
from __future__ import annotations

from pathlib import Path

from chbmit_pipeline import (
    BASE,
    get_valid_patients_from_split,
    load_split_audit,
    load_split_manifest,
    load_week7_config,
    plt,
    savecsv,
    savejson,
)
from week7_training import (
    build_patient_loaders,
    build_within_subject_audit,
    fit_patient_pair,
    get_experiment_config,
    resolve_device,
    runtime_metadata,
    save_checkpoint,
)

OUT_ROOT = BASE / "12_baseline_training"


def _series(rows: list, train_cond: str, eval_cond: str, split: str, metric: str):
    sub = [
        r for r in rows
        if r["train_condition"] == train_cond
        and r["evaluation_condition"] == eval_cond
        and r["split"] == split
    ]
    sub.sort(key=lambda r: int(r["epoch"]))
    return [int(r["epoch"]) for r in sub], [float(r[metric]) for r in sub]


def plot_patient_curves(patient_id: str, log_rows: list, best_epoch: int, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training & Validation Loss Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    for ax, tr_c, title in [
        (ax1, "clean", "Model A (Clean-Trained)"),
        (ax2, "contaminated", "Model B (Contaminated-Trained)"),
    ]:
        e, y_tr = _series(log_rows, tr_c, tr_c, "train", "loss")
        _, y_vc = _series(log_rows, tr_c, "clean", "validation", "loss")
        _, y_va = _series(log_rows, tr_c, "contaminated", "validation", "loss")
        ax.plot(e, y_tr, label="Train Loss", lw=1.8, color="#1f77b4")
        ax.plot(e, y_vc, label="Val Clean Loss", lw=1.8, color="#2ca02c")
        ax.plot(e, y_va, label="Val Cont. Loss", lw=1.8, color="#d62728")
        ax.axvline(best_epoch, color="#333333", ls="--", lw=1.2, label=f"Best Epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title(f"{title} — Loss", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Patient {patient_id}: Baseline (E0) Training and Validation Loss", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / f"{patient_id}_loss_curves.png", dpi=300)
    plt.close(fig)

    # 2. Training & Validation Accuracy Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    for ax, tr_c, title in [
        (ax1, "clean", "Model A (Clean-Trained)"),
        (ax2, "contaminated", "Model B (Contaminated-Trained)"),
    ]:
        e, y_tr = _series(log_rows, tr_c, tr_c, "train", "accuracy")
        _, y_vc = _series(log_rows, tr_c, "clean", "validation", "accuracy")
        _, y_va = _series(log_rows, tr_c, "contaminated", "validation", "accuracy")
        ax.plot(e, y_tr, label="Train Acc", lw=1.8, color="#1f77b4")
        ax.plot(e, y_vc, label="Val Clean Acc", lw=1.8, color="#2ca02c")
        ax.plot(e, y_va, label="Val Cont. Acc", lw=1.8, color="#d62728")
        ax.axvline(best_epoch, color="#333333", ls="--", lw=1.2, label=f"Best Epoch ({best_epoch})")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{title} — Accuracy", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Patient {patient_id}: Baseline (E0) Training and Validation Accuracy", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / f"{patient_id}_accuracy_curves.png", dpi=300)
    plt.close(fig)

    # 3. Macro-F1 Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    for ax, tr_c, title in [
        (ax1, "clean", "Model A (Clean-Trained)"),
        (ax2, "contaminated", "Model B (Contaminated-Trained)"),
    ]:
        e, y_tr = _series(log_rows, tr_c, tr_c, "train", "macro_f1")
        _, y_vc = _series(log_rows, tr_c, "clean", "validation", "macro_f1")
        _, y_va = _series(log_rows, tr_c, "contaminated", "validation", "macro_f1")
        ax.plot(e, y_tr, label="Train Macro-F1", lw=1.8, color="#1f77b4")
        ax.plot(e, y_vc, label="Val Clean Macro-F1", lw=1.8, color="#2ca02c")
        ax.plot(e, y_va, label="Val Cont. Macro-F1", lw=1.8, color="#d62728")
        ax.axvline(best_epoch, color="#333333", ls="--", lw=1.2, label=f"Best Epoch ({best_epoch})")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"{title} — Macro-F1", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Patient {patient_id}: Baseline (E0) Training and Validation Macro-F1", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / f"{patient_id}_macro_f1_curves.png", dpi=300)
    plt.close(fig)

    # 4. Clean vs Contaminated Convergence Comparison (Joint Validation Loss + Val Clean/Cont)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    e, j_vals = _series(log_rows, "clean", "clean", "validation", "joint_validation_loss")
    _, a_vc = _series(log_rows, "clean", "clean", "validation", "loss")
    _, a_va = _series(log_rows, "clean", "contaminated", "validation", "loss")
    _, b_vc = _series(log_rows, "contaminated", "clean", "validation", "loss")
    _, b_va = _series(log_rows, "contaminated", "contaminated", "validation", "loss")

    ax1.plot(e, [0.5 * (x + y) for x, y in zip(a_vc, a_va)], label="Model A Mean Val Loss (V_A)", lw=1.8, color="#1f77b4")
    ax1.plot(e, [0.5 * (x + y) for x, y in zip(b_vc, b_va)], label="Model B Mean Val Loss (V_B)", lw=1.8, color="#d62728")
    ax1.plot(e, j_vals, label="Joint Val Loss (J)", lw=2.2, color="#111111", ls="-.")
    ax1.axvline(best_epoch, color="#555555", ls="--", lw=1.2, label=f"Best Epoch ({best_epoch})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("Model A vs Model B Validation Loss", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="best")
    ax1.grid(alpha=0.3)

    _, a_f1_va = _series(log_rows, "clean", "contaminated", "validation", "macro_f1")
    _, b_f1_va = _series(log_rows, "contaminated", "contaminated", "validation", "macro_f1")
    _, a_f1_vc = _series(log_rows, "clean", "clean", "validation", "macro_f1")
    _, b_f1_vc = _series(log_rows, "contaminated", "clean", "validation", "macro_f1")
    ax2.plot(e, a_f1_vc, label="Model A -> Clean Val", lw=1.6, ls="--", color="#1f77b4")
    ax2.plot(e, a_f1_va, label="Model A -> Cont. Val", lw=2.0, color="#1f77b4")
    ax2.plot(e, b_f1_vc, label="Model B -> Clean Val", lw=1.6, ls="--", color="#d62728")
    ax2.plot(e, b_f1_va, label="Model B -> Cont. Val", lw=2.0, color="#d62728")
    ax2.axvline(best_epoch, color="#555555", ls="--", lw=1.2, label=f"Best Epoch ({best_epoch})")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Macro-F1")
    ax2.set_title("Clean vs Contaminated Validation Macro-F1", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="best")
    ax2.grid(alpha=0.3)

    fig.suptitle(f"Patient {patient_id}: Clean vs Contaminated Convergence Comparison (E0)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / f"{patient_id}_ab_convergence.png", dpi=300)
    plt.close(fig)


def main() -> None:
    w7_cfg = load_week7_config()
    split_audit_11b = load_split_audit()
    split_rows = load_split_manifest()
    valid_patients = get_valid_patients_from_split(split_audit_11b)
    split_hash = split_audit_11b["split_manifest_hash"]

    device, device_reason = resolve_device(w7_cfg["device"])
    e0_cfg = get_experiment_config(w7_cfg, "E0")

    ckpt_dir = OUT_ROOT / "checkpoints"
    log_dir = OUT_ROOT / "logs"
    fig_dir = OUT_ROOT / "figures"
    for d in (OUT_ROOT, ckpt_dir, log_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    audit = build_within_subject_audit(w7_cfg, split_manifest=split_rows, split_audit=split_audit_11b)
    savejson(OUT_ROOT / "split_audit.json", audit)

    summary_rows = []
    for pid in valid_patients:
        print(f"[Stage 12] Training Baseline E0 for Patient {pid} on {device}...")
        bundle = build_patient_loaders(pid, w7_cfg, split_manifest=split_rows, batch_size=e0_cfg["batch_size"])

        train_data = {
            "clean_ds": bundle["clean_ds"],
            "cont_ds": bundle["cont_ds"],
            "clean_ids": bundle["splits"]["train"]["clean_ids"],
            "aug_ids": bundle["splits"]["train"]["aug_ids"],
            "window_ids": bundle["splits"]["train"]["window_ids"],
        }
        val_data = {
            "clean_loader": bundle["val_clean_loader"],
            "cont_loader": bundle["val_cont_loader"],
            "window_ids": bundle["splits"]["validation"]["window_ids"],
        }

        res = fit_patient_pair(
            patient_id=pid,
            train_data=train_data,
            validation_data=val_data,
            experiment_config=e0_cfg,
            w7_cfg=w7_cfg,
            device=device,
        )

        # Save CPU-portable checkpoints for Model A (clean) and Model B (contaminated)
        test_wids = bundle["splits"]["test"]["window_ids"]
        save_checkpoint(
            path=ckpt_dir / f"{pid}_clean.pt",
            model=res["model_clean"],
            exp_cfg=e0_cfg,
            w7_cfg=w7_cfg,
            patient_id=pid,
            split_manifest_hash=split_hash,
            train_condition="clean",
            best_epoch=res["best_epoch"],
            best_validation_loss=res["best_val_loss_a"],
            channel_names=res["channel_names"],
            sample_x=res["sample_x_for_verify"],
            device=device,
            test_window_ids=test_wids,
        )
        save_checkpoint(
            path=ckpt_dir / f"{pid}_contaminated.pt",
            model=res["model_contaminated"],
            exp_cfg=e0_cfg,
            w7_cfg=w7_cfg,
            patient_id=pid,
            split_manifest_hash=split_hash,
            train_condition="contaminated",
            best_epoch=res["best_epoch"],
            best_validation_loss=res["best_val_loss_b"],
            channel_names=res["channel_names"],
            sample_x=res["sample_x_for_verify"],
            device=device,
            test_window_ids=test_wids,
        )

        savecsv(log_dir / f"{pid}_training_log.csv", res["log_rows"])
        plot_patient_curves(pid, res["log_rows"], res["best_epoch"], fig_dir)

        summary_rows.append(
            {
                "patient_id": pid,
                "experiment": "E0",
                "n_train_clean": res["n_train_source_windows"],
                "n_val_clean": res["n_val_source_windows"],
                "n_test_clean": len(test_wids),
                "best_epoch": res["best_epoch"],
                "stopping_epoch": res["stopping_epoch"],
                "best_joint_val_loss": round(res["best_joint_loss"], 6),
                "best_val_loss_a": round(res["best_val_loss_a"], 6),
                "best_val_loss_b": round(res["best_val_loss_b"], 6),
                "best_val_macro_f1": round(res["best_val_macro_f1"], 6),
                "train_val_loss_gap": round(res["train_val_loss_gap"], 6),
                "contaminated_coverage_ratio": res["contaminated_coverage_ratio"],
                "per_source_window_min_coverage": res["per_source_window_min_coverage"],
                "init_seed": res["init_seed"],
                "ckpt_clean": str((ckpt_dir / f"{pid}_clean.pt").relative_to(BASE)),
                "ckpt_contaminated": str((ckpt_dir / f"{pid}_contaminated.pt").relative_to(BASE)),
            }
        )
        print(
            f"  [{pid}] E0 done: best_ep={res['best_epoch']} (stop={res['stopping_epoch']}), "
            f"best_J={res['best_joint_loss']:.4f}, val_F1={res['best_val_macro_f1']:.4f}"
        )

    savecsv(OUT_ROOT / "baseline_summary.csv", summary_rows)
    savejson(
        OUT_ROOT / "run_config.json",
        {
            "stage": "12_baseline_training",
            "experiment": "E0",
            "experiment_config": e0_cfg,
            "week7_config": w7_cfg,
            "valid_patients": valid_patients,
            "split_manifest_hash": split_hash,
            "runtime": runtime_metadata(device, device_reason),
        },
    )
    print(f"Stage 12 completed: {OUT_ROOT} ({len(summary_rows)} patients, {2 * len(summary_rows)} checkpoints)")


if __name__ == "__main__":
    main()
