"""Stage 13: Within-Subject Convergence Optimization (Single-Variable E0-E4 per Patient).

For each valid patient from Stage 11b:
  - Reuses E0 results directly from Stage 12 (no duplicate E0 training).
  - Trains E1 (lr=0.0003), E2 (Adam), E3 (no BatchNorm), E4 (ReduceLROnPlateau)
    independently using only Training and Validation splits, with identical
    patient init_seed across E0-E4.
  - Selects the experiment with the lowest best_joint_val_loss (same Selected
    config for Model A and Model B). If E0 wins, reuses Stage 12 checkpoints.

Outputs saved to 13_convergence_optimization/.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from chbmit_pipeline import (
    BASE,
    get_valid_patients_from_split,
    load_split_audit,
    load_split_manifest,
    load_week7_config,
    plt,
    readcsv,
    savecsv,
    savejson,
)
from week7_training import (
    EXP_ORDER,
    build_patient_loaders,
    fit_patient_pair,
    get_experiment_config,
    resolve_device,
    runtime_metadata,
    save_checkpoint,
)

OUT_ROOT = BASE / "13_convergence_optimization"
STAGE12_ROOT = BASE / "12_baseline_training"


def _plot_patient_optimization(
    patient_id: str,
    exp_logs: dict,
    exp_summaries: list,
    best_exp: str,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"E0": "#1f77b4", "E1": "#ff7f0e", "E2": "#2ca02c", "E3": "#d62728", "E4": "#9467bd"}

    # 1. Joint Validation Loss Curves & Best Loss Bar Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    for exp in EXP_ORDER:
        rows = [
            r for r in exp_logs[exp]
            if r["train_condition"] == "clean"
            and r["evaluation_condition"] == "clean"
            and r["split"] == "validation"
        ]
        rows.sort(key=lambda r: int(r["epoch"]))
        ep = [int(r["epoch"]) for r in rows]
        jl = [float(r["joint_validation_loss"]) for r in rows]
        lw = 2.4 if exp == best_exp else 1.5
        lbl = f"{exp} (Selected)" if exp == best_exp else exp
        ax1.plot(ep, jl, lw=lw, color=colors[exp], label=lbl)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Joint Validation Loss (J)")
    ax1.set_title("Joint Validation Loss Trajectories", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.5, loc="best")
    ax1.grid(alpha=0.3)

    x = np.arange(len(EXP_ORDER))
    best_js = [float([r for r in exp_summaries if r["experiment"] == e][0]["best_joint_val_loss"]) for e in EXP_ORDER]
    bars = ax2.bar(x, best_js, color=[colors[e] for e in EXP_ORDER], alpha=0.86)
    for bar, e, val in zip(bars, EXP_ORDER, best_js):
        tag = f"{val:.4f}\n*" if e == best_exp else f"{val:.4f}"
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.01, tag, ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(EXP_ORDER)
    ax2.set_ylabel("Best Joint Validation Loss (Lower is Better)")
    ax2.set_title(f"Best Joint Val Loss (* = Selected: {best_exp})", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Patient {patient_id}: Convergence Optimization Comparison (E0–E4)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / f"{patient_id}_experiment_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Learning Rate Schedule Curves (E0 vs E1 vs E4)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), constrained_layout=True)
    for exp in ("E0", "E1", "E4"):
        rows_a = [
            r for r in exp_logs[exp]
            if r["train_condition"] == "clean" and r["split"] == "train"
        ]
        rows_a.sort(key=lambda r: int(r["epoch"]))
        ep = [int(r["epoch"]) for r in rows_a]
        lrs = [float(r["learning_rate"]) for r in rows_a]
        ax.plot(ep, lrs, marker="o", ms=3, lw=1.8, color=colors[exp], label=f"{exp} (Model A LR)")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate (log scale)")
    ax.set_title(f"Patient {patient_id}: Learning Rate Schedules (E0 / E1 / E4)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="best")
    ax.grid(alpha=0.3)
    fig.savefig(fig_dir / f"{patient_id}_lr_curves.png", dpi=300)
    plt.close(fig)


def main() -> None:
    w7_cfg = load_week7_config()
    split_audit_11b = load_split_audit()
    split_rows = load_split_manifest()
    valid_patients = get_valid_patients_from_split(split_audit_11b)
    split_hash = split_audit_11b["split_manifest_hash"]

    device, device_reason = resolve_device(w7_cfg["device"])

    ckpt_dir = OUT_ROOT / "checkpoints"
    log_dir = OUT_ROOT / "logs"
    fig_dir = OUT_ROOT / "figures"
    for d in (OUT_ROOT, ckpt_dir, log_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load Stage 12 E0 summary (must exist)
    base_summary_rows = readcsv(STAGE12_ROOT / "baseline_summary.csv")
    base_by_pid = {r["patient_id"]: r for r in base_summary_rows}

    all_opt_rows = []
    selected_by_patient = {}

    for pid in valid_patients:
        if pid not in base_by_pid:
            raise ValueError(f"Patient {pid} missing from Stage 12 baseline_summary.csv")
        e0_row = base_by_pid[pid]
        e0_log = readcsv(STAGE12_ROOT / "logs" / f"{pid}_training_log.csv")

        bundle = build_patient_loaders(pid, w7_cfg, split_manifest=split_rows)
        test_wids = bundle["splits"]["test"]["window_ids"]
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

        exp_logs = {"E0": e0_log}
        exp_results = {}
        p_opt_rows = [
            {
                "patient_id": pid,
                "experiment": "E0",
                "best_epoch": int(e0_row["best_epoch"]),
                "stopping_epoch": int(e0_row["stopping_epoch"]),
                "best_joint_val_loss": float(e0_row["best_joint_val_loss"]),
                "best_val_loss_a": float(e0_row["best_val_loss_a"]),
                "best_val_loss_b": float(e0_row["best_val_loss_b"]),
                "best_val_macro_f1": float(e0_row["best_val_macro_f1"]),
                "train_val_loss_gap": float(e0_row["train_val_loss_gap"]),
                "contaminated_coverage_ratio": float(e0_row["contaminated_coverage_ratio"]),
                "selected": False,
            }
        ]

        for exp_name in EXP_ORDER[1:]:
            exp_cfg = get_experiment_config(w7_cfg, exp_name)
            print(f"[Stage 13] Training {exp_name} for Patient {pid} on {device}...")
            res = fit_patient_pair(
                patient_id=pid,
                train_data=train_data,
                validation_data=val_data,
                experiment_config=exp_cfg,
                w7_cfg=w7_cfg,
                device=device,
            )
            exp_logs[exp_name] = res["log_rows"]
            exp_results[exp_name] = (exp_cfg, res)
            savecsv(log_dir / f"{pid}_{exp_name}_training_log.csv", res["log_rows"])

            p_opt_rows.append(
                {
                    "patient_id": pid,
                    "experiment": exp_name,
                    "best_epoch": res["best_epoch"],
                    "stopping_epoch": res["stopping_epoch"],
                    "best_joint_val_loss": round(res["best_joint_loss"], 6),
                    "best_val_loss_a": round(res["best_val_loss_a"], 6),
                    "best_val_loss_b": round(res["best_val_loss_b"], 6),
                    "best_val_macro_f1": round(res["best_val_macro_f1"], 6),
                    "train_val_loss_gap": round(res["train_val_loss_gap"], 6),
                    "contaminated_coverage_ratio": res["contaminated_coverage_ratio"],
                    "selected": False,
                }
            )
            print(
                f"  [{pid}] {exp_name} done: best_ep={res['best_epoch']} (stop={res['stopping_epoch']}), "
                f"best_J={res['best_joint_loss']:.4f}, val_F1={res['best_val_macro_f1']:.4f}"
            )

        # Select lowest best_joint_val_loss (deterministic tie-break by EXP_ORDER)
        best_row = min(
            p_opt_rows,
            key=lambda r: (float(r["best_joint_val_loss"]), EXP_ORDER.index(r["experiment"])),
        )
        best_exp = best_row["experiment"]
        for r in p_opt_rows:
            r["selected"] = (r["experiment"] == best_exp)

        dst_clean = ckpt_dir / f"{pid}_clean.pt"
        dst_cont = ckpt_dir / f"{pid}_contaminated.pt"
        reused = (best_exp == "E0")

        if reused:
            src_clean = STAGE12_ROOT / "checkpoints" / f"{pid}_clean.pt"
            src_cont = STAGE12_ROOT / "checkpoints" / f"{pid}_contaminated.pt"
            shutil.copy2(src_clean, dst_clean)
            shutil.copy2(src_cont, dst_cont)
            sel_cfg = get_experiment_config(w7_cfg, "E0")
        else:
            sel_cfg, sel_res = exp_results[best_exp]
            save_checkpoint(
                path=dst_clean,
                model=sel_res["model_clean"],
                exp_cfg=sel_cfg,
                w7_cfg=w7_cfg,
                patient_id=pid,
                split_manifest_hash=split_hash,
                train_condition="clean",
                best_epoch=sel_res["best_epoch"],
                best_validation_loss=sel_res["best_val_loss_a"],
                channel_names=sel_res["channel_names"],
                sample_x=sel_res["sample_x_for_verify"],
                device=device,
                test_window_ids=test_wids,
            )
            save_checkpoint(
                path=dst_cont,
                model=sel_res["model_contaminated"],
                exp_cfg=sel_cfg,
                w7_cfg=w7_cfg,
                patient_id=pid,
                split_manifest_hash=split_hash,
                train_condition="contaminated",
                best_epoch=sel_res["best_epoch"],
                best_validation_loss=sel_res["best_val_loss_b"],
                channel_names=sel_res["channel_names"],
                sample_x=sel_res["sample_x_for_verify"],
                device=device,
                test_window_ids=test_wids,
            )

        _plot_patient_optimization(pid, exp_logs, p_opt_rows, best_exp, fig_dir)
        all_opt_rows.extend(p_opt_rows)
        selected_by_patient[pid] = {
            "selected_experiment": best_exp,
            "reused_from_baseline": reused,
            "best_epoch": int(best_row["best_epoch"]),
            "stopping_epoch": int(best_row["stopping_epoch"]),
            "best_joint_val_loss": float(best_row["best_joint_val_loss"]),
            "best_val_macro_f1": float(best_row["best_val_macro_f1"]),
            "experiment_config": sel_cfg,
            "ckpt_clean": str(dst_clean.relative_to(BASE)),
            "ckpt_contaminated": str(dst_cont.relative_to(BASE)),
        }
        print(f"  [{pid}] SELECTED: {best_exp} (reused_from_baseline={reused}, best_J={best_row['best_joint_val_loss']:.4f})")

    savecsv(OUT_ROOT / "optimization_results.csv", all_opt_rows)
    savejson(
        OUT_ROOT / "best_hyperparameters.json",
        {
            "selection_criterion": "minimum best_joint_val_loss with epoch >= min_epochs",
            "valid_patients": valid_patients,
            "split_manifest_hash": split_hash,
            "per_patient": selected_by_patient,
        },
    )
    savejson(
        OUT_ROOT / "run_config.json",
        {
            "stage": "13_convergence_optimization",
            "experiments": list(EXP_ORDER),
            "week7_config": w7_cfg,
            "valid_patients": valid_patients,
            "split_manifest_hash": split_hash,
            "runtime": runtime_metadata(device, device_reason),
        },
    )
    print(f"Stage 13 completed: {OUT_ROOT} ({len(all_opt_rows)} experiment rows, {2 * len(valid_patients)} checkpoints)")


if __name__ == "__main__":
    main()
