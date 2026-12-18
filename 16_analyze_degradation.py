"""Step 16: Within-Subject Accuracy & Multi-Metric Degradation Under Artifact Pollution.

Groups by patient_id (supporting P >= 1 valid patients from Stage 11b), computes
16 contaminated condition groups per (stage, patient_id, train_condition),
Model B vs Model A robustness comparisons, and -5 dB vs +5 dB SNR contrasts.

Outputs saved to 16_accuracy_degradation/.
"""
from pathlib import Path
import numpy as np

from chbmit_pipeline import BASE, plt, savecsv
from week8_utils import (
    ARTIFACTS_ORDERED,
    SNR_ORDERED_WEAK_TO_STRONG,
    audit_predictions_and_keys,
    build_16_groups,
    compute_full_metrics,
    load_predictions,
    load_week8_config,
    mean_sd_ddof1,
)

DEG_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "macro_f1",
    "roc_auc",
    "ap",
]
ROB_METRICS = ["accuracy", "macro_f1", "recall", "specificity", "roc_auc", "ap"]


def _signed_diff(a, b):
    if a == "" or b == "" or a is None or b is None:
        return ""
    return float(a) - float(b)


def _rel_drop_pct(clean_v, drop_v):
    if clean_v == "" or drop_v == "" or clean_v is None or drop_v is None:
        return ""
    c = float(clean_v)
    if abs(c) < 1e-12:
        return ""
    return 100.0 * float(drop_v) / c


def plot_degradation_figures(
    stage: str,
    fig_dir: Path,
    deg_pat: list,
    deg_ms: list,
    patients: list,
    dpi: int = 300,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_p = len(patients)
    scope_lbl = f"Patient {patients[0]}" if n_p == 1 else f"{n_p}-Patient Mean ± SD"

    # 1. Overall Accuracy Drop (Model A vs Model B)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    x = np.arange(2)
    labels = ["Model A\n(Train: Clean)", "Model B\n(Train: Contaminated)"]
    colors = ["#1f77b4", "#d62728"]
    for idx, tr_c in enumerate(["clean", "contaminated"]):
        ms_row = [r for r in deg_ms if r["train_condition"] == tr_c and r["group_type"] == "overall"][0]
        p_vals = [float(r["accuracy_drop_pp"]) for r in deg_pat if r["train_condition"] == tr_c and r["group_type"] == "overall"]
        mu = float(ms_row["accuracy_drop_pp_mean"])
        yerr = [float(ms_row["accuracy_drop_pp_sd"])] if (n_p > 1 and ms_row["accuracy_drop_pp_sd"] != "") else None
        ax.bar([idx], [mu], yerr=yerr, width=0.45, color=colors[idx], alpha=0.82, capsize=5 if n_p > 1 else 0)
        ax.text(idx, mu + (0.25 if mu >= 0 else -0.45), f"{mu:+.2f} pp", ha="center", va="bottom" if mu >= 0 else "top", fontsize=9, fontweight="bold")
        if n_p > 1:
            ax.scatter([idx] * len(p_vals), p_vals, color="#111111", s=34, zorder=5, label="Patients" if idx == 0 else None)
    ax.axhline(0.0, color="#222222", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy Drop: Clean − Contaminated (pp)")
    ax.set_title(f"Step 16 ({stage}): Overall Accuracy Drop ({scope_lbl})", fontsize=10.5, fontweight="bold")
    if n_p > 1:
        ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(fig_dir / "overall_accuracy_drop.png", dpi=dpi)
    plt.close(fig)

    # 2. Per-Patient Accuracy Drop
    fig, ax = plt.subplots(figsize=(max(7.2, 3.2 * n_p), 4.8), constrained_layout=True)
    x = np.arange(n_p)
    w = 0.34
    for idx, (tr_c, lbl, col) in enumerate([("clean", "Model A (Clean)", "#1f77b4"), ("contaminated", "Model B (Cont.)", "#d62728")]):
        vals = [
            float([r for r in deg_pat if r["patient_id"] == p and r["train_condition"] == tr_c and r["group_type"] == "overall"][0]["accuracy_drop_pp"])
            for p in patients
        ]
        ax.bar(x + (idx - 0.5) * w, vals, width=w, color=col, alpha=0.85, label=lbl)
    ax.axhline(0.0, color="#222222", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Patient {p}" for p in patients])
    ax.set_ylabel("Overall Accuracy Drop (pp)")
    ax.set_title(f"Step 16 ({stage}): Per-Patient Accuracy Drop (Clean − Contaminated)", fontsize=11, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(fig_dir / "per_patient_accuracy_drop.png", dpi=dpi)
    plt.close(fig)

    # 3. Multi-Metric Drop Heatmap (2 models x 8 metrics, 0-centered)
    fig, ax = plt.subplots(figsize=(10.6, 3.6), constrained_layout=True)
    mat = np.zeros((2, len(DEG_METRICS)), dtype=np.float64)
    for r_i, tr_c in enumerate(["clean", "contaminated"]):
        ms_row = [r for r in deg_ms if r["train_condition"] == tr_c and r["group_type"] == "overall"][0]
        for c_i, mk in enumerate(DEG_METRICS):
            v = ms_row[f"{mk}_drop_pp_mean"]
            mat[r_i, c_i] = 0.0 if v == "" else float(v)
    vmax = max(abs(mat.min()), abs(mat.max()), 1.0)
    im = ax.imshow(mat, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
    for r_i in range(2):
        for c_i in range(len(DEG_METRICS)):
            v = mat[r_i, c_i]
            ax.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white" if abs(v) > vmax * 0.58 else "#111111")
    ax.set_xticks(range(len(DEG_METRICS)))
    ax.set_xticklabels([m.replace("_", "\n").title() for m in DEG_METRICS], fontsize=8.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Model A (Clean)", "Model B (Cont.)"])
    fig.colorbar(im, ax=ax, label="Drop (pp): Clean − Cont (+ = drop)")
    ax.set_title(f"Step 16 ({stage}): Multi-Metric Degradation Heatmap ({scope_lbl}, pp)", fontsize=11, fontweight="bold")
    fig.savefig(fig_dir / "multi_metric_drop_heatmap.png", dpi=dpi)
    plt.close(fig)

    # 4. Artifact Type Degradation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    x = np.arange(len(ARTIFACTS_ORDERED))
    w = 0.34
    for ax, mkey, ttl in [
        (ax1, "accuracy_drop_pp", "Accuracy Drop by Artifact Type (pp)"),
        (ax2, "macro_f1_drop_pp", "Macro-F1 Drop by Artifact Type (pp)"),
    ]:
        for idx, (tr_c, lbl, col) in enumerate([("clean", "Model A (Clean)", "#1f77b4"), ("contaminated", "Model B (Cont.)", "#d62728")]):
            means, sds = [], []
            for a_i, art in enumerate(ARTIFACTS_ORDERED):
                ms_row = [r for r in deg_ms if r["train_condition"] == tr_c and r["group_type"] == "artifact" and r["artifact_type"] == art][0]
                p_vals = [float(r[mkey]) for r in deg_pat if r["train_condition"] == tr_c and r["group_type"] == "artifact" and r["artifact_type"] == art]
                means.append(float(ms_row[f"{mkey}_mean"]))
                sds.append(0.0 if ms_row[f"{mkey}_sd"] == "" else float(ms_row[f"{mkey}_sd"]))
                if n_p > 1:
                    ax.scatter([a_i + (idx - 0.5) * w] * len(p_vals), p_vals, color="#111111", s=20, zorder=5, alpha=0.75)
            yerr = sds if n_p > 1 else None
            ax.bar(x + (idx - 0.5) * w, means, yerr=yerr, width=w, color=col, alpha=0.82, capsize=4 if n_p > 1 else 0, label=lbl)
        ax.axhline(0.0, color="#222222", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([a.upper() for a in ARTIFACTS_ORDERED])
        ax.set_ylabel("Drop: Clean − Cont (pp)")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Step 16 ({stage}): Degradation by Artifact Type ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "artifact_type_degradation.png", dpi=dpi)
    plt.close(fig)

    # 5. SNR Degradation Curves (Clean -> +5 dB -> 0 dB -> -5 dB)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    x_lbls = ["Clean", "+5 dB", "0 dB", "-5 dB"]
    x_pos = np.arange(len(x_lbls))
    for ax, mkey, ylabel in [(ax1, "accuracy", "Accuracy"), (ax2, "macro_f1", "Macro-F1")]:
        for tr_c, lbl, col, ls in [("clean", "Model A (Clean)", "#1f77b4", "-"), ("contaminated", "Model B (Cont.)", "#d62728", "--")]:
            ov = [r for r in deg_ms if r["train_condition"] == tr_c and r["group_type"] == "overall"][0]
            means = [float(ov[f"{mkey}_clean_mean"])]
            sds = [0.0 if ov[f"{mkey}_clean_sd"] == "" else float(ov[f"{mkey}_clean_sd"])]
            for snr in SNR_ORDERED_WEAK_TO_STRONG:
                sr = [r for r in deg_ms if r["train_condition"] == tr_c and r["group_type"] == "snr" and str(r["snr_db"]) == str(snr)][0]
                means.append(float(sr[f"{mkey}_cont_mean"]))
                sds.append(0.0 if sr[f"{mkey}_cont_sd"] == "" else float(sr[f"{mkey}_cont_sd"]))
            if n_p > 1:
                ax.errorbar(x_pos, means, yerr=sds, marker="o", lw=2.0, ls=ls, color=col, capsize=4, label=lbl)
            else:
                ax.plot(x_pos, means, marker="o", lw=2.0, ls=ls, color=col, label=lbl)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbls)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} Across Contamination Severity", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Step 16 ({stage}): Performance vs SNR Severity ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "snr_degradation_curves.png", dpi=dpi)
    plt.close(fig)

    # 6. Artifact x SNR Accuracy Drop Heatmap (0-centered diverging)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    mats = []
    for tr_c in ("clean", "contaminated"):
        mat = np.zeros((len(ARTIFACTS_ORDERED), len(SNR_ORDERED_WEAK_TO_STRONG)), dtype=np.float64)
        for r_i, art in enumerate(ARTIFACTS_ORDERED):
            for c_i, snr in enumerate(SNR_ORDERED_WEAK_TO_STRONG):
                row = [
                    r for r in deg_ms
                    if r["train_condition"] == tr_c and r["group_type"] == "artifact_snr"
                    and r["artifact_type"] == art and str(r["snr_db"]) == str(snr)
                ][0]
                mat[r_i, c_i] = float(row["accuracy_drop_pp_mean"])
        mats.append(mat)
    vmax = max(max(abs(m.min()), abs(m.max())) for m in mats)
    vmax = max(vmax, 1.0)

    for ax, mat, ttl in zip(axes, mats, ["Model A (Clean-Trained)", "Model B (Contaminated-Trained)"]):
        im = ax.imshow(mat, vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        for r_i in range(len(ARTIFACTS_ORDERED)):
            for c_i in range(len(SNR_ORDERED_WEAK_TO_STRONG)):
                v = mat[r_i, c_i]
                ax.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if abs(v) > vmax * 0.58 else "#111111")
        ax.set_xticks(range(len(SNR_ORDERED_WEAK_TO_STRONG)))
        ax.set_xticklabels([f"{s:+d} dB" for s in SNR_ORDERED_WEAK_TO_STRONG])
        ax.set_yticks(range(len(ARTIFACTS_ORDERED)))
        ax.set_yticklabels([a.upper() for a in ARTIFACTS_ORDERED])
        ax.set_xlabel("SNR Level (Weak → Strong)")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, label="Accuracy Drop (pp; + = drop)")
    fig.suptitle(f"Step 16 ({stage}): Artifact × SNR Accuracy Drop ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "artifact_snr_drop_heatmap.png", dpi=dpi)
    plt.close(fig)


def main() -> None:
    cfg = load_week8_config()
    thr = float(cfg["threshold"])
    dpi = int(cfg["figure_dpi"])
    out_root = BASE / "16_accuracy_degradation"
    out_root.mkdir(parents=True, exist_ok=True)

    pred_rows = load_predictions(cfg)
    _, _, _, _, audit_stats = audit_predictions_and_keys(pred_rows, cfg)
    valid_patients = audit_stats["valid_patients"]
    P = len(valid_patients)

    deg_pat_rows = []
    rob_pat_rows = []
    snr_contrast_pat_rows = []

    for stage in cfg["stages"]:
        for pid in valid_patients:
            cache_m = {}
            for train_cond in cfg["train_conditions"]:
                clean_sub = [
                    r for r in pred_rows
                    if r["stage"] == stage and r["patient_id"] == pid
                    and r["train_condition"] == train_cond and r["test_condition"] == "clean"
                ]
                cont_sub = [
                    r for r in pred_rows
                    if r["stage"] == stage and r["patient_id"] == pid
                    and r["train_condition"] == train_cond and r["test_condition"] == "contaminated"
                ]
                m_clean = compute_full_metrics(
                    [r["y_true"] for r in clean_sub], [r["p_ictal"] for r in clean_sub], threshold=thr
                )
                cache_m[(train_cond, "clean", "none", "none")] = m_clean

                for gtype, art, snr_s, g_rows in build_16_groups(cont_sub):
                    m_cont = compute_full_metrics(
                        [r["y_true"] for r in g_rows], [r["p_ictal"] for r in g_rows], threshold=thr
                    )
                    cache_m[(train_cond, gtype, art, snr_s)] = m_cont
                    row = {
                        "stage": stage,
                        "patient_id": pid,
                        "train_condition": train_cond,
                        "group_type": gtype,
                        "artifact_type": art,
                        "snr_db": snr_s,
                        "n_clean_sources": len(clean_sub),
                        "n_cont_predictions": len(g_rows),
                    }
                    for mk in DEG_METRICS:
                        cv = m_clean[mk]
                        av = m_cont[mk]
                        dv = _signed_diff(cv, av)
                        row[f"{mk}_clean"] = cv
                        row[f"{mk}_cont"] = av
                        row[f"{mk}_drop"] = dv
                        row[f"{mk}_drop_pp"] = "" if dv == "" else 100.0 * dv
                        row[f"{mk}_relative_drop_pct"] = _rel_drop_pct(cv, dv)

                    for ek in ("fpr", "fnr"):
                        cv = m_clean[ek]
                        av = m_cont[ek]
                        inc = _signed_diff(av, cv)
                        row[f"{ek}_clean"] = cv
                        row[f"{ek}_cont"] = av
                        row[f"{ek}_increase"] = inc
                        row[f"{ek}_increase_pp"] = "" if inc == "" else 100.0 * inc

                    deg_pat_rows.append(row)

            # Robustness: Model B vs Model A
            all_rob_groups = [("clean", "none", "none", "clean_diff_BtoA_minus_AtoA")] + [
                (gtype, art, snr_s, "cont_gain_BtoB_minus_AtoB")
                for gtype, art, snr_s, _ in build_16_groups([])
            ]
            for gtype, art, snr_s, diff_kind in all_rob_groups:
                ma = cache_m[("clean", gtype, art, snr_s)]
                mb = cache_m[("contaminated", gtype, art, snr_s)]
                rrow = {
                    "stage": stage,
                    "patient_id": pid,
                    "comparison_type": diff_kind,
                    "group_type": gtype,
                    "artifact_type": art,
                    "snr_db": snr_s,
                }
                for mk in ROB_METRICS:
                    diff_v = _signed_diff(mb[mk], ma[mk])
                    rrow[f"{mk}_model_A"] = ma[mk]
                    rrow[f"{mk}_model_B"] = mb[mk]
                    rrow[f"{mk}_B_minus_A"] = diff_v
                    rrow[f"{mk}_B_minus_A_pp"] = "" if diff_v == "" else 100.0 * diff_v
                rob_pat_rows.append(rrow)

            # Explicit -5 dB vs +5 dB SNR contrast per model
            for train_cond in cfg["train_conditions"]:
                m_p5 = cache_m[(train_cond, "snr", "all", "5")]
                m_m5 = cache_m[(train_cond, "snr", "all", "-5")]
                srow = {
                    "stage": stage,
                    "patient_id": pid,
                    "train_condition": train_cond,
                    "artifact_type": "all",
                    "snr_contrast": "-5_minus_+5",
                }
                for mk in ROB_METRICS:
                    diff_v = _signed_diff(m_m5[mk], m_p5[mk])
                    srow[f"{mk}_plus5"] = m_p5[mk]
                    srow[f"{mk}_minus5"] = m_m5[mk]
                    srow[f"{mk}_minus5_minus_plus5"] = diff_v
                    srow[f"{mk}_minus5_minus_plus5_pp"] = "" if diff_v == "" else 100.0 * diff_v
                snr_contrast_pat_rows.append(srow)

    assert len(deg_pat_rows) == 64 * P, f"Expected {64 * P} degradation_by_patient rows, got {len(deg_pat_rows)}"

    # Equal-weight patient Mean +/- Sample SD summaries (SD blank when P == 1)
    deg_ms_rows = []
    group_specs = [(gtype, art, snr_s) for gtype, art, snr_s, _ in build_16_groups([])]
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for gtype, art, snr_s in group_specs:
                sub = [
                    r for r in deg_pat_rows
                    if r["stage"] == stage and r["train_condition"] == train_cond
                    and r["group_type"] == gtype and r["artifact_type"] == art and r["snr_db"] == snr_s
                ]
                row = {
                    "stage": stage,
                    "train_condition": train_cond,
                    "group_type": gtype,
                    "artifact_type": art,
                    "snr_db": snr_s,
                    "n_patients": len(sub),
                }
                for mk in DEG_METRICS:
                    for suf in ("clean", "cont", "drop", "drop_pp", "relative_drop_pct"):
                        mu, sd, _ = mean_sd_ddof1([r[f"{mk}_{suf}"] for r in sub])
                        row[f"{mk}_{suf}_mean"] = mu
                        row[f"{mk}_{suf}_sd"] = sd
                    row[f"{mk}_ratio_of_means_pct"] = _rel_drop_pct(row[f"{mk}_clean_mean"], row[f"{mk}_drop_mean"])
                for ek in ("fpr", "fnr"):
                    for suf in ("clean", "cont", "increase", "increase_pp"):
                        mu, sd, _ = mean_sd_ddof1([r[f"{ek}_{suf}"] for r in sub])
                        row[f"{ek}_{suf}_mean"] = mu
                        row[f"{ek}_{suf}_sd"] = sd
                deg_ms_rows.append(row)

    assert len(deg_ms_rows) == 64

    rob_ms_rows = []
    seen_rob_keys = []
    for r in rob_pat_rows:
        rk = (r["stage"], r["comparison_type"], r["group_type"], r["artifact_type"], r["snr_db"])
        if rk not in seen_rob_keys:
            seen_rob_keys.append(rk)
    for stage, comp_type, gtype, art, snr_s in seen_rob_keys:
        sub = [
            r for r in rob_pat_rows
            if r["stage"] == stage and r["comparison_type"] == comp_type
            and r["group_type"] == gtype and r["artifact_type"] == art and r["snr_db"] == snr_s
        ]
        row = {
            "stage": stage,
            "comparison_type": comp_type,
            "group_type": gtype,
            "artifact_type": art,
            "snr_db": snr_s,
            "n_patients": len(sub),
        }
        for mk in ROB_METRICS:
            for suf in ("model_A", "model_B", "B_minus_A", "B_minus_A_pp"):
                mu, sd, _ = mean_sd_ddof1([r[f"{mk}_{suf}"] for r in sub])
                row[f"{mk}_{suf}_mean"] = mu
                row[f"{mk}_{suf}_sd"] = sd
        rob_ms_rows.append(row)

    snr_contrast_ms_rows = []
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            sub = [r for r in snr_contrast_pat_rows if r["stage"] == stage and r["train_condition"] == train_cond]
            row = {
                "stage": stage,
                "train_condition": train_cond,
                "artifact_type": "all",
                "snr_contrast": "-5_minus_+5",
                "n_patients": len(sub),
            }
            for mk in ROB_METRICS:
                for suf in ("plus5", "minus5", "minus5_minus_plus5", "minus5_minus_plus5_pp"):
                    mu, sd, _ = mean_sd_ddof1([r[f"{mk}_{suf}"] for r in sub])
                    row[f"{mk}_{suf}_mean"] = mu
                    row[f"{mk}_{suf}_sd"] = sd
            snr_contrast_ms_rows.append(row)

    savecsv(out_root / "degradation_by_patient.csv", deg_pat_rows)
    savecsv(out_root / "degradation_mean_std.csv", deg_ms_rows)
    savecsv(out_root / "robustness_by_patient.csv", rob_pat_rows)
    savecsv(out_root / "robustness_mean_std.csv", rob_ms_rows)
    savecsv(out_root / "snr_contrast_by_patient.csv", snr_contrast_pat_rows)
    savecsv(out_root / "snr_contrast_mean_std.csv", snr_contrast_ms_rows)

    for stage in cfg["stages"]:
        plot_degradation_figures(
            stage=stage,
            fig_dir=out_root / "figures" / stage,
            deg_pat=[r for r in deg_pat_rows if r["stage"] == stage],
            deg_ms=[r for r in deg_ms_rows if r["stage"] == stage],
            patients=valid_patients,
            dpi=dpi,
        )

    print(
        f"[Step 16] PASS: P={P} | {len(deg_pat_rows)} degradation_by_patient rows, "
        f"64 degradation_mean_std rows, {len(rob_pat_rows)} robustness rows, {len(snr_contrast_pat_rows)} snr_contrast rows"
    )
    print(f"Step 16 completed: {out_root}")


if __name__ == "__main__":
    main()
