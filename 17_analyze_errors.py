"""Step 17: Within-Subject Paired Error Transition Analysis, Probability Shifts,
Severity Comparison (+5 / 0 / -5 dB), and Unique Source Window Error Summary.

Strictly analyzes Testing split predictions (split == "test"), grouped by
patient_id for any P >= 1 valid patients.

Outputs saved to 17_baseline_error_analysis/.
"""
from pathlib import Path
import numpy as np

from chbmit_pipeline import BASE, plt, readcsv, savecsv
from week8_utils import (
    ARTIFACTS_ORDERED,
    CONDITIONS_9_ORDERED,
    SNR_ORDERED_WEAK_TO_STRONG,
    audit_predictions_and_keys,
    build_16_groups,
    load_predictions,
    load_week8_config,
    mean_sd_ddof1,
    savecsv_allow_empty,
)


def _transition_stats(rows: list) -> dict:
    n_pairs = len(rows)
    n_sources = len({(r["patient_id"], r["window_id"]) for r in rows})
    cc = sum(1 for r in rows if r["transition"] == "CC")
    cw = sum(1 for r in rows if r["transition"] == "CW")
    wc = sum(1 for r in rows if r["transition"] == "WC")
    ww = sum(1 for r in rows if r["transition"] == "WW")
    new_fp = sum(1 for r in rows if r["new_fp"])
    new_fn = sum(1 for r in rows if r["new_fn"])
    flips = sum(1 for r in rows if r["flip"])

    assert cc + cw + wc + ww == n_pairs, f"Transition sum mismatch: {cc+cw+wc+ww} != {n_pairs}"
    assert cw == new_fp + new_fn, f"CW != new_fp + new_fn: {cw} != {new_fp} + {new_fn}"
    assert flips == cw + wc, f"Flips != CW + WC: {flips} != {cw + wc}"

    clean_correct_neg = sum(1 for r in rows if r["y_true"] == 0 and r["clean_pred"] == 0)
    clean_correct_pos = sum(1 for r in rows if r["y_true"] == 1 and r["clean_pred"] == 1)
    assert clean_correct_neg + clean_correct_pos == cc + cw

    flip_rate = flips / n_pairs if n_pairs > 0 else ""
    cw_rate = cw / (cc + cw) if (cc + cw) > 0 else ""
    wc_rate = wc / (wc + ww) if (wc + ww) > 0 else ""
    new_fp_rate = new_fp / clean_correct_neg if clean_correct_neg > 0 else ""
    new_fn_rate = new_fn / clean_correct_pos if clean_correct_pos > 0 else ""
    acc_drop_from_trans = (cw - wc) / n_pairs if n_pairs > 0 else ""

    dp = np.array([r["delta_p"] for r in rows], dtype=np.float64)
    adp = np.array([r["abs_delta_p"] for r in rows], dtype=np.float64)
    dpt = np.array([r["delta_p_true"] for r in rows], dtype=np.float64)

    return {
        "n_pairs": n_pairs,
        "n_unique_sources": n_sources,
        "cc": cc,
        "cw": cw,
        "wc": wc,
        "ww": ww,
        "flips": flips,
        "new_fp": new_fp,
        "new_fn": new_fn,
        "denom_cw": cc + cw,
        "denom_wc": wc + ww,
        "denom_new_fp": clean_correct_neg,
        "denom_new_fn": clean_correct_pos,
        "flip_rate": flip_rate,
        "cw_rate": cw_rate,
        "wc_rate": wc_rate,
        "new_fp_rate": new_fp_rate,
        "new_fn_rate": new_fn_rate,
        "acc_drop_from_transitions": acc_drop_from_trans,
        "mean_delta_p": float(np.mean(dp)) if n_pairs > 0 else "",
        "mean_abs_delta_p": float(np.mean(adp)) if n_pairs > 0 else "",
        "mean_delta_p_true": float(np.mean(dpt)) if n_pairs > 0 else "",
        "median_delta_p_true": float(np.median(dpt)) if n_pairs > 0 else "",
    }


def plot_error_figures(
    stage: str,
    fig_dir: Path,
    trans_pat: list,
    trans_ms: list,
    paired_stage: list,
    patients: list,
    dpi: int = 300,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_p = len(patients)
    scope_lbl = f"Patient {patients[0]}" if n_p == 1 else f"{n_p}-Patient Mean ± SD"

    # 1. Transition Breakdown (CC / CW / WC / WW + Flip Rate & CW Rate)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    x = np.arange(2)
    labels = ["Model A\n(Train: Clean)", "Model B\n(Train: Contaminated)"]
    trans_colors = {"cc": "#2ca02c", "cw": "#d62728", "wc": "#1f77b4", "ww": "#7f7f7f"}
    trans_labels = {"cc": "CC (Correct→Correct)", "cw": "CW (New Error)", "wc": "WC (Wrong→Correct)", "ww": "WW (Persistent Error)"}

    bottoms = np.zeros(2)
    for tkey in ("cc", "cw", "wc", "ww"):
        props = []
        for tr_c in ("clean", "contaminated"):
            sub = [r for r in trans_pat if r["train_condition"] == tr_c and r["group_type"] == "overall"]
            p_props = [int(r[tkey]) / int(r["n_pairs"]) for r in sub]
            props.append(float(np.mean(p_props)))
        ax1.bar(x, props, bottom=bottoms, width=0.48, color=trans_colors[tkey], alpha=0.88, label=trans_labels[tkey])
        bottoms += np.asarray(props)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Proportion of Test Pairs")
    ax1.set_title("Paired Prediction Transitions (All 9 Conditions)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    w = 0.32
    for m_i, (mk, mlbl, col) in enumerate([("flip_rate", "Flip Rate (CW+WC)/N", "#ff7f0e"), ("cw_rate", "CW Rate CW/(CC+CW)", "#d62728")]):
        means, sds = [], []
        for c_i, tr_c in enumerate(("clean", "contaminated")):
            ms_r = [r for r in trans_ms if r["train_condition"] == tr_c and r["group_type"] == "overall"][0]
            p_vals = [float(r[mk]) for r in trans_pat if r["train_condition"] == tr_c and r["group_type"] == "overall" and r[mk] != ""]
            means.append(0.0 if ms_r[f"{mk}_mean"] == "" else float(ms_r[f"{mk}_mean"]))
            sds.append(0.0 if ms_r[f"{mk}_sd"] == "" else float(ms_r[f"{mk}_sd"]))
            if n_p > 1:
                ax2.scatter([c_i + (m_i - 0.5) * w] * len(p_vals), p_vals, color="#111111", s=24, zorder=5)
        yerr = sds if n_p > 1 else None
        ax2.bar(x + (m_i - 0.5) * w, means, yerr=yerr, width=w, color=col, alpha=0.85, capsize=4 if n_p > 1 else 0, label=mlbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.0, max(0.5, ax2.get_ylim()[1] * 1.15))
    ax2.set_ylabel("Rate")
    ax2.set_title(f"Flip Rate & CW Rate ({scope_lbl})", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Step 17 ({stage}): Error Transition Breakdown (Model A vs Model B)", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "transition_breakdown.png", dpi=dpi)
    plt.close(fig)

    # 2. New FP Rate & New FN Rate by Artifact Type
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    x = np.arange(len(ARTIFACTS_ORDERED))
    w = 0.34
    for ax, mk, ttl in [(ax1, "new_fp_rate", "New False Positive (FP) Rate by Artifact"), (ax2, "new_fn_rate", "New False Negative (FN) Rate by Artifact")]:
        for idx, (tr_c, lbl, col) in enumerate([("clean", "Model A (Clean)", "#1f77b4"), ("contaminated", "Model B (Cont.)", "#d62728")]):
            means, sds = [], []
            for a_i, art in enumerate(ARTIFACTS_ORDERED):
                ms_r = [r for r in trans_ms if r["train_condition"] == tr_c and r["group_type"] == "artifact" and r["artifact_type"] == art][0]
                p_vals = [float(r[mk]) for r in trans_pat if r["train_condition"] == tr_c and r["group_type"] == "artifact" and r["artifact_type"] == art and r[mk] != ""]
                means.append(0.0 if ms_r[f"{mk}_mean"] == "" else float(ms_r[f"{mk}_mean"]))
                sds.append(0.0 if ms_r[f"{mk}_sd"] == "" else float(ms_r[f"{mk}_sd"]))
                if n_p > 1:
                    ax.scatter([a_i + (idx - 0.5) * w] * len(p_vals), p_vals, color="#111111", s=20, zorder=5)
            yerr = sds if n_p > 1 else None
            ax.bar(x + (idx - 0.5) * w, means, yerr=yerr, width=w, color=col, alpha=0.82, capsize=4 if n_p > 1 else 0, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([a.upper() for a in ARTIFACTS_ORDERED])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Conditional Rate")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Step 17 ({stage}): New FP vs New FN Rates by Artifact Type ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "new_fp_fn_by_artifact.png", dpi=dpi)
    plt.close(fig)

    # 3. High-Intensity (-5 dB) Error Comparison
    fig, ax = plt.subplots(figsize=(9.4, 4.8), constrained_layout=True)
    x = np.arange(len(ARTIFACTS_ORDERED))
    w = 0.20
    series_spec = [
        ("clean", "cw_rate", "Model A CW Rate (-5 dB)", "#d62728"),
        ("clean", "new_fp_rate", "Model A New FP Rate (-5 dB)", "#ff7f0e"),
        ("contaminated", "cw_rate", "Model B CW Rate (-5 dB)", "#1f77b4"),
        ("contaminated", "new_fp_rate", "Model B New FP Rate (-5 dB)", "#2ca02c"),
    ]
    for s_i, (tr_c, mk, lbl, col) in enumerate(series_spec):
        vals = []
        for art in ARTIFACTS_ORDERED:
            ms_r = [
                r for r in trans_ms
                if r["train_condition"] == tr_c and r["group_type"] == "artifact_snr"
                and r["artifact_type"] == art and str(r["snr_db"]) == "-5"
            ][0]
            vals.append(0.0 if ms_r[f"{mk}_mean"] == "" else float(ms_r[f"{mk}_mean"]))
        ax.bar(x + (s_i - 1.5) * w, vals, width=w, color=col, alpha=0.86, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in ARTIFACTS_ORDERED])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Conditional Error Rate")
    ax.set_title(f"Step 17 ({stage}): High-Intensity (-5 dB) CW & New FP Rates ({scope_lbl})", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(fig_dir / "high_intensity_minus5db_errors.png", dpi=dpi)
    plt.close(fig)

    # 4. Probability Shift Distribution Split by True Class
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    for ax, tr_c, ttl in [(ax1, "clean", "Model A (Clean-Trained)"), (ax2, "contaminated", "Model B (Contaminated-Trained)")]:
        sub_m = [r for r in paired_stage if r["train_condition"] == tr_c]
        dp_neg = [r["delta_p"] for r in sub_m if r["y_true"] == 0]
        dp_pos = [r["delta_p"] for r in sub_m if r["y_true"] == 1]
        bins = np.linspace(-1.0, 1.0, 41)
        ax.hist(dp_neg, bins=bins, alpha=0.60, color="#4c78a8", label=f"True Nonictal (0), mean={np.mean(dp_neg):+.3f}")
        ax.hist(dp_pos, bins=bins, alpha=0.60, color="#e45756", label=f"True Ictal (1), mean={np.mean(dp_pos):+.3f}")
        ax.axvline(0.0, color="#111111", ls="--", lw=1.1)
        ax.set_xlabel("Δp_ictal = p(contaminated) − p(clean)")
        ax.set_ylabel("Number of Test Pairs")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Step 17 ({stage}): Probability Shift Distribution Split by True Class", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "probability_shift_by_class.png", dpi=dpi)
    plt.close(fig)

    # 5. Artifact x SNR CW Rate Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    mats = []
    for tr_c in ("clean", "contaminated"):
        mat = np.zeros((len(ARTIFACTS_ORDERED), len(SNR_ORDERED_WEAK_TO_STRONG)), dtype=np.float64)
        for r_i, art in enumerate(ARTIFACTS_ORDERED):
            for c_i, snr in enumerate(SNR_ORDERED_WEAK_TO_STRONG):
                ms_r = [
                    r for r in trans_ms
                    if r["train_condition"] == tr_c and r["group_type"] == "artifact_snr"
                    and r["artifact_type"] == art and str(r["snr_db"]) == str(snr)
                ][0]
                mat[r_i, c_i] = 0.0 if ms_r["cw_rate_mean"] == "" else float(ms_r["cw_rate_mean"])
        mats.append(mat)
    vmax = max(max(m.max() for m in mats), 0.1)

    for ax, mat, ttl in zip(axes, mats, ["Model A (Clean-Trained)", "Model B (Contaminated-Trained)"]):
        im = ax.imshow(mat, vmin=0.0, vmax=vmax, cmap="YlOrRd")
        for r_i in range(len(ARTIFACTS_ORDERED)):
            for c_i in range(len(SNR_ORDERED_WEAK_TO_STRONG)):
                v = mat[r_i, c_i]
                ax.text(c_i, r_i, f"{100.0 * v:.1f}%", ha="center", va="center", fontsize=10, fontweight="bold",
                        color="white" if v > vmax * 0.62 else "#111111")
        ax.set_xticks(range(len(SNR_ORDERED_WEAK_TO_STRONG)))
        ax.set_xticklabels([f"{s:+d} dB" for s in SNR_ORDERED_WEAK_TO_STRONG])
        ax.set_yticks(range(len(ARTIFACTS_ORDERED)))
        ax.set_yticklabels([a.upper() for a in ARTIFACTS_ORDERED])
        ax.set_xlabel("SNR Level (Weak → Strong)")
        ax.set_title(ttl, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, label="CW Rate (New Errors / Clean Correct)")
    fig.suptitle(f"Step 17 ({stage}): Artifact × SNR Correct-to-Wrong Rate ({scope_lbl})", fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "artifact_snr_cw_rate_heatmap.png", dpi=dpi)
    plt.close(fig)


def main() -> None:
    cfg = load_week8_config()
    hi_db = int(cfg["high_intensity_db"])
    dpi = int(cfg["figure_dpi"])
    out_root = BASE / "17_baseline_error_analysis"
    out_root.mkdir(parents=True, exist_ok=True)

    pred_rows = load_predictions(cfg)
    clean_by_k, cont_by_k, w_map, _, audit_stats = audit_predictions_and_keys(pred_rows, cfg)
    valid_patients = audit_stats["valid_patients"]
    P = len(valid_patients)
    N = audit_stats["unique_test_source_windows"]

    # Load Step 16 degradation_by_patient.csv for mathematical identity check
    s16_rows = readcsv(BASE / "16_accuracy_degradation" / "degradation_by_patient.csv")
    s16_acc_drop = {
        (r["stage"], r["patient_id"], r["train_condition"], r["group_type"], r["artifact_type"], str(r["snr_db"])): float(r["accuracy_drop"])
        for r in s16_rows
    }

    # 1. Build paired_predictions.csv (36N rows)
    paired_rows = []
    for k in sorted(clean_by_k.keys()):
        crow = clean_by_k[k]
        st, tr_c, pid, wid = k
        wm = w_map[(pid, wid)]
        y_true = crow["y_true"]
        clean_pred = crow["y_pred"]
        clean_p = crow["p_ictal"]
        clean_ok = (clean_pred == y_true)

        for cond in CONDITIONS_9_ORDERED:
            arow = cont_by_k[k][cond]
            cont_pred = arow["y_pred"]
            cont_p = arow["p_ictal"]
            cont_ok = (cont_pred == y_true)
            trans = ("C" if clean_ok else "W") + ("C" if cont_ok else "W")
            new_fp = (y_true == 0) and clean_ok and (not cont_ok)
            new_fn = (y_true == 1) and clean_ok and (not cont_ok)
            flip = clean_pred != cont_pred
            delta_p = cont_p - clean_p
            delta_p_true = delta_p if y_true == 1 else -delta_p

            paired_rows.append(
                {
                    "stage": st,
                    "patient_id": pid,
                    "checkpoint": arow["checkpoint"],
                    "train_condition": tr_c,
                    "record_id": wm["record_id"],
                    "event_id": wm["event_id"],
                    "window_id": wid,
                    "pair_id": arow["pair_id"],
                    "artifact_type": arow["artifact_type"],
                    "snr_db": arow["snr_db"],
                    "y_true": y_true,
                    "clean_pred": clean_pred,
                    "cont_pred": cont_pred,
                    "clean_p": clean_p,
                    "cont_p": cont_p,
                    "transition": trans,
                    "new_fp": new_fp,
                    "new_fn": new_fn,
                    "flip": flip,
                    "delta_p": delta_p,
                    "abs_delta_p": abs(delta_p),
                    "delta_p_true": delta_p_true,
                }
            )

    assert len(paired_rows) == 36 * N, f"Expected {36 * N} paired rows, got {len(paired_rows)}"

    # 2. Transitions by patient across 16 groups (64P rows) + Step 16 identity assertion
    trans_pat_rows = []
    max_acc_drop_identity_err = 0.0
    for stage in cfg["stages"]:
        for pid in valid_patients:
            for train_cond in cfg["train_conditions"]:
                sub = [
                    r for r in paired_rows
                    if r["stage"] == stage and r["patient_id"] == pid and r["train_condition"] == train_cond
                ]
                for gtype, art, snr_s, g_rows in build_16_groups(sub):
                    st_dict = _transition_stats(g_rows)
                    ref_drop = s16_acc_drop[(stage, pid, train_cond, gtype, art, snr_s)]
                    id_err = abs(st_dict["acc_drop_from_transitions"] - ref_drop)
                    max_acc_drop_identity_err = max(max_acc_drop_identity_err, id_err)
                    assert id_err < 1e-12, (
                        f"(CW-WC)/N != acc_drop for {(stage, pid, train_cond, gtype, art, snr_s)}: "
                        f"{st_dict['acc_drop_from_transitions']} vs {ref_drop} (err={id_err})"
                    )
                    trans_pat_rows.append(
                        {
                            "stage": stage,
                            "patient_id": pid,
                            "train_condition": train_cond,
                            "group_type": gtype,
                            "artifact_type": art,
                            "snr_db": snr_s,
                            **st_dict,
                        }
                    )

    assert len(trans_pat_rows) == 64 * P

    # 3. Equal-weight patient Mean +/- Sample SD transitions (64 rows)
    rate_keys = [
        "flip_rate", "cw_rate", "wc_rate", "new_fp_rate", "new_fn_rate",
        "acc_drop_from_transitions", "mean_abs_delta_p", "mean_delta_p_true", "median_delta_p_true",
    ]
    trans_ms_rows = []
    group_specs = [(gtype, art, snr_s) for gtype, art, snr_s, _ in build_16_groups([])]
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for gtype, art, snr_s in group_specs:
                sub = [
                    r for r in trans_pat_rows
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
                    "total_cc": sum(int(r["cc"]) for r in sub),
                    "total_cw": sum(int(r["cw"]) for r in sub),
                    "total_wc": sum(int(r["wc"]) for r in sub),
                    "total_ww": sum(int(r["ww"]) for r in sub),
                    "total_new_fp": sum(int(r["new_fp"]) for r in sub),
                    "total_new_fn": sum(int(r["new_fn"]) for r in sub),
                }
                for rk in rate_keys:
                    mu, sd, nv = mean_sd_ddof1([r[rk] for r in sub])
                    row[f"{rk}_mean"] = mu
                    row[f"{rk}_sd"] = sd
                    row[f"{rk}_n_valid_patients"] = nv
                trans_ms_rows.append(row)

    assert len(trans_ms_rows) == 64

    # 4. Probability Shift Summary split by y_true in (0, 1)
    prob_shift_rows = []
    for stage in cfg["stages"]:
        for pid in valid_patients:
            for train_cond in cfg["train_conditions"]:
                sub = [
                    r for r in paired_rows
                    if r["stage"] == stage and r["patient_id"] == pid and r["train_condition"] == train_cond
                ]
                for gtype, art, snr_s, g_rows in build_16_groups(sub):
                    for y_cls in (0, 1):
                        cls_rows = [r for r in g_rows if r["y_true"] == y_cls]
                        dp = np.array([r["delta_p"] for r in cls_rows], dtype=np.float64)
                        adp = np.array([r["abs_delta_p"] for r in cls_rows], dtype=np.float64)
                        dpt = np.array([r["delta_p_true"] for r in cls_rows], dtype=np.float64)
                        prob_shift_rows.append(
                            {
                                "stage": stage,
                                "patient_id": pid,
                                "train_condition": train_cond,
                                "group_type": gtype,
                                "artifact_type": art,
                                "snr_db": snr_s,
                                "y_true": y_cls,
                                "n_pairs": len(cls_rows),
                                "mean_delta_p": float(np.mean(dp)) if len(dp) else "",
                                "median_delta_p": float(np.median(dp)) if len(dp) else "",
                                "mean_abs_delta_p": float(np.mean(adp)) if len(adp) else "",
                                "q25_delta_p": float(np.percentile(dp, 25)) if len(dp) else "",
                                "q75_delta_p": float(np.percentile(dp, 75)) if len(dp) else "",
                                "mean_delta_p_true": float(np.mean(dpt)) if len(dpt) else "",
                                "median_delta_p_true": float(np.median(dpt)) if len(dpt) else "",
                                "q10_delta_p_true": float(np.percentile(dpt, 10)) if len(dpt) else "",
                                "q90_delta_p_true": float(np.percentile(dpt, 90)) if len(dpt) else "",
                            }
                        )

    # 5. Severity comparison: align +5 / 0 / -5 dB per (stage, patient, train_condition, window, artifact)
    sev_rows = []
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for art in ("all",) + ARTIFACTS_ORDERED:
                pat_diffs_cw = []
                for pid in valid_patients:
                    sub = [
                        r for r in paired_rows
                        if r["stage"] == stage and r["patient_id"] == pid and r["train_condition"] == train_cond
                        and (art == "all" or r["artifact_type"] == art)
                    ]
                    by_snr = {s: [r for r in sub if r["snr_db"] == s] for s in SNR_ORDERED_WEAK_TO_STRONG}
                    st_p5 = _transition_stats(by_snr[5])
                    st_0 = _transition_stats(by_snr[0])
                    st_m5 = _transition_stats(by_snr[-5])

                    p5_map = {(r["patient_id"], r["window_id"], r["artifact_type"]): r for r in by_snr[5]}
                    m5_map = {(r["patient_id"], r["window_id"], r["artifact_type"]): r for r in by_snr[-5]}
                    assert set(p5_map.keys()) == set(m5_map.keys())
                    weak_ok_strong_wrong = 0
                    strong_ok_weak_wrong = 0
                    for sk in p5_map:
                        ok_p5 = p5_map[sk]["cont_pred"] == p5_map[sk]["y_true"]
                        ok_m5 = m5_map[sk]["cont_pred"] == m5_map[sk]["y_true"]
                        if ok_p5 and not ok_m5:
                            weak_ok_strong_wrong += 1
                        elif ok_m5 and not ok_p5:
                            strong_ok_weak_wrong += 1

                    def _d(a, b):
                        return "" if (a == "" or b == "") else float(a) - float(b)

                    cw_diff = _d(st_m5["cw_rate"], st_p5["cw_rate"])
                    if cw_diff != "":
                        pat_diffs_cw.append((pid, cw_diff))

                    sev_rows.append(
                        {
                            "stage": stage,
                            "patient_id": pid,
                            "train_condition": train_cond,
                            "artifact_type": art,
                            "n_aligned_pairs_per_snr": len(by_snr[5]),
                            "cw_rate_plus5": st_p5["cw_rate"],
                            "cw_rate_0": st_0["cw_rate"],
                            "cw_rate_minus5": st_m5["cw_rate"],
                            "cw_rate_minus5_minus_plus5": cw_diff,
                            "new_fp_rate_plus5": st_p5["new_fp_rate"],
                            "new_fp_rate_0": st_0["new_fp_rate"],
                            "new_fp_rate_minus5": st_m5["new_fp_rate"],
                            "new_fp_rate_minus5_minus_plus5": _d(st_m5["new_fp_rate"], st_p5["new_fp_rate"]),
                            "new_fn_rate_plus5": st_p5["new_fn_rate"],
                            "new_fn_rate_0": st_0["new_fn_rate"],
                            "new_fn_rate_minus5": st_m5["new_fn_rate"],
                            "new_fn_rate_minus5_minus_plus5": _d(st_m5["new_fn_rate"], st_p5["new_fn_rate"]),
                            "flip_rate_plus5": st_p5["flip_rate"],
                            "flip_rate_0": st_0["flip_rate"],
                            "flip_rate_minus5": st_m5["flip_rate"],
                            "flip_rate_minus5_minus_plus5": _d(st_m5["flip_rate"], st_p5["flip_rate"]),
                            "mean_delta_p_true_plus5": st_p5["mean_delta_p_true"],
                            "mean_delta_p_true_0": st_0["mean_delta_p_true"],
                            "mean_delta_p_true_minus5": st_m5["mean_delta_p_true"],
                            "weak_correct_to_strong_wrong_count": weak_ok_strong_wrong,
                            "strong_correct_to_weak_wrong_count": strong_ok_weak_wrong,
                            "patients_worse_at_minus5": "",
                        }
                    )

                worse_pids = [p for p, d in pat_diffs_cw if d > 0]
                better_pids = [p for p, d in pat_diffs_cw if d < 0]
                dir_summary = f"worse_at_-5dB:{'+'.join(worse_pids) or 'none'}|better_at_-5dB:{'+'.join(better_pids) or 'none'}"
                sub_s = [r for r in sev_rows if r["stage"] == stage and r["train_condition"] == train_cond and r["artifact_type"] == art and r["patient_id"] in valid_patients]
                sev_rows.append(
                    {
                        "stage": stage,
                        "patient_id": "mean_patients",
                        "train_condition": train_cond,
                        "artifact_type": art,
                        "n_aligned_pairs_per_snr": sum(int(r["n_aligned_pairs_per_snr"]) for r in sub_s),
                        "cw_rate_plus5": mean_sd_ddof1([r["cw_rate_plus5"] for r in sub_s])[0],
                        "cw_rate_0": mean_sd_ddof1([r["cw_rate_0"] for r in sub_s])[0],
                        "cw_rate_minus5": mean_sd_ddof1([r["cw_rate_minus5"] for r in sub_s])[0],
                        "cw_rate_minus5_minus_plus5": mean_sd_ddof1([r["cw_rate_minus5_minus_plus5"] for r in sub_s])[0],
                        "new_fp_rate_plus5": mean_sd_ddof1([r["new_fp_rate_plus5"] for r in sub_s])[0],
                        "new_fp_rate_0": mean_sd_ddof1([r["new_fp_rate_0"] for r in sub_s])[0],
                        "new_fp_rate_minus5": mean_sd_ddof1([r["new_fp_rate_minus5"] for r in sub_s])[0],
                        "new_fp_rate_minus5_minus_plus5": mean_sd_ddof1([r["new_fp_rate_minus5_minus_plus5"] for r in sub_s])[0],
                        "new_fn_rate_plus5": mean_sd_ddof1([r["new_fn_rate_plus5"] for r in sub_s])[0],
                        "new_fn_rate_0": mean_sd_ddof1([r["new_fn_rate_0"] for r in sub_s])[0],
                        "new_fn_rate_minus5": mean_sd_ddof1([r["new_fn_rate_minus5"] for r in sub_s])[0],
                        "new_fn_rate_minus5_minus_plus5": mean_sd_ddof1([r["new_fn_rate_minus5_minus_plus5"] for r in sub_s])[0],
                        "flip_rate_plus5": mean_sd_ddof1([r["flip_rate_plus5"] for r in sub_s])[0],
                        "flip_rate_0": mean_sd_ddof1([r["flip_rate_0"] for r in sub_s])[0],
                        "flip_rate_minus5": mean_sd_ddof1([r["flip_rate_minus5"] for r in sub_s])[0],
                        "flip_rate_minus5_minus_plus5": mean_sd_ddof1([r["flip_rate_minus5_minus_plus5"] for r in sub_s])[0],
                        "mean_delta_p_true_plus5": mean_sd_ddof1([r["mean_delta_p_true_plus5"] for r in sub_s])[0],
                        "mean_delta_p_true_0": mean_sd_ddof1([r["mean_delta_p_true_0"] for r in sub_s])[0],
                        "mean_delta_p_true_minus5": mean_sd_ddof1([r["mean_delta_p_true_minus5"] for r in sub_s])[0],
                        "weak_correct_to_strong_wrong_count": sum(int(r["weak_correct_to_strong_wrong_count"]) for r in sub_s),
                        "strong_correct_to_weak_wrong_count": sum(int(r["strong_correct_to_weak_wrong_count"]) for r in sub_s),
                        "patients_worse_at_minus5": dir_summary,
                    }
                )

    # 6. failure_cases.csv & high_intensity_failures.csv
    failure_fields = list(paired_rows[0].keys()) + ["error_type", "is_new_error_cw"]
    failure_rows = []
    hi_failure_rows = []
    for r in paired_rows:
        if r["transition"] in ("CW", "WW"):
            err_type = "FP" if r["y_true"] == 0 else "FN"
            fr = dict(r, error_type=err_type, is_new_error_cw=(r["transition"] == "CW"))
            failure_rows.append(fr)
            if int(r["snr_db"]) == hi_db:
                hi_failure_rows.append(fr)

    # 7. unique_source_error_summary.csv (deduplicated test source windows)
    unique_src_rows = []
    scope_list = ["all_patients"] + list(valid_patients)
    for stage in cfg["stages"]:
        for train_cond in cfg["train_conditions"]:
            for pid_lbl in scope_list:
                for art in ("all",) + ARTIFACTS_ORDERED:
                    sub = [
                        r for r in paired_rows
                        if r["stage"] == stage
                        and r["train_condition"] == train_cond
                        and (pid_lbl == "all_patients" or r["patient_id"] == pid_lbl)
                        and (art == "all" or r["artifact_type"] == art)
                    ]
                    by_src = {}
                    for r in sub:
                        by_src.setdefault((r["patient_id"], r["window_id"]), []).append(r)
                    n_unique_src = len(by_src)
                    cw_counts_per_src = []
                    n_aff_fp = 0
                    n_aff_fn = 0
                    cw_abs_dp = []
                    total_cw = 0
                    total_new_fp = 0
                    total_new_fn = 0
                    for srows in by_src.values():
                        cw_rows = [x for x in srows if x["transition"] == "CW"]
                        c_cnt = len(cw_rows)
                        if c_cnt > 0:
                            cw_counts_per_src.append(c_cnt)
                            total_cw += c_cnt
                            fp_c = sum(1 for x in cw_rows if x["new_fp"])
                            fn_c = sum(1 for x in cw_rows if x["new_fn"])
                            total_new_fp += fp_c
                            total_new_fn += fn_c
                            if fp_c > 0:
                                n_aff_fp += 1
                            if fn_c > 0:
                                n_aff_fn += 1
                            cw_abs_dp.extend([float(x["abs_delta_p"]) for x in cw_rows])
                    unique_src_rows.append(
                        {
                            "stage": stage,
                            "patient_id": pid_lbl,
                            "train_condition": train_cond,
                            "artifact_type": art,
                            "n_unique_source_windows": n_unique_src,
                            "n_affected_source_windows": len(cw_counts_per_src),
                            "n_affected_sources_new_fp": n_aff_fp,
                            "n_affected_sources_new_fn": n_aff_fn,
                            "n_repeated_misclassification_sources": sum(1 for c in cw_counts_per_src if c >= 2),
                            "total_cw_pairs": total_cw,
                            "total_new_fp_pairs": total_new_fp,
                            "total_new_fn_pairs": total_new_fn,
                            "max_failed_conditions_per_source": max(cw_counts_per_src) if cw_counts_per_src else 0,
                            "mean_failed_conditions_among_affected": float(np.mean(cw_counts_per_src)) if cw_counts_per_src else "",
                            "max_abs_delta_p_among_cw": float(max(cw_abs_dp)) if cw_abs_dp else "",
                        }
                    )

    savecsv(out_root / "paired_predictions.csv", paired_rows)
    savecsv(out_root / "error_transitions_by_patient.csv", trans_pat_rows)
    savecsv(out_root / "error_transitions_mean_std.csv", trans_ms_rows)
    savecsv(out_root / "probability_shift_summary.csv", prob_shift_rows)
    savecsv(out_root / "severity_comparison.csv", sev_rows)
    savecsv_allow_empty(out_root / "failure_cases.csv", failure_fields, failure_rows)
    savecsv_allow_empty(out_root / "high_intensity_failures.csv", failure_fields, hi_failure_rows)
    savecsv(out_root / "unique_source_error_summary.csv", unique_src_rows)

    for stage in cfg["stages"]:
        plot_error_figures(
            stage=stage,
            fig_dir=out_root / "figures" / stage,
            trans_pat=[r for r in trans_pat_rows if r["stage"] == stage],
            trans_ms=[r for r in trans_ms_rows if r["stage"] == stage],
            paired_stage=[r for r in paired_rows if r["stage"] == stage],
            patients=valid_patients,
            dpi=dpi,
        )

    print(
        f"[Step 17] PASS: P={P}, N={N} | {len(paired_rows)} paired rows, "
        f"max (CW-WC)/N vs acc_drop err={max_acc_drop_identity_err:.3e}, "
        f"total failures={len(failure_rows)}, -5dB failures={len(hi_failure_rows)}"
    )
    print(f"Step 17 completed: {out_root}")


if __name__ == "__main__":
    main()
