"""Stage 09: Exploratory Data Analysis (EDA) for Complete CHB-MIT Within-Subject Pipeline.

Works dynamically for any patient list and any active transform configuration
(including CWT-only primary_config_only=True without requiring STFT files).
Any feature/parameter separability evaluation is strictly restricted to Training split
windows using source-window-grouped StratifiedGroupKFold (zero leakage into val/test).

Outputs saved to 09_eda_report/:
  - {patient_id}/01_paired_ictal_eog_emg_mixed.png
  - {patient_id}/02_paired_nonictal_eog_emg_mixed.png
  - {patient_id}/03_ictal_vs_artifacts_comparison.png
  - {patient_id}/04_band_power_and_injection_shift.png
  - {patient_id}/patient_eda_metrics.json
  - 05_split_and_seizure_overview.png
  - parameter_comparison.csv
  - eda_metrics.json
  - EDA_report.md
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chbmit_pipeline import (
    BASE,
    get_active_outer_configs,
    get_active_transforms,
    load_week5_config,
    plt,
    savecsv,
    savejson,
)

BANDS = [
    ("Delta\n(1-4)", 1.0, 4.0),
    ("Theta\n(4-8)", 4.0, 8.0),
    ("Alpha\n(8-13)", 8.0, 13.0),
    ("Beta\n(13-30)", 13.0, 30.0),
    ("Gamma/EMG\n(30-40)", 30.0, 40.5),
]
BAND_NAMES = ["Delta (1-4 Hz)", "Theta (4-8 Hz)", "Alpha (8-13 Hz)", "Beta (13-30 Hz)", "Gamma/EMG (30-40 Hz)"]
LOG_EPS = 1e-12


def to_db(power_arr: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power_arr, 0.0) + LOG_EPS)


def compute_band_powers(power_cft: np.ndarray, freqs_hz: np.ndarray) -> np.ndarray:
    """Return [..., 5] mean power per canonical band from [..., F, T] power array."""
    out = []
    for _, lo, hi in BANDS:
        mask = (freqs_hz >= lo) & (freqs_hz < hi)
        if not mask.any():
            nearest = int(np.argmin(np.abs(freqs_hz - 0.5 * (lo + hi))))
            mask = np.zeros_like(freqs_hz, dtype=bool)
            mask[nearest] = True
        out.append(power_cft[..., mask, :].mean(axis=(-2, -1)))
    return np.stack(out, axis=-1)


def extract_fixed_tf_features(power_ncft: np.ndarray, freqs_hz: np.ndarray, aff_ch_indices: list) -> np.ndarray:
    """Fixed 22-dim time-frequency summary feature extractor for training-only EDA evaluation."""
    log_p = to_db(power_ncft)  # [N, C, F, T]
    feats = []
    for _, lo, hi in BANDS:
        mask = (freqs_hz >= lo) & (freqs_hz < hi)
        if not mask.any():
            nearest = int(np.argmin(np.abs(freqs_hz - 0.5 * (lo + hi))))
            mask = np.zeros_like(freqs_hz, dtype=bool)
            mask[nearest] = True
        band_slice = log_p[:, :, mask, :]
        feats.append(band_slice.mean(axis=(1, 2, 3)))
        feats.append(band_slice.mean(axis=(1, 2)).std(axis=-1))
        aff_slice = band_slice[:, aff_ch_indices, :, :]
        feats.append(aff_slice.mean(axis=(1, 2, 3)))
        feats.append(aff_slice.mean(axis=(1, 2)).std(axis=-1))

    p_freq = np.maximum(power_ncft.mean(axis=-1), 0.0) + 1e-12
    p_prob = p_freq / p_freq.sum(axis=-1, keepdims=True)
    ent = -(p_prob * np.log(p_prob)).sum(axis=-1) / np.log(max(p_freq.shape[-1], 2))
    feats.append(ent.mean(axis=1))
    feats.append(ent[:, aff_ch_indices].mean(axis=1))
    return np.stack(feats, axis=-1).astype(np.float64)


def plot_paired_grid(
    out_path: Path,
    title: str,
    waveforms: list,
    masks: list,
    cwt_list: list,
    col_titles: list,
    fs: float,
    cwt_f: np.ndarray,
    cwt_t: np.ndarray,
    stft_list: list = None,
    stft_f: np.ndarray = None,
    stft_t: np.ndarray = None,
):
    """Plot 2 rows (Waveform, CWT) or 3 rows (+STFT if available) x K columns with shared color scales."""
    has_stft = stft_list is not None and stft_f is not None and stft_t is not None
    n_rows = 3 if has_stft else 2
    n_cols = len(col_titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.6 * n_cols + 1.0, 2.8 * n_rows + 0.6), constrained_layout=True)

    t_w = np.arange(waveforms[0].shape[-1]) / fs
    y_lim = max(float(np.max(np.abs(w))) for w in waveforms) * 1.15

    cwt_dbs = [to_db(c) for c in cwt_list]
    cwt_vmax = max(float(c.max()) for c in cwt_dbs)
    cwt_vmin = cwt_vmax - 55.0

    stft_dbs = None
    stft_vmin = stft_vmax = 0.0
    if has_stft:
        stft_dbs = [to_db(s) for s in stft_list]
        stft_vmax = max(float(s.max()) for s in stft_dbs)
        stft_vmin = stft_vmax - 55.0

    im_cwt = None
    im_stft = None
    for j in range(n_cols):
        ax0 = axes[0, j]
        ax0.plot(t_w, waveforms[j], color="#1f4e78", lw=1.0)
        if masks[j] is not None and np.any(masks[j]):
            ax0.fill_between(t_w, -y_lim, y_lim, where=masks[j], color="#f39c12", alpha=0.18, label="Injection")
        ax0.set_ylim(-y_lim, y_lim)
        ax0.set_xlim(t_w[0], t_w[-1])
        ax0.set_title(col_titles[j], fontsize=9.5, fontweight="bold")
        ax0.grid(alpha=0.25)
        if j == 0:
            ax0.set_ylabel("Norm. EEG (z)")

        cwt_row = 2 if has_stft else 1
        if has_stft:
            ax_s = axes[1, j]
            im_stft = ax_s.pcolormesh(
                stft_t, stft_f, stft_dbs[j], shading="auto", cmap="magma", vmin=stft_vmin, vmax=stft_vmax
            )
            ax_s.set_ylim(0, 40)
            if j == 0:
                ax_s.set_ylabel("STFT Freq (Hz)")

        ax_c = axes[cwt_row, j]
        im_cwt = ax_c.pcolormesh(
            cwt_t, cwt_f, cwt_dbs[j], shading="auto", cmap="viridis", vmin=cwt_vmin, vmax=cwt_vmax
        )
        ax_c.set_ylim(1, 40)
        ax_c.set_xlabel("Time (s)")
        if j == 0:
            ax_c.set_ylabel("CWT Freq (Hz)")

    if has_stft and im_stft is not None:
        fig.colorbar(im_stft, ax=axes[1, :].tolist(), pad=0.01, aspect=25, label="STFT Power (dB)")
    if im_cwt is not None:
        fig.colorbar(im_cwt, ax=axes[2 if has_stft else 1, :].tolist(), pad=0.01, aspect=25, label="CWT Power (dB)")

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_band_power_summary(out_path: Path, patient_id: str, group_rel_bands: dict, shift_db: dict, snr_shift_db: dict):
    """Plot group band energy distribution, 0 dB injection shift, and SNR-level shift (CWT)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)
    x = np.arange(len(BANDS))
    band_labels = [b[0] for b in BANDS]

    # Panel A: Relative band power across groups
    groups = ["Nonictal Orig", "Ictal Orig", "Nonictal+EOG", "Nonictal+EMG", "Nonictal+Mixed"]
    colors = ["#4c78a8", "#e45756", "#f58518", "#54a24b", "#b279a2"]
    w = 0.16
    for gi, (g, col) in enumerate(zip(groups, colors)):
        vals = np.array(group_rel_bands[g]) * 100.0
        axes[0].bar(x + (gi - 2) * w, vals, width=w, color=col, alpha=0.88, label=g)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(band_labels, fontsize=8)
    axes[0].set_ylabel("Relative Band Power (%)")
    axes[0].set_title(f"{patient_id}: CWT Band Power (FP1-F7 / FP2-F8)", fontsize=9.8, fontweight="bold")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Same-window injection shift at 0 dB
    keys = ["Nonictal + EOG", "Ictal + EOG", "Nonictal + EMG", "Ictal + EMG", "Nonictal + Mixed", "Ictal + Mixed"]
    cols_s = ["#f58518", "#d66000", "#54a24b", "#2d6a2e", "#b279a2", "#7c3f6f"]
    w2 = 0.13
    for ki, (k, col) in enumerate(zip(keys, cols_s)):
        axes[1].bar(x + (ki - 2.5) * w2, shift_db[k], width=w2, color=col, alpha=0.88, label=k)
    axes[1].axhline(0.0, color="#222", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(band_labels, fontsize=8)
    axes[1].set_ylabel("Power Shift (Aug - Orig, dB)")
    axes[1].set_title(f"{patient_id}: Same-Window Shift at 0 dB", fontsize=9.8, fontweight="bold")
    axes[1].legend(fontsize=7.2, ncol=2)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel C: SNR-level shift for Mixed artifact on Nonictal windows
    snr_keys = sorted(snr_shift_db.keys(), key=lambda s: float(s.replace(" dB", "")), reverse=True)
    snr_cols = ["#72b7b2", "#f58518", "#e45756"]
    w3 = 0.24
    for si, (sk, col) in enumerate(zip(snr_keys, snr_cols)):
        axes[2].bar(x + (si - 1) * w3, snr_shift_db[sk], width=w3, color=col, alpha=0.88, label=sk)
    axes[2].axhline(0.0, color="#222", lw=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(band_labels, fontsize=8)
    axes[2].set_ylabel("Power Shift (Aug - Orig, dB)")
    axes[2].set_title(f"{patient_id}: Nonictal + Mixed Shift by SNR", fontsize=9.8, fontweight="bold")
    axes[2].legend(fontsize=8.0)
    axes[2].grid(axis="y", alpha=0.3)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_split_and_seizure_overview(out_path: Path, patients: list, win_summary: dict, insp_summary: dict, primary_oc: str):
    """Plot per-patient train/validation/test class balance and independent seizure counts."""
    fig, axes = plt.subplots(1, 2, figsize=(max(10.0, 2.8 * len(patients) + 4.0), 4.4), constrained_layout=True)

    # Left: clean windows per split per patient
    x = np.arange(len(patients))
    w = 0.25
    for si, (sp, col) in enumerate([("train", "#4c78a8"), ("validation", "#f58518"), ("test", "#54a24b")]):
        totals = [
            win_summary["per_patient"][pid]["configs"][primary_oc]["by_split"][sp]["total"]
            for pid in patients
        ]
        bars = axes[0].bar(x + (si - 1) * w, totals, width=w, color=col, alpha=0.88, label=sp.title())
        for bar, val in zip(bars, totals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1, str(val), ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(patients)
    axes[0].set_ylabel("Clean Source Windows")
    axes[0].set_title(f"Clean Windows by Split ({primary_oc})", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Right: independent seizures & total ictal duration
    seizures = [int(insp_summary[pid]["n_seizures"]) for pid in patients]
    bars2 = axes[1].bar(x, seizures, width=0.45, color="#e45756", alpha=0.88)
    for bar, pid, sz in zip(bars2, patients, seizures):
        ict_s = insp_summary[pid]["total_ictal_seconds"]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            sz + 0.15,
            f"{sz} ({ict_s:.0f}s)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(patients)
    axes[1].set_ylabel("Independent Seizure Events")
    axes[1].set_title("Independent Seizures per Patient", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def evaluate_train_separability(
    tensor_path: Path,
    aff_ch_indices: list,
    seed: int,
) -> dict:
    """Evaluate Ictal (orig) vs Contaminated Nonictal separability on TRAINING split only via StratifiedGroupKFold."""
    with np.load(tensor_path, allow_pickle=False) as d:
        orig_p = d["orig_power"]
        aug_p = d["aug_power"]
        orig_labels = d["orig_labels"]
        orig_splits = np.array([str(v) for v in d["orig_splits"]])
        pair_labels = d["pair_labels"]
        pair_splits = np.array([str(v) for v in d["pair_splits"]])
        src_idx = d["pair_source_indices"]
        freqs = d["frequencies_hz"]

    ictal_mask = (orig_labels == 1) & (orig_splits == "train")
    art_nonictal_mask = (pair_labels == 0) & (pair_splits == "train")

    n_ict = int(ictal_mask.sum())
    n_art = int(art_nonictal_mask.sum())
    if n_ict < 2 or n_art < 2:
        return {"auc": float("nan"), "f1": float("nan"), "n_train_ictal": n_ict, "n_train_art_nonictal": n_art}

    x_ict = extract_fixed_tf_features(orig_p[ictal_mask], freqs, aff_ch_indices)
    x_art = extract_fixed_tf_features(aug_p[art_nonictal_mask], freqs, aff_ch_indices)
    X = np.concatenate([x_ict, x_art], axis=0)
    y = np.concatenate([np.ones(len(x_ict), dtype=np.int64), np.zeros(len(x_art), dtype=np.int64)])
    groups = np.concatenate([np.flatnonzero(ictal_mask), src_idx[art_nonictal_mask]])

    n_splits = min(5, len(np.unique(groups[y == 1])), len(np.unique(groups[y == 0])))
    if n_splits < 2:
        return {"auc": float("nan"), "f1": float("nan"), "n_train_ictal": n_ict, "n_train_art_nonictal": n_art}

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    probs = np.zeros(len(y), dtype=np.float64)
    preds = np.zeros(len(y), dtype=np.int64)
    for tr, te in sgkf.split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        probs[te] = clf.predict_proba(X[te])[:, 1]
        preds[te] = clf.predict(X[te])

    return {
        "auc": float(roc_auc_score(y, probs)),
        "f1": float(f1_score(y, preds)),
        "n_train_ictal": n_ict,
        "n_train_art_nonictal": n_art,
    }


def write_eda_report(
    out_path: Path,
    cfg: dict,
    patients: list,
    primary_oc: str,
    primary_tf: str,
    insp_summary: dict,
    win_summary: dict,
    pair_summary: dict,
    dl_summary: dict,
    patient_eda: dict,
    param_rows: list,
):
    total_edfs = sum(int(insp_summary[p]["available_edf_files"]) for p in patients)
    total_sz = sum(int(insp_summary[p]["n_seizures"]) for p in patients)
    total_ict_s = sum(float(insp_summary[p]["total_ictal_seconds"]) for p in patients)
    sources = sum(int(pair_summary["per_patient"][p][primary_oc]["source_windows"]) for p in patients)
    pairs = sum(int(pair_summary["per_patient"][p][primary_oc]["total_pairs"]) for p in patients)

    lines = [
        "# Complete Dataset Within-Subject EDA Report (CHB-MIT)",
        "",
        "## 1. Dataset, Splits & Artifact Pairs",
        "",
        f"- **Valid Patients ({len(patients)})**: {', '.join(f'`{p}`' for p in patients)}",
        f"- **Total EDF Recordings**: {total_edfs} | **Independent Seizures**: {total_sz} ({total_ict_s:.0f} s ictal)",
        f"- **Primary Configuration**: `{primary_oc}` + `{primary_tf}` | **Canonical Channels**: {len(cfg['canonical_channels'])} at {cfg['fs']} Hz",
        f"- **Total Clean Source Windows ({primary_oc})**: {sources:,} | **Paired Contaminated Windows (3×3)**: {pairs:,}",
        "- **Artifact Source**: " + cfg["artifact_config"]["source_description"],
        "- **Split Protocol**: Chronological within-subject EDF record-level split (`04_record_splits/`), followed by independent per-split nonictal sampling (`05_labeled_windows/`). All EDA feature separability checks use Training split windows only.",
        "",
        "| Patient | EDFs | Seizures | Ictal (s) | Train (I/N) | Val (I/N) | Test (I/N) | Total Clean | Total Pairs |",
        "|---|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for pid in patients:
        ins = insp_summary[pid]
        ws = win_summary["per_patient"][pid]["configs"][primary_oc]["by_split"]
        ps = pair_summary["per_patient"][pid][primary_oc]
        lines.append(
            f"| `{pid}` | {ins['available_edf_files']} | {ins['n_seizures']} | {ins['total_ictal_seconds']:.0f} | "
            f"{ws['train']['ictal']}/{ws['train']['nonictal']} | "
            f"{ws['validation']['ictal']}/{ws['validation']['nonictal']} | "
            f"{ws['test']['ictal']}/{ws['test']['nonictal']} | "
            f"{ps['source_windows']} | {ps['total_pairs']} |"
        )

    lines += [
        "",
        "## 2. Training-Split Feature Separability (Clean Ictal vs. Contaminated Nonictal)",
        "",
        "| Outer Config | Transform | Tensor `[C,F,T]` | Mean Train AUC | Mean Train F1 | Avg ms/window | KB/window |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in param_rows:
        lines.append(
            f"| `{r['outer_config']}` | `{r['transform_name']}` | `{r['tensor_shape_CFT']}` | "
            f"{r['mean_train_auc']:.4f} | {r['mean_train_f1']:.4f} | "
            f"{r['avg_ms_per_window']:.2f} | {r['uncompressed_kb_per_window']:.1f} |"
        )

    lines += [
        "",
        "## 3. DataLoader Verification",
        "",
    ]
    for chk in dl_summary["checks"]:
        fb = chk["first_batch"]
        shape_str = (
            f"x={fb['x']}"
            if chk["mode"] != "paired"
            else f"x_original={fb['x_original']}, x_augmented={fb['x_augmented']}"
        )
        lines.append(
            f"- `{chk['transform_name']}` (`mode={chk['mode']}`, `len={chk['dataset_len']}`): {shape_str}, "
            f"finite={chk['finite_check']}, label={chk['label_consistency_check']}, split={chk.get('split_consistency_check', 'PASS')}"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_week5_config()
    fs = float(cfg["fs"])
    seed = int(cfg["seed"])
    primary_oc = cfg["primary_outer_config"]
    primary_tf = cfg.get("primary_transform", "cwt_f32")
    canonical = list(cfg["canonical_channels"])
    ch_to_idx = {ch: i for i, ch in enumerate(canonical)}
    dual_ch_name = "FP1-F7"
    dual_ch_idx = ch_to_idx[dual_ch_name]
    dual_pair_indices = [ch_to_idx["FP1-F7"], ch_to_idx["FP2-F8"]]
    aff_union_indices = sorted(
        {ch_to_idx[c] for c in cfg["artifact_config"]["eog_channels"]}
        | {ch_to_idx[c] for c in cfg["artifact_config"]["emg_channels"]}
    )

    out_root = BASE / "09_eda_report"
    out_root.mkdir(parents=True, exist_ok=True)

    insp_summary = json.loads((BASE / "01_inspection_output" / "patient_summary.json").read_text(encoding="utf-8"))
    win_summary = json.loads((BASE / "05_labeled_windows" / "window_summary.json").read_text(encoding="utf-8"))
    pair_summary = json.loads((BASE / "06_artifact_pairs" / "artifact_pair_summary.json").read_text(encoding="utf-8"))
    bench_summary = json.loads((BASE / "07_tf_tensors" / "benchmark_summary.json").read_text(encoding="utf-8"))
    dl_summary = json.loads((BASE / "08_dataloader_verification" / "dataloader_verification.json").read_text(encoding="utf-8"))

    patients = list(win_summary.get("valid_patients", cfg["patients"]))
    patient_eda = {}

    for pid in patients:
        p_out = out_root / pid
        p_out.mkdir(parents=True, exist_ok=True)

        pair_path = BASE / "06_artifact_pairs" / pid / f"pairs_{primary_oc}.npz"
        cwt_path = BASE / "07_tf_tensors" / pid / f"tensors_{primary_oc}_{primary_tf}.npz"
        stft_path = BASE / "07_tf_tensors" / pid / f"tensors_{primary_oc}_stft_w0.5_ov75.npz"

        with np.load(pair_path, allow_pickle=False) as dp, np.load(cwt_path, allow_pickle=False) as dc:
            orig_w = dp["orig_windows"]
            aug_w = dp["augmented_windows"]
            art_masks = dp["artifact_masks"]
            src_idx = dp["pair_source_indices"]
            orig_labels = dp["orig_labels"]
            orig_wids = [str(v) for v in dp["orig_window_ids"]]
            orig_evts = [str(v) for v in dp["orig_event_ids"]]
            art_types = np.array([str(v) for v in dp["artifact_types"]])
            target_snrs = dp["target_snr_db"]

            cwt_orig = dc["orig_power"]
            cwt_aug = dc["aug_power"]
            cwt_f = dc["frequencies_hz"]
            cwt_t = dc["times_s"]

        stft_orig = stft_aug = stft_f = stft_t = None
        if stft_path.exists():
            with np.load(stft_path, allow_pickle=False) as ds:
                stft_orig = ds["orig_power"]
                stft_aug = ds["aug_power"]
                stft_f = ds["frequencies_hz"]
                stft_t = ds["times_s"]

        ictal_indices = np.flatnonzero(orig_labels == 1)
        nonictal_indices = np.flatnonzero(orig_labels == 0)
        rep_ictal = int(ictal_indices[len(ictal_indices) // 2])
        rep_nonictal = int(nonictal_indices[len(nonictal_indices) // 2])

        def find_pair(s_i: int, kind: str, snr: float = 0.0) -> int:
            matches = np.flatnonzero((src_idx == s_i) & (art_types == kind) & (np.isclose(target_snrs, snr)))
            return int(matches[0])

        # 1 & 2: Paired ictal & nonictal grids at 0 dB
        for tag, rep_i, fname in [
            ("Ictal", rep_ictal, "01_paired_ictal_eog_emg_mixed.png"),
            ("Nonictal", rep_nonictal, "02_paired_nonictal_eog_emg_mixed.png"),
        ]:
            p_eog = find_pair(rep_i, "eog", 0.0)
            p_emg = find_pair(rep_i, "emg", 0.0)
            p_mix = find_pair(rep_i, "mixed", 0.0)
            plot_paired_grid(
                out_path=p_out / fname,
                title=f"{pid} ({tag}, {dual_ch_name}) | {orig_wids[rep_i]} | Paired Injection at 0 dB",
                waveforms=[orig_w[rep_i, dual_ch_idx], aug_w[p_eog, dual_ch_idx], aug_w[p_emg, dual_ch_idx], aug_w[p_mix, dual_ch_idx]],
                masks=[None, art_masks[p_eog], art_masks[p_emg], art_masks[p_mix]],
                cwt_list=[cwt_orig[rep_i, dual_ch_idx], cwt_aug[p_eog, dual_ch_idx], cwt_aug[p_emg, dual_ch_idx], cwt_aug[p_mix, dual_ch_idx]],
                col_titles=[f"{tag} Orig", "+EOG (0 dB)", "+EMG (0 dB)", "+Mixed (0 dB)"],
                fs=fs,
                cwt_f=cwt_f,
                cwt_t=cwt_t,
                stft_list=(
                    [stft_orig[rep_i, dual_ch_idx], stft_aug[p_eog, dual_ch_idx], stft_aug[p_emg, dual_ch_idx], stft_aug[p_mix, dual_ch_idx]]
                    if stft_orig is not None
                    else None
                ),
                stft_f=stft_f,
                stft_t=stft_t,
            )

        # 3: Epileptic features vs. artifacts comparison
        p_ni_eog = find_pair(rep_nonictal, "eog", 0.0)
        p_ni_emg = find_pair(rep_nonictal, "emg", 0.0)
        p_ni_mix = find_pair(rep_nonictal, "mixed", 0.0)
        plot_paired_grid(
            out_path=p_out / "03_ictal_vs_artifacts_comparison.png",
            title=f"{pid} ({dual_ch_name}): Epileptic Features (Ictal Orig) vs. Artifacts on Nonictal (0 dB)",
            waveforms=[
                orig_w[rep_nonictal, dual_ch_idx],
                orig_w[rep_ictal, dual_ch_idx],
                aug_w[p_ni_eog, dual_ch_idx],
                aug_w[p_ni_emg, dual_ch_idx],
                aug_w[p_ni_mix, dual_ch_idx],
            ],
            masks=[None, None, art_masks[p_ni_eog], art_masks[p_ni_emg], art_masks[p_ni_mix]],
            cwt_list=[
                cwt_orig[rep_nonictal, dual_ch_idx],
                cwt_orig[rep_ictal, dual_ch_idx],
                cwt_aug[p_ni_eog, dual_ch_idx],
                cwt_aug[p_ni_emg, dual_ch_idx],
                cwt_aug[p_ni_mix, dual_ch_idx],
            ],
            col_titles=["Nonictal Orig", f"Ictal Orig ({orig_evts[rep_ictal]})", "Nonictal+EOG", "Nonictal+EMG", "Nonictal+Mixed"],
            fs=fs,
            cwt_f=cwt_f,
            cwt_t=cwt_t,
            stft_list=(
                [
                    stft_orig[rep_nonictal, dual_ch_idx],
                    stft_orig[rep_ictal, dual_ch_idx],
                    stft_aug[p_ni_eog, dual_ch_idx],
                    stft_aug[p_ni_emg, dual_ch_idx],
                    stft_aug[p_ni_mix, dual_ch_idx],
                ]
                if stft_orig is not None
                else None
            ),
            stft_f=stft_f,
            stft_t=stft_t,
        )

        # 4: Band power distribution & injection shift on CWT (FP1-F7 & FP2-F8)
        bp_orig = compute_band_powers(cwt_orig[:, dual_pair_indices, :, :], cwt_f).mean(axis=1)  # [N, 5]
        bp_aug = compute_band_powers(cwt_aug[:, dual_pair_indices, :, :], cwt_f).mean(axis=1)  # [M, 5]

        def rel_mean(bp_mat: np.ndarray) -> list:
            rel = bp_mat / np.maximum(bp_mat.sum(axis=-1, keepdims=True), 1e-12)
            return [round(float(v), 6) for v in rel.mean(axis=0)]

        pair_lbls = orig_labels[src_idx]
        group_rel_bands = {
            "Nonictal Orig": rel_mean(bp_orig[orig_labels == 0]),
            "Ictal Orig": rel_mean(bp_orig[orig_labels == 1]),
            "Nonictal+EOG": rel_mean(bp_aug[(pair_lbls == 0) & (art_types == "eog") & np.isclose(target_snrs, 0.0)]),
            "Nonictal+EMG": rel_mean(bp_aug[(pair_lbls == 0) & (art_types == "emg") & np.isclose(target_snrs, 0.0)]),
            "Nonictal+Mixed": rel_mean(bp_aug[(pair_lbls == 0) & (art_types == "mixed") & np.isclose(target_snrs, 0.0)]),
        }

        shift_db = {}
        for lbl_val, lbl_name in [(0, "Nonictal"), (1, "Ictal")]:
            for kind, k_disp in [("eog", "EOG"), ("emg", "EMG"), ("mixed", "Mixed")]:
                m = (pair_lbls == lbl_val) & (art_types == kind) & np.isclose(target_snrs, 0.0)
                diff = to_db(bp_aug[m]) - to_db(bp_orig[src_idx[m]])
                shift_db[f"{lbl_name} + {k_disp}"] = [round(float(v), 4) for v in diff.mean(axis=0)]

        snr_shift_db = {}
        for snr_v in cfg["artifact_config"]["snr_db"]:
            m = (pair_lbls == 0) & (art_types == "mixed") & np.isclose(target_snrs, float(snr_v))
            diff = to_db(bp_aug[m]) - to_db(bp_orig[src_idx[m]])
            snr_shift_db[f"{snr_v:g} dB"] = [round(float(v), 4) for v in diff.mean(axis=0)]

        plot_band_power_summary(
            p_out / "04_band_power_and_injection_shift.png",
            pid,
            group_rel_bands,
            shift_db,
            snr_shift_db,
        )

        p_metrics = {
            "patient_id": pid,
            "representative_ictal_window": orig_wids[rep_ictal],
            "representative_nonictal_window": orig_wids[rep_nonictal],
            "group_rel_bands": group_rel_bands,
            "shift_db": shift_db,
            "snr_shift_db_nonictal_mixed": snr_shift_db,
        }
        savejson(p_out / "patient_eda_metrics.json", p_metrics)
        patient_eda[pid] = p_metrics

        del orig_w, aug_w, cwt_orig, cwt_aug, stft_orig, stft_aug
        gc.collect()

    # 5: Split & seizure overview plot
    plot_split_and_seizure_overview(
        out_root / "05_split_and_seizure_overview.png", patients, win_summary, insp_summary, primary_oc
    )

    # 6: Training-only feature separability across all active (outer_config, transform_name) bundles
    bench_lookup = {(a["outer_config"], a["transform_name"]): a for a in bench_summary["aggregates"]}
    param_rows = []
    for outer_cfg in get_active_outer_configs(cfg):
        for t_name in get_active_transforms(cfg, outer_cfg):
            b_info = bench_lookup.get((outer_cfg, t_name), {})
            row = {
                "outer_config": outer_cfg,
                "transform_name": t_name,
                "transform_type": cfg["transform_configs"][t_name]["transform"],
                "tensor_shape_CFT": b_info.get("tensor_shape_CFT", ""),
                "avg_ms_per_window": b_info.get("avg_ms_per_window", 0.0),
                "uncompressed_kb_per_window": b_info.get("uncompressed_kb_per_window", 0.0),
            }
            aucs, f1s = [], []
            for pid in patients:
                t_path = BASE / "07_tf_tensors" / pid / f"tensors_{outer_cfg}_{t_name}.npz"
                res = evaluate_train_separability(t_path, aff_union_indices, seed)
                row[f"{pid}_train_auc"] = round(res["auc"], 4) if np.isfinite(res["auc"]) else ""
                row[f"{pid}_train_f1"] = round(res["f1"], 4) if np.isfinite(res["f1"]) else ""
                if np.isfinite(res["auc"]):
                    aucs.append(res["auc"])
                if np.isfinite(res["f1"]):
                    f1s.append(res["f1"])
            row["mean_train_auc"] = round(float(np.mean(aucs)), 4) if aucs else 0.0
            row["mean_train_f1"] = round(float(np.mean(f1s)), 4) if f1s else 0.0
            param_rows.append(row)

    if param_rows:
        savecsv(out_root / "parameter_comparison.csv", param_rows)
    savejson(
        out_root / "eda_metrics.json",
        {
            "patients": patients,
            "primary_outer_config": primary_oc,
            "primary_transform": primary_tf,
            "patient_eda": patient_eda,
            "train_only_separability": param_rows,
        },
    )
    write_eda_report(
        out_root / "EDA_report.md",
        cfg,
        patients,
        primary_oc,
        primary_tf,
        insp_summary,
        win_summary,
        pair_summary,
        dl_summary,
        patient_eda,
        param_rows,
    )
    print(f"Stage 09 completed: {out_root}")


if __name__ == "__main__":
    main()
