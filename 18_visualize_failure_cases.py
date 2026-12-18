"""Step 18: Within-Subject Failure Case Visualization & Dynamic Week 8 Acceptance Audit.

Selects representative -5 dB Correct-to-Wrong (new_fp and new_fn) Testing-split
failure cases from Baseline E0 Model A across EOG, EMG, and Mixed artifacts,
renders waveform, CWT scalogram, SNR progression, and Model A vs Model B
comparison figures, and writes the dynamically-validated acceptance_checks.json.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from chbmit_pipeline import BASE, plt, readcsv, savecsv, savejson
from week8_utils import (
    ARTIFACTS_ORDERED,
    SNR_ORDERED_WEAK_TO_STRONG,
    input_fingerprints,
    load_week8_config,
    parse_bool,
    parse_snr,
    savecsv_allow_empty,
)

OUT_DIR = BASE / "18_failure_case_visualization"
FIG_FP_DIR = OUT_DIR / "figures" / "false_positive"
FIG_FN_DIR = OUT_DIR / "figures" / "false_negative"
FIG_SNR_DIR = OUT_DIR / "figures" / "snr_progression"
FIG_CMP_DIR = OUT_DIR / "figures" / "model_comparison"

LOG_EPS = 1e-12
LABEL_STR = {0: "Nonictal (0)", 1: "Ictal (1)"}


def _power_to_db(power: np.ndarray) -> np.ndarray:
    return (10.0 * np.log10(np.maximum(power.astype(np.float64), 0.0) + LOG_EPS)).astype(np.float32)


def _str_list(arr: np.ndarray) -> List[str]:
    return [str(x) for x in arr.tolist()]


class PatientNPZCache:
    """Caches Step 06 waveform NPZs and Step 07 CWT NPZs per patient (read-only)."""

    def __init__(self, cfg: Dict[str, Any]):
        self.oc = cfg["outer_config"]
        self.tf_name = cfg["transform"]
        self._wf_cache: Dict[str, Dict[str, Any]] = {}
        self._cwt_cache: Dict[str, Dict[str, Any]] = {}

    def get_wf(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._wf_cache:
            path = BASE / "06_artifact_pairs" / patient_id / f"pairs_{self.oc}.npz"
            with np.load(path, allow_pickle=False) as d:
                orig_ids = _str_list(d["orig_window_ids"])
                pair_ids = _str_list(d["pair_ids"])
                self._wf_cache[patient_id] = {
                    "path": str(path),
                    "orig_windows": np.array(d["orig_windows"], dtype=np.float32),
                    "augmented_windows": np.array(d["augmented_windows"], dtype=np.float32),
                    "orig_window_ids": orig_ids,
                    "pair_ids": pair_ids,
                    "orig_idx": {wid: idx for idx, wid in enumerate(orig_ids)},
                    "pair_idx": {pid: idx for idx, pid in enumerate(pair_ids)},
                    "pair_source_indices": np.array(d["pair_source_indices"], dtype=np.int64),
                    "channel_names": _str_list(d["channel_names"]),
                    "sampling_rate_hz": float(np.asarray(d["sampling_rate_hz"]).reshape(-1)[0]),
                    "affected_channel_masks": np.array(d["affected_channel_masks"], dtype=bool),
                    "orig_labels": np.array(d["orig_labels"], dtype=np.int64),
                    "pair_labels": np.array(d["pair_labels"], dtype=np.int64),
                    "artifact_types": _str_list(d["artifact_types"]),
                    "target_snr_db": np.array(d["target_snr_db"], dtype=np.float64),
                }
        return self._wf_cache[patient_id]

    def get_cwt(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._cwt_cache:
            path = BASE / "07_tf_tensors" / patient_id / f"tensors_{self.oc}_{self.tf_name}.npz"
            with np.load(path, allow_pickle=False) as d:
                orig_ids = _str_list(d["orig_window_ids"])
                pair_ids = _str_list(d["pair_ids"])
                self._cwt_cache[patient_id] = {
                    "path": str(path),
                    "orig_power": np.array(d["orig_power"], dtype=np.float32),
                    "aug_power": np.array(d["aug_power"], dtype=np.float32),
                    "frequencies_hz": np.array(d["frequencies_hz"], dtype=np.float64),
                    "times_s": np.array(d["times_s"], dtype=np.float64),
                    "orig_window_ids": orig_ids,
                    "pair_ids": pair_ids,
                    "orig_idx": {wid: idx for idx, wid in enumerate(orig_ids)},
                    "pair_idx": {pid: idx for idx, pid in enumerate(pair_ids)},
                    "pair_source_indices": np.array(d["pair_source_indices"], dtype=np.int64),
                    "channel_names": _str_list(d["channel_names"]),
                    "orig_labels": np.array(d["orig_labels"], dtype=np.int64),
                    "pair_labels": np.array(d["pair_labels"], dtype=np.int64),
                    "artifact_types": _str_list(d["artifact_types"]),
                    "target_snr_db": np.array(d["target_snr_db"], dtype=np.float64),
                }
        return self._cwt_cache[patient_id]

    def fetch_pair_arrays(
        self,
        patient_id: str,
        window_id: str,
        pair_id: str,
        expected_label: int,
        expected_artifact: str,
        expected_snr: int,
        canonical_channels: Sequence[str],
    ) -> Dict[str, Any]:
        wf = self.get_wf(patient_id)
        cwt = self.get_cwt(patient_id)

        wf_i = wf["orig_idx"][window_id]
        wf_j = wf["pair_idx"][pair_id]
        assert int(wf["pair_source_indices"][wf_j]) == wf_i
        assert int(wf["orig_labels"][wf_i]) == expected_label
        assert int(wf["pair_labels"][wf_j]) == expected_label
        assert wf["artifact_types"][wf_j] == expected_artifact
        assert int(round(wf["target_snr_db"][wf_j])) == expected_snr
        assert wf["channel_names"] == list(canonical_channels)

        cwt_i = cwt["orig_idx"][window_id]
        cwt_j = cwt["pair_idx"][pair_id]
        assert int(cwt["pair_source_indices"][cwt_j]) == cwt_i
        assert int(cwt["orig_labels"][cwt_i]) == expected_label
        assert int(cwt["pair_labels"][cwt_j]) == expected_label
        assert cwt["artifact_types"][cwt_j] == expected_artifact
        assert int(round(cwt["target_snr_db"][cwt_j])) == expected_snr
        assert cwt["channel_names"] == list(canonical_channels)

        return {
            "clean_wf": wf["orig_windows"][wf_i],
            "cont_wf": wf["augmented_windows"][wf_j],
            "fs": wf["sampling_rate_hz"],
            "affected_mask": wf["affected_channel_masks"][wf_j],
            "channel_names": wf["channel_names"],
            "clean_db": _power_to_db(cwt["orig_power"][cwt_i]),
            "cont_db": _power_to_db(cwt["aug_power"][cwt_j]),
            "frequencies_hz": cwt["frequencies_hz"],
            "times_s": cwt["times_s"],
            "wf_npz_path": wf["path"],
            "cwt_npz_path": cwt["path"],
        }


def _select_channel(affected_mask: np.ndarray, channel_names: Sequence[str]) -> Tuple[int, str, str]:
    affected_indices = [idx for idx, flag in enumerate(affected_mask.tolist()) if flag]
    if affected_indices:
        ch_idx = affected_indices[0]
        return ch_idx, channel_names[ch_idx], "first_affected_channel_in_canonical_order"
    return 0, channel_names[0], "fallback_first_canonical_channel_no_affected_flag"


def _select_primary_cases(
    paired_rows: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    primary_stage = cfg["case_priority"]["stage"]
    primary_tc = cfg["case_priority"]["train_condition"]
    target_snr = int(cfg["high_intensity_db"])

    selected: List[Dict[str, Any]] = []
    used_windows = set()
    used_patients = set()
    slot_summary: Dict[str, Any] = {}
    missing_slots: List[Dict[str, Any]] = []

    for artifact in ARTIFACTS_ORDERED:
        for error_kind in ("new_fp", "new_fn"):
            slot_name = f"{artifact}_{error_kind}"
            candidates = [
                r for r in paired_rows
                if r["stage"] == primary_stage
                and r["train_condition"] == primary_tc
                and r["snr_db"] == target_snr
                and r["artifact_type"] == artifact
                and r["transition"] == "CW"
                and r[error_kind]
            ]
            candidates.sort(
                key=lambda r: (-r["abs_delta_p"], r["patient_id"], r["window_id"], r["pair_id"])
            )

            if not candidates:
                reason = (
                    f"No {error_kind} (transition=CW) candidates found in Testing split for "
                    f"stage={primary_stage}, train_condition={primary_tc}, "
                    f"artifact={artifact}, snr_db={target_snr}."
                )
                missing_slots.append({"slot": slot_name, "candidate_count": 0, "reason": reason})
                slot_summary[slot_name] = {
                    "candidate_count": 0,
                    "selected": False,
                    "reason": reason,
                }
                continue

            chosen = None
            rule_used = ""
            for c in candidates:
                win_key = (c["patient_id"], c["window_id"])
                if c["patient_id"] not in used_patients and win_key not in used_windows:
                    chosen = c
                    rule_used = "top_abs_delta_p_unused_patient_and_window"
                    break
            if chosen is None:
                for c in candidates:
                    win_key = (c["patient_id"], c["window_id"])
                    if win_key not in used_windows:
                        chosen = c
                        rule_used = "top_abs_delta_p_unused_window"
                        break
            if chosen is None:
                chosen = candidates[0]
                rule_used = "top_abs_delta_p_duplicate_window_fallback"

            win_key = (chosen["patient_id"], chosen["window_id"])
            dup_flag = win_key in used_windows
            used_windows.add(win_key)
            used_patients.add(chosen["patient_id"])

            case_entry = dict(chosen)
            case_entry["slot"] = slot_name
            case_entry["error_kind"] = error_kind
            case_entry["candidate_count"] = len(candidates)
            case_entry["selection_rule"] = rule_used
            case_entry["duplicate_source_window"] = dup_flag
            selected.append(case_entry)
            slot_summary[slot_name] = {
                "candidate_count": len(candidates),
                "selected": True,
                "patient_id": chosen["patient_id"],
                "window_id": chosen["window_id"],
                "pair_id": chosen["pair_id"],
                "abs_delta_p": chosen["abs_delta_p"],
                "selection_rule": rule_used,
                "duplicate_source_window": dup_flag,
            }

    return selected, {"slots": slot_summary, "missing_slots": missing_slots}


def _plot_failure_case(
    case: Dict[str, Any],
    arrays: Dict[str, Any],
    ch_idx: int,
    ch_name: str,
    win_meta: Dict[str, str],
    pair_meta: Dict[str, str],
    out_path: Path,
    dpi: int = 300,
) -> None:
    clean_wf = arrays["clean_wf"][ch_idx]
    cont_wf = arrays["cont_wf"][ch_idx]
    fs = arrays["fs"]
    t_wf = np.arange(len(clean_wf), dtype=np.float64) / fs

    clean_db = arrays["clean_db"][ch_idx]
    cont_db = arrays["cont_db"][ch_idx]
    diff_db = cont_db - clean_db
    freqs = arrays["frequencies_hz"]
    times = arrays["times_s"]

    inj_start = float(pair_meta.get("injection_start_s", "0") or 0.0)
    inj_stop = float(pair_meta.get("injection_stop_s", "2") or 2.0)

    wf_lim = max(float(np.max(np.abs(clean_wf))), float(np.max(np.abs(cont_wf))), 1.0) * 1.12
    cwt_vmin = float(min(np.percentile(clean_db, 2), np.percentile(cont_db, 2)))
    cwt_vmax = float(max(np.percentile(clean_db, 99), np.percentile(cont_db, 99)))
    if cwt_vmax <= cwt_vmin:
        cwt_vmax = cwt_vmin + 1.0
    diff_abs = max(float(np.percentile(np.abs(diff_db), 99)), 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t_wf, clean_wf, color="#2b5c8f", lw=0.9)
    ax.set_ylim(-wf_lim, wf_lim)
    ax.set_xlim(0.0, t_wf[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (z-score)")
    ax.set_title(f"Clean EEG Waveform ({ch_name})")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.axvspan(inj_start, inj_stop, color="#f4a261", alpha=0.25, label=f"Injection [{inj_start:.2f}, {inj_stop:.2f}] s")
    ax.plot(t_wf, cont_wf, color="#d95f02", lw=0.9)
    ax.set_ylim(-wf_lim, wf_lim)
    ax.set_xlim(0.0, t_wf[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (z-score)")
    ax.set_title(f"Contaminated Waveform ({case['artifact_type'].upper()}, {case['snr_db']} dB)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.axis("off")
    err_label = "New False Positive (CW)" if case["error_kind"] == "new_fp" else "New False Negative (CW)"
    ev_str = case["event_id"] if case["event_id"] else "N/A (nonictal)"
    t_start = win_meta.get("start_seconds", "?")
    t_stop = win_meta.get("stop_seconds", "?")
    achieved_snr = pair_meta.get("achieved_snr_db", "?")
    lines = [
        f"Error Type: {err_label}",
        f"Stage / Model: Baseline E0 | Model A (Clean-trained)",
        f"Patient / Split: {case['patient_id']} | Testing Split",
        f"Record / Time: {case['record_id']} ({t_start}–{t_stop} s)",
        f"Event ID: {ev_str}",
        f"Window ID: {case['window_id']}",
        f"Pair ID: {case['pair_id']}",
        f"Channel: {ch_name} (first affected, canonical order)",
        f"Artifact / SNR: {case['artifact_type'].upper()} | Target {case['snr_db']} dB (Ach. {achieved_snr} dB)",
        f"True Label: {LABEL_STR[case['y_true']]}",
        f"Clean -> p_ictal={case['clean_p']:.4f}, pred={case['clean_pred']} (Correct)",
        f"Cont. -> p_ictal={case['cont_p']:.4f}, pred={case['cont_pred']} (Wrong)",
        f"Delta p_ictal: {case['delta_p']:+.4f} | Delta p_true: {case['delta_p_true']:+.4f}",
        "",
        "Note: Extreme CW case selected by max |Delta p|;",
        "illustrative only, not overall error rate.",
    ]
    ax.text(
        0.02, 0.96, "\n".join(lines),
        va="top", ha="left", fontsize=8.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f7f7", edgecolor="#cccccc"),
        transform=ax.transAxes,
    )

    ax = axes[1, 0]
    ax.pcolormesh(times, freqs, clean_db, shading="auto", cmap="viridis", vmin=cwt_vmin, vmax=cwt_vmax)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8, 16, 32, 40])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Clean CWT Scalogram ({ch_name})")

    ax = axes[1, 1]
    im1 = ax.pcolormesh(times, freqs, cont_db, shading="auto", cmap="viridis", vmin=cwt_vmin, vmax=cwt_vmax)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8, 16, 32, 40])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Contaminated CWT ({case['artifact_type'].upper()}, {case['snr_db']} dB)")
    cbar1 = fig.colorbar(im1, ax=[axes[1, 0], axes[1, 1]], shrink=0.92, pad=0.02)
    cbar1.set_label("Power (dB)")

    ax = axes[1, 2]
    im2 = ax.pcolormesh(times, freqs, diff_db, shading="auto", cmap="RdBu_r", vmin=-diff_abs, vmax=diff_abs)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8, 16, 32, 40])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Power Diff: Cont. - Clean (dB)\n[Signal diff only, not CNN importance]")
    cbar2 = fig.colorbar(im2, ax=ax, shrink=0.92, pad=0.02)
    cbar2.set_label("Delta Power (dB)")

    fig.suptitle(
        f"Failure Case [{case['slot'].upper()}] | Patient {case['patient_id']} | {case['window_id']} | {ch_name}",
        fontsize=12, fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_snr_progression(
    case: Dict[str, Any],
    snr_rows: Dict[int, Dict[str, Any]],
    cache: PatientNPZCache,
    ch_idx: int,
    ch_name: str,
    canonical_channels: Sequence[str],
    out_path: Path,
    dpi: int = 300,
) -> None:
    db_maps: List[Tuple[str, np.ndarray]] = []
    probs: List[float] = []
    preds: List[int] = []

    first_row = snr_rows[5]
    arr_first = cache.fetch_pair_arrays(
        case["patient_id"], case["window_id"], first_row["pair_id"],
        case["y_true"], case["artifact_type"], 5, canonical_channels,
    )
    freqs = arr_first["frequencies_hz"]
    times = arr_first["times_s"]
    db_maps.append(("Clean", arr_first["clean_db"][ch_idx]))
    probs.append(first_row["clean_p"])
    preds.append(first_row["clean_pred"])

    for snr in SNR_ORDERED_WEAK_TO_STRONG:
        r = snr_rows[snr]
        arr = cache.fetch_pair_arrays(
            case["patient_id"], case["window_id"], r["pair_id"],
            case["y_true"], case["artifact_type"], snr, canonical_channels,
        )
        db_maps.append((f"{snr:+d} dB", arr["cont_db"][ch_idx]))
        probs.append(r["cont_p"])
        preds.append(r["cont_pred"])

    vmin = float(min(np.percentile(m, 2) for _, m in db_maps))
    vmax = float(max(np.percentile(m, 99) for _, m in db_maps))
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig = plt.figure(figsize=(15.0, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 0.9])

    spec_axes = []
    im = None
    for idx, (lbl, db_map) in enumerate(db_maps):
        ax = fig.add_subplot(gs[0, idx])
        spec_axes.append(ax)
        im = ax.pcolormesh(times, freqs, db_map, shading="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 4, 8, 16, 32, 40])
        ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Time (s)")
        if idx == 0:
            ax.set_ylabel("Frequency (Hz)")
        ax.set_title(f"{lbl}\np_ictal={probs[idx]:.3f} (pred={preds[idx]})", fontsize=9.5)

    cbar = fig.colorbar(im, ax=spec_axes, shrink=0.92, pad=0.015)
    cbar.set_label("Power (dB)")

    ax_p = fig.add_subplot(gs[1, :])
    x_pos = np.arange(4)
    x_labels = ["Clean", "+5 dB", "0 dB", "-5 dB"]
    ax_p.plot(x_pos, probs, marker="o", lw=2.2, color="#d95f02", label="Model A (Baseline E0) p_ictal")
    ax_p.axhline(0.5, color="#555555", ls="--", lw=1.2, label="Decision Threshold (0.5)")
    for xi, pi, pred_i in zip(x_pos, probs, preds):
        status = "OK" if pred_i == case["y_true"] else "ERR"
        ax_p.annotate(
            f"{pi:.3f} ({status})",
            (xi, pi),
            textcoords="offset points",
            xytext=(0, 8 if pi < 0.85 else -14),
            ha="center",
            fontsize=8.5,
        )
    ax_p.set_xticks(x_pos)
    ax_p.set_xticklabels(x_labels)
    ax_p.set_ylim(-0.05, 1.08)
    ax_p.set_ylabel("Predicted Ictal Probability (p_ictal)")
    ax_p.set_title(
        f"SNR Severity Progression | Patient {case['patient_id']} | {case['window_id']} | "
        f"True={LABEL_STR[case['y_true']]} | {case['artifact_type'].upper()} | Channel {ch_name}",
        fontsize=10.5,
    )
    ax_p.legend(loc="best", fontsize=9)
    ax_p.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_model_comparison(
    case: Dict[str, Any],
    snr_rows_a: Dict[int, Dict[str, Any]],
    snr_rows_b: Dict[int, Dict[str, Any]],
    ch_name: str,
    out_path: Path,
    dpi: int = 300,
) -> Dict[str, Any]:
    x_pos = np.arange(4)
    x_labels = ["Clean", "+5 dB", "0 dB", "-5 dB"]
    probs_a = [snr_rows_a[5]["clean_p"]] + [snr_rows_a[s]["cont_p"] for s in SNR_ORDERED_WEAK_TO_STRONG]
    probs_b = [snr_rows_b[5]["clean_p"]] + [snr_rows_b[s]["cont_p"] for s in SNR_ORDERED_WEAK_TO_STRONG]

    b_neg5 = snr_rows_b[-5]
    b_same_error = bool(b_neg5[case["error_kind"]])
    b_neg5_wrong = bool(b_neg5["cont_pred"] != case["y_true"])
    b_status_str = (
        f"Model B at -5 dB: transition={b_neg5['transition']}, "
        f"p_ictal={b_neg5['cont_p']:.4f}, pred={b_neg5['cont_pred']} "
        f"({'SAME ' + case['error_kind'] if b_same_error else ('Wrong (WW)' if b_neg5_wrong else 'Correct')})"
    )

    fig, ax = plt.subplots(figsize=(8.6, 4.9), constrained_layout=True)
    ax.plot(x_pos, probs_a, marker="o", lw=2.2, color="#d95f02", label="Model A (Clean-trained)")
    ax.plot(x_pos, probs_b, marker="s", lw=2.2, color="#1b9e77", label="Model B (Contaminated-trained)")
    ax.axhline(0.5, color="#555555", ls="--", lw=1.2, label="Threshold (0.5)")

    for xi, pa, pb in zip(x_pos, probs_a, probs_b):
        ax.annotate(f"{pa:.3f}", (xi, pa), textcoords="offset points", xytext=(-14, 7), fontsize=8, color="#d95f02")
        ax.annotate(f"{pb:.3f}", (xi, pb), textcoords="offset points", xytext=(8, -12), fontsize=8, color="#1b9e77")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.06, 1.08)
    ax.set_ylabel("Predicted Ictal Probability (p_ictal)")
    ax.set_title(
        f"Baseline E0: Model A vs Model B | {case['slot'].upper()} | Patient {case['patient_id']} ({case['window_id']})\n"
        f"True={LABEL_STR[case['y_true']]} | {case['artifact_type'].upper()} | Ch {ch_name} | {b_status_str}",
        fontsize=9.2,
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

    return {
        "model_b_clean_p": float(b_neg5["clean_p"]),
        "model_b_neg5_p": float(b_neg5["cont_p"]),
        "model_b_neg5_pred": int(b_neg5["cont_pred"]),
        "model_b_neg5_transition": str(b_neg5["transition"]),
        "model_b_same_new_error": b_same_error,
        "model_b_neg5_wrong": b_neg5_wrong,
    }


def _build_acceptance_checks(
    cfg: Dict[str, Any],
    selected_cases: Sequence[Dict[str, Any]],
    selection_info: Dict[str, Any],
) -> Dict[str, Any]:
    eval_audit = json.loads((BASE / "15_performance_evaluation" / "evaluation_audit.json").read_text(encoding="utf-8"))
    perf_pat = readcsv(BASE / "15_performance_evaluation" / "performance_by_patient.csv")
    perf_ms = readcsv(BASE / "15_performance_evaluation" / "performance_mean_std.csv")
    deg_pat = readcsv(BASE / "16_accuracy_degradation" / "degradation_by_patient.csv")
    deg_ms = readcsv(BASE / "16_accuracy_degradation" / "degradation_mean_std.csv")
    paired = readcsv(BASE / "17_baseline_error_analysis" / "paired_predictions.csv")
    err_pat = readcsv(BASE / "17_baseline_error_analysis" / "error_transitions_by_patient.csv")
    err_ms = readcsv(BASE / "17_baseline_error_analysis" / "error_transitions_mean_std.csv")
    hi_fail = readcsv(BASE / "17_baseline_error_analysis" / "high_intensity_failures.csv")

    ka = eval_audit["key_and_manifest_audit"]
    ra = eval_audit["reinference_audit"]
    s14 = eval_audit["stage14_cross_check"]

    valid_patients = list(ka["valid_patients"])
    P = len(valid_patients)
    N = int(ka["unique_test_source_windows"])

    neg5_all = [r for r in paired if int(r["snr_db"]) == -5]
    neg5_base_a = [r for r in neg5_all if r["stage"] == "baseline" and r["train_condition"] == "clean"]
    combo_pat = [r for r in deg_pat if r["group_type"] == "artifact_snr"]

    summary_equal_weight = []
    for stage in cfg["stages"]:
        for tc in cfg["train_conditions"]:
            row_deg = [
                r for r in deg_ms
                if r["stage"] == stage and r["train_condition"] == tc and r["group_type"] == "overall"
            ][0]
            summary_equal_weight.append({
                "stage": stage,
                "train_condition": tc,
                "clean_acc_mean": float(row_deg["accuracy_clean_mean"]),
                "cont_acc_mean": float(row_deg["accuracy_cont_mean"]),
                "acc_drop_pp_mean": float(row_deg["accuracy_drop_pp_mean"]),
                "clean_macro_f1_mean": float(row_deg["macro_f1_clean_mean"]),
                "cont_macro_f1_mean": float(row_deg["macro_f1_cont_mean"]),
            })

    deg_lookup = {
        (r["stage"], r["patient_id"], r["train_condition"], r["group_type"], r["artifact_type"], str(r["snr_db"])): float(r["accuracy_drop"])
        for r in deg_pat
    }
    max_step16_17_diff = 0.0
    for r in err_pat:
        key = (r["stage"], r["patient_id"], r["train_condition"], r["group_type"], r["artifact_type"], str(r["snr_db"]))
        diff = abs(((int(r["cw"]) - int(r["wc"])) / int(r["n_pairs"])) - deg_lookup[key])
        if diff > max_step16_17_diff:
            max_step16_17_diff = diff

    checks = {
        "valid_patients_positive": P >= 1,
        "test_source_windows_positive": N >= 1,
        "checkpoints_4P_loaded": len(eval_audit["checkpoints"]) == 4 * P,
        "total_predictions_40N": ka["total_prediction_rows"] == 40 * N,
        "clean_predictions_4N": ka["clean_prediction_rows"] == 4 * N,
        "contaminated_predictions_36N": ka["contaminated_prediction_rows"] == 36 * N,
        "performance_by_patient_8P": len(perf_pat) == 8 * P,
        "artifact_snr_patient_36P": len(combo_pat) == 36 * P,
        "degradation_by_patient_64P": len(deg_pat) == 64 * P,
        "degradation_mean_std_64": len(deg_ms) == 64,
        "paired_predictions_36N": len(paired) == 36 * N,
        "neg5_all_pairs_12N": len(neg5_all) == 12 * N,
        "neg5_baseline_a_pairs_3N": len(neg5_base_a) == 3 * N,
        "error_transitions_by_patient_64P": len(err_pat) == 64 * P,
        "error_transitions_mean_std_64": len(err_ms) == 64,
        "reinference_passed": ra["status"] == "PASS" and float(ra["max_abs_prob_diff"]) <= 1e-6,
        "stage14_crosscheck_passed": float(s14["max_float_error_vs_stage14"]) <= 1e-9,
        "step16_step17_identity_passed": max_step16_17_diff < 1e-12,
        "reused_baseline_exact_match": float(ka["reused_baseline_max_prob_diff"]) <= 1e-12,
        "all_predictions_strictly_test_split": bool(ka["all_predictions_strictly_test_split"]),
    }

    return {
        "all_passed": all(checks.values()),
        "strategy": "within_subject",
        "valid_patients": valid_patients,
        "dynamic_scale": {"P_valid_patients": P, "N_test_source_windows": N},
        "checks": checks,
        "counts": {
            "n_patients_P": P,
            "n_test_source_windows_N": N,
            "n_test_source_nonictal": ka["unique_test_source_nonictal"],
            "n_test_source_ictal": ka["unique_test_source_ictal"],
            "n_test_contaminated_windows_9N": 9 * N,
            "checkpoints_loaded_4P": len(eval_audit["checkpoints"]),
            "total_prediction_rows_40N": ka["total_prediction_rows"],
            "clean_prediction_rows_4N": ka["clean_prediction_rows"],
            "contaminated_prediction_rows_36N": ka["contaminated_prediction_rows"],
            "performance_by_patient_rows_8P": len(perf_pat),
            "artifact_snr_patient_rows_36P": len(combo_pat),
            "degradation_by_patient_rows_64P": len(deg_pat),
            "degradation_mean_std_rows": len(deg_ms),
            "paired_predictions_rows_36N": len(paired),
            "neg5_all_pairs_rows_12N": len(neg5_all),
            "neg5_baseline_a_pairs_rows_3N": len(neg5_base_a),
            "high_intensity_failures_rows": len(hi_fail),
            "selected_primary_cases": len(selected_cases),
        },
        "numerical_errors": {
            "reinference_max_abs_diff": float(ra["max_abs_prob_diff"]),
            "stage14_max_metric_diff": float(s14["max_float_error_vs_stage14"]),
            "step16_step17_max_identity_diff": max_step16_17_diff,
            "reused_baseline_max_abs_diff": float(ka["reused_baseline_max_prob_diff"]),
        },
        "summary_equal_weight_patients": summary_equal_weight,
        "case_selection": selection_info,
        "input_fingerprints": input_fingerprints(cfg, valid_patients),
    }


def main() -> None:
    cfg = load_week8_config()
    dpi = int(cfg.get("figure_dpi", 300))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_FP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_FN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_SNR_DIR.mkdir(parents=True, exist_ok=True)
    FIG_CMP_DIR.mkdir(parents=True, exist_ok=True)

    raw_paired = readcsv(BASE / "17_baseline_error_analysis" / "paired_predictions.csv")
    paired_rows: List[Dict[str, Any]] = []
    for r in raw_paired:
        paired_rows.append({
            "stage": r["stage"],
            "patient_id": r["patient_id"],
            "checkpoint": r["checkpoint"],
            "train_condition": r["train_condition"],
            "record_id": r["record_id"],
            "event_id": r["event_id"],
            "window_id": r["window_id"],
            "pair_id": r["pair_id"],
            "artifact_type": r["artifact_type"],
            "snr_db": parse_snr(r["snr_db"]),
            "y_true": int(r["y_true"]),
            "clean_pred": int(r["clean_pred"]),
            "cont_pred": int(r["cont_pred"]),
            "clean_p": float(r["clean_p"]),
            "cont_p": float(r["cont_p"]),
            "transition": r["transition"],
            "new_fp": parse_bool(r["new_fp"]),
            "new_fn": parse_bool(r["new_fn"]),
            "flip": parse_bool(r["flip"]),
            "delta_p": float(r["delta_p"]),
            "abs_delta_p": float(r["abs_delta_p"]),
            "delta_p_true": float(r["delta_p_true"]),
        })

    by_window_art: Dict[Tuple[str, str, str, str, str], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in paired_rows:
        k = (r["stage"], r["train_condition"], r["patient_id"], r["window_id"], r["artifact_type"])
        by_window_art[k][r["snr_db"]] = r

    oc = cfg["outer_config"]
    win_manifest = {
        (r["patient_id"], r["window_id"]): r
        for r in readcsv(BASE / "05_labeled_windows" / f"window_manifest_{oc}.csv")
    }
    pair_manifest = {
        (r["patient_id"], r["pair_id"]): r
        for r in readcsv(BASE / "06_artifact_pairs" / f"pair_manifest_{oc}.csv")
    }
    canonical_channels = json.loads(
        (BASE / "05_labeled_windows" / "window_summary.json").read_text(encoding="utf-8")
    )["canonical_channels"]

    selected_cases, selection_info = _select_primary_cases(paired_rows, cfg)
    cache = PatientNPZCache(cfg)

    selected_csv_rows: List[Dict[str, Any]] = []
    metadata_cases: List[Dict[str, Any]] = []

    for case in selected_cases:
        arrays = cache.fetch_pair_arrays(
            case["patient_id"],
            case["window_id"],
            case["pair_id"],
            case["y_true"],
            case["artifact_type"],
            case["snr_db"],
            canonical_channels,
        )
        ch_idx, ch_name, ch_rule = _select_channel(arrays["affected_mask"], arrays["channel_names"])
        win_meta = win_manifest[(case["patient_id"], case["window_id"])]
        pair_meta = pair_manifest[(case["patient_id"], case["pair_id"])]

        case_fig_dir = FIG_FP_DIR if case["error_kind"] == "new_fp" else FIG_FN_DIR
        case_fig_path = case_fig_dir / f"case_{case['slot']}_{case['patient_id']}.png"
        snr_fig_path = FIG_SNR_DIR / f"snr_prog_{case['slot']}_{case['patient_id']}.png"
        cmp_fig_path = FIG_CMP_DIR / f"model_cmp_{case['slot']}_{case['patient_id']}.png"

        _plot_failure_case(case, arrays, ch_idx, ch_name, win_meta, pair_meta, case_fig_path, dpi=dpi)

        key_a = (case["stage"], "clean", case["patient_id"], case["window_id"], case["artifact_type"])
        key_b = (case["stage"], "contaminated", case["patient_id"], case["window_id"], case["artifact_type"])
        snr_rows_a = by_window_art[key_a]
        snr_rows_b = by_window_art[key_b]

        _plot_snr_progression(case, snr_rows_a, cache, ch_idx, ch_name, canonical_channels, snr_fig_path, dpi=dpi)
        cmp_info = _plot_model_comparison(case, snr_rows_a, snr_rows_b, ch_name, cmp_fig_path, dpi=dpi)

        csv_row = {
            "slot": case["slot"],
            "error_kind": case["error_kind"],
            "stage": case["stage"],
            "train_condition": case["train_condition"],
            "checkpoint": case["checkpoint"],
            "patient_id": case["patient_id"],
            "record_id": case["record_id"],
            "start_seconds": win_meta.get("start_seconds", ""),
            "stop_seconds": win_meta.get("stop_seconds", ""),
            "event_id": case["event_id"],
            "window_id": case["window_id"],
            "pair_id": case["pair_id"],
            "y_true": case["y_true"],
            "artifact_type": case["artifact_type"],
            "snr_db": case["snr_db"],
            "achieved_snr_db": pair_meta.get("achieved_snr_db", ""),
            "injection_start_s": pair_meta.get("injection_start_s", ""),
            "injection_stop_s": pair_meta.get("injection_stop_s", ""),
            "channel_index": ch_idx,
            "channel_name": ch_name,
            "channel_selection_rule": ch_rule,
            "candidate_count": case["candidate_count"],
            "selection_rule": case["selection_rule"],
            "duplicate_source_window": case["duplicate_source_window"],
            "clean_p": case["clean_p"],
            "cont_p": case["cont_p"],
            "delta_p": case["delta_p"],
            "abs_delta_p": case["abs_delta_p"],
            "delta_p_true": case["delta_p_true"],
            "clean_pred": case["clean_pred"],
            "cont_pred": case["cont_pred"],
            "model_b_clean_p": cmp_info["model_b_clean_p"],
            "model_b_neg5_p": cmp_info["model_b_neg5_p"],
            "model_b_neg5_pred": cmp_info["model_b_neg5_pred"],
            "model_b_neg5_transition": cmp_info["model_b_neg5_transition"],
            "model_b_same_new_error": cmp_info["model_b_same_new_error"],
            "case_figure_path": str(case_fig_path.relative_to(BASE)),
            "snr_figure_path": str(snr_fig_path.relative_to(BASE)),
            "model_cmp_figure_path": str(cmp_fig_path.relative_to(BASE)),
        }
        selected_csv_rows.append(csv_row)
        metadata_cases.append({
            **csv_row,
            "wf_npz_path": str(Path(arrays["wf_npz_path"]).relative_to(BASE)),
            "cwt_npz_path": str(Path(arrays["cwt_npz_path"]).relative_to(BASE)),
            "snr_trajectory_model_a": {
                "clean": {"p_ictal": snr_rows_a[5]["clean_p"], "pred": snr_rows_a[5]["clean_pred"]},
                "+5": {"p_ictal": snr_rows_a[5]["cont_p"], "pred": snr_rows_a[5]["cont_pred"]},
                "0": {"p_ictal": snr_rows_a[0]["cont_p"], "pred": snr_rows_a[0]["cont_pred"]},
                "-5": {"p_ictal": snr_rows_a[-5]["cont_p"], "pred": snr_rows_a[-5]["cont_pred"]},
            },
            "snr_trajectory_model_b": {
                "clean": {"p_ictal": snr_rows_b[5]["clean_p"], "pred": snr_rows_b[5]["clean_pred"]},
                "+5": {"p_ictal": snr_rows_b[5]["cont_p"], "pred": snr_rows_b[5]["cont_pred"]},
                "0": {"p_ictal": snr_rows_b[0]["cont_p"], "pred": snr_rows_b[0]["cont_pred"]},
                "-5": {"p_ictal": snr_rows_b[-5]["cont_p"], "pred": snr_rows_b[-5]["cont_pred"]},
            },
        })

    if selected_csv_rows:
        savecsv(OUT_DIR / "selected_failure_cases.csv", selected_csv_rows)
    else:
        savecsv_allow_empty(
            OUT_DIR / "selected_failure_cases.csv",
            ["slot", "error_kind", "stage", "patient_id", "window_id", "pair_id"],
            [],
        )

    savejson(
        OUT_DIR / "case_metadata.json",
        {
            "selection_summary": selection_info,
            "note": (
                "Selected cases are extreme -5 dB CW Testing-split examples from Baseline E0 Model A "
                "(max |Delta p|) for qualitative inspection; they do not represent overall error rates."
            ),
            "cases": metadata_cases,
        },
    )

    acceptance = _build_acceptance_checks(cfg, selected_cases, selection_info)
    savejson(OUT_DIR / "acceptance_checks.json", acceptance)

    print(
        f"[Step 18] Selected {len(selected_cases)}/6 primary cases | "
        f"missing_slots={len(selection_info['missing_slots'])} | "
        f"acceptance all_passed={acceptance['all_passed']}"
    )
    if not acceptance["all_passed"]:
        failed = [k for k, v in acceptance["checks"].items() if not v]
        raise RuntimeError(f"Acceptance checks failed: {failed}")


if __name__ == "__main__":
    main()
