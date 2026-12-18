"""Stage 04: Build Within-Subject EDF Record-Level Splits (Train / Validation / Test).

Splits each patient's complete EDF recordings chronologically at the full EDF file level
BEFORE windowing and nonictal sampling, minimizing:
    E = w_dur * sum_s |R_duration,s - R_target,s| + w_ictal * sum_s |R_ictal,s - R_target,s|

Hard constraints:
  - Zero EDF overlap across train / validation / test.
  - Every split has >= minimum_seizures_per_split independent seizures.
  - Every split has usable nonictal signal outside seizure +/- buffer windows.
  - Never degrades to random window-level splitting.

Outputs saved to 04_record_splits/:
  - record_split_manifest.csv
  - record_split_summary.csv
  - split_audit.json
  - split_config.json
  - figures/record_split_distribution.png
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from chbmit_pipeline import (
    BASE,
    digest,
    load_week5_config,
    plt,
    readcsv,
    savecsv,
    savejson,
)

OUT_DIR = BASE / "04_record_splits"
SPLITS = ("train", "validation", "test")


def _compute_usable_nonictal_seconds(
    duration_s: float,
    seizures: Sequence[Tuple[float, float]],
    buffer_s: float,
    edge_guard_s: float,
) -> float:
    """Compute total nonictal seconds outside [s_start - buffer, s_end + buffer] and edge guards."""
    lo_bound = float(edge_guard_s)
    hi_bound = float(duration_s) - float(edge_guard_s)
    if hi_bound <= lo_bound:
        return 0.0
    blocked = []
    for s_start, s_end in seizures:
        b0 = max(lo_bound, float(s_start) - float(buffer_s))
        b1 = min(hi_bound, float(s_end) + float(buffer_s))
        if b1 > b0:
            blocked.append((b0, b1))
    if not blocked:
        return hi_bound - lo_bound
    blocked.sort()
    merged = [list(blocked[0])]
    for b0, b1 in blocked[1:]:
        if b0 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b1)
        else:
            merged.append([b0, b1])
    blocked_total = sum(b1 - b0 for b0, b1 in merged)
    return max(0.0, (hi_bound - lo_bound) - blocked_total)


def assign_records_chronological(
    records: Sequence[Dict[str, Any]],
    split_cfg: Dict[str, Any],
    min_usable_nonictal_s: float = 4.0,
) -> Tuple[Optional[Dict[str, List[Dict[str, Any]]]], Dict[str, Any]]:
    """Enumerate valid chronological 3-way record boundaries minimizing combined duration + ictal error."""
    target = {
        "train": float(split_cfg["train_ratio"]),
        "validation": float(split_cfg["validation_ratio"]),
        "test": float(split_cfg["test_ratio"]),
    }
    if abs(sum(target.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {target}")

    w_dur = float(split_cfg.get("duration_weight", 0.5))
    w_ictal = float(split_cfg.get("ictal_weight", 0.5))
    min_sz = int(split_cfg.get("minimum_seizures_per_split", 1))
    req_both = bool(split_cfg.get("require_both_classes", True))

    ordered = sorted(records, key=lambda r: int(r["record_order"]))
    n_rec = len(ordered)
    if n_rec < 3:
        return None, {
            "status": "INVALID",
            "reason": f"Only {n_rec} valid EDF records available; at least 3 required for train/validation/test.",
        }

    total_dur = sum(float(r["duration_seconds"]) for r in ordered)
    total_ictal = sum(float(r["ictal_seconds"]) for r in ordered)
    total_sz = sum(int(r["n_seizures"]) for r in ordered)
    if total_dur <= 0.0:
        return None, {"status": "INVALID", "reason": "Total EDF recording duration is zero."}
    if req_both and total_sz < 3 * min_sz:
        return None, {
            "status": "INVALID",
            "reason": (
                f"Only {total_sz} seizure events across {n_rec} EDFs; need at least {3 * min_sz} "
                f"to place >= {min_sz} seizure(s) in each of train/validation/test."
            ),
        }

    best_parts = None
    best_obj = float("inf")
    best_metrics = None

    for i in range(1, n_rec - 1):
        for j in range(i + 1, n_rec):
            parts = {
                "train": ordered[:i],
                "validation": ordered[i:j],
                "test": ordered[j:],
            }
            valid = True
            for sp in SPLITS:
                recs = parts[sp]
                sz_cnt = sum(int(r["n_seizures"]) for r in recs)
                usable_ni = sum(float(r["usable_nonictal_seconds"]) for r in recs)
                if req_both and sz_cnt < min_sz:
                    valid = False
                    break
                if req_both and usable_ni < min_usable_nonictal_s:
                    valid = False
                    break
            if not valid:
                continue

            e_dur = sum(
                abs((sum(float(r["duration_seconds"]) for r in parts[sp]) / total_dur) - target[sp])
                for sp in SPLITS
            )
            if total_ictal > 0.0:
                e_ictal = sum(
                    abs((sum(float(r["ictal_seconds"]) for r in parts[sp]) / total_ictal) - target[sp])
                    for sp in SPLITS
                )
            else:
                e_ictal = 0.0
            obj = w_dur * e_dur + w_ictal * e_ictal

            if obj < best_obj - 1e-12:
                best_obj = obj
                best_parts = parts
                best_metrics = {
                    "boundaries": [i, j],
                    "combined_error": round(obj, 6),
                    "duration_error": round(e_dur, 6),
                    "ictal_error": round(e_ictal, 6),
                }

    if best_parts is None:
        return None, {
            "status": "INVALID",
            "reason": (
                f"No feasible chronological EDF-level 3-way split across {n_rec} records satisfies "
                f"minimum_seizures_per_split={min_sz} and usable nonictal data in every split. "
                "Refusing to degrade to random window-level splitting."
            ),
        }

    return best_parts, {"status": "VALID", **best_metrics}


def _plot_record_split_distribution(summary_rows: Sequence[Dict[str, Any]], out_path: Path, dpi: int = 300) -> None:
    patients = []
    for r in summary_rows:
        if r["patient_id"] not in patients:
            patients.append(r["patient_id"])
    if not patients:
        return

    fig, axes = plt.subplots(1, len(patients), figsize=(max(6.4, 5.2 * len(patients)), 4.6), constrained_layout=True)
    if len(patients) == 1:
        axes = [axes]

    x = np.arange(len(SPLITS))
    w = 0.28
    for ax, pid in zip(axes, patients):
        p_rows = {r["split"]: r for r in summary_rows if r["patient_id"] == pid}
        target_pct = [100.0 * float(p_rows[sp]["target_ratio"]) for sp in SPLITS]
        dur_pct = [100.0 * float(p_rows[sp]["actual_duration_ratio"]) for sp in SPLITS]
        ictal_pct = [100.0 * float(p_rows[sp]["actual_ictal_ratio"]) for sp in SPLITS]
        n_recs = [int(p_rows[sp]["n_records"]) for sp in SPLITS]
        n_sz = [int(p_rows[sp]["n_seizures"]) for sp in SPLITS]

        b1 = ax.bar(x - w, target_pct, width=w, color="#95a5a6", alpha=0.75, label="Target Ratio (%)")
        b2 = ax.bar(x, dur_pct, width=w, color="#4c78a8", alpha=0.88, label="Actual Duration (%)")
        b3 = ax.bar(x + w, ictal_pct, width=w, color="#e45756", alpha=0.88, label="Actual Ictal (%)")
        for bars in (b2, b3):
            for bar in bars:
                h = float(bar.get_height())
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{sp.title()}\n({nr} EDF, {ns} sz)" for sp, nr, ns in zip(SPLITS, n_recs, n_sz)],
            fontsize=8.5,
        )
        ax.set_ylim(0, 100)
        ax.set_ylabel("Share of Patient Data (%)")
        ax.set_title(f"Patient {pid}: Chronological EDF Record Split", fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8.0, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def build_record_splits(
    cfg: Optional[Dict[str, Any]] = None,
    record_rows: Optional[List[Dict[str, Any]]] = None,
    seizure_rows: Optional[List[Dict[str, Any]]] = None,
    completeness_audit: Optional[Dict[str, Any]] = None,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else load_week5_config()
    split_cfg = cfg["split"]
    sampling_cfg = cfg.get("sampling", {})
    buffer_s = float(sampling_cfg.get("seizure_buffer_seconds", cfg.get("seizure_buffer_seconds", 60.0)))
    block_s = float(sampling_cfg.get("nonictal_block_seconds", cfg.get("nonictal_block_seconds", 4.0)))
    edge_guard_s = float(cfg.get("edge_guard_seconds", 2.0))
    on_invalid = str(split_cfg.get("on_invalid_patient", "skip")).strip().lower()

    if completeness_audit is None:
        comp_path = BASE / "01_inspection_output" / "completeness_audit.json"
        if not comp_path.exists():
            raise FileNotFoundError(
                f"Missing Stage 01 completeness audit: {comp_path}. Run 01_inspect_chbmit.py first."
            )
        completeness_audit = json.loads(comp_path.read_text(encoding="utf-8"))
    s01_valid_set = set(completeness_audit.get("valid_patients", []))

    if record_rows is None:
        rec_path = BASE / "01_inspection_output" / "record_manifest.csv"
        if not rec_path.exists():
            raise FileNotFoundError(f"Missing Stage 01 record manifest: {rec_path}. Run 01_inspect_chbmit.py first.")
        record_rows = readcsv(rec_path)
    if seizure_rows is None:
        sz_path = BASE / "01_inspection_output" / "seizure_manifest.csv"
        if not sz_path.exists():
            raise FileNotFoundError(
                f"Missing Stage 01 seizure manifest: {sz_path}. Refusing to assume zero seizures."
            )
        seizure_rows = readcsv(sz_path)

    sz_by_rec: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for sr in seizure_rows:
        sz_by_rec[(str(sr["patient_id"]), str(sr["record_id"]))].append(
            (float(sr["start_seconds"]), float(sr["end_seconds"]))
        )

    target_ratios = {
        "train": float(split_cfg["train_ratio"]),
        "validation": float(split_cfg["validation_ratio"]),
        "test": float(split_cfg["test_ratio"]),
    }

    manifest_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    valid_patients: List[str] = []
    skipped_patients: List[Dict[str, Any]] = []
    per_patient_audit: Dict[str, Any] = {}

    for pid in list(cfg["patients"]):
        if pid not in s01_valid_set:
            s01_info = completeness_audit.get("per_patient", {}).get(pid, {})
            reason = (
                f"Patient {pid} did not pass Stage 01 completeness_audit.json "
                f"(status={s01_info.get('status', 'UNKNOWN')}, "
                f"missing_edfs={len(s01_info.get('missing_edf_files', []))}, "
                f"bad_records={len(s01_info.get('bad_records', []))}). "
                "Refusing to run partial/corrupted patient."
            )
            if on_invalid == "error":
                raise ValueError(reason)
            print(f"[Stage 04 WARN] {reason}")
            skipped_patients.append({"patient_id": pid, "reason": reason})
            per_patient_audit[pid] = {"status": "INVALID", "reason": reason}
            continue

        all_p_recs = [r for r in record_rows if str(r["patient_id"]) == pid]
        bad_p_recs = [r["file"] for r in all_p_recs if str(r["status"]) != "OK"]
        if not all_p_recs or bad_p_recs:
            reason = (
                f"Patient {pid} has non-OK EDF records in Stage 01 manifest: {bad_p_recs}. "
                "Refusing to filter out damaged files and proceed."
            )
            if on_invalid == "error":
                raise ValueError(reason)
            print(f"[Stage 04 WARN] {reason}")
            skipped_patients.append({"patient_id": pid, "reason": reason})
            per_patient_audit[pid] = {"status": "INVALID", "reason": reason}
            continue

        enriched = []
        for r in all_p_recs:
            rec_id = str(r["record_id"])
            dur_s = float(r["duration_seconds"])
            expected_n_sz = int(r["n_seizures"])
            rec_sz_list = sz_by_rec[(pid, rec_id)]
            if len(rec_sz_list) != expected_n_sz:
                raise ValueError(
                    f"Seizure count mismatch for {pid}/{rec_id}: record_manifest n_seizures={expected_n_sz} "
                    f"vs seizure_manifest events={len(rec_sz_list)}."
                )
            usable_ni = _compute_usable_nonictal_seconds(
                dur_s, rec_sz_list, buffer_s=buffer_s, edge_guard_s=edge_guard_s
            )
            enriched.append(
                {
                    "patient_id": pid,
                    "record_id": rec_id,
                    "file": str(r["file"]),
                    "record_order": int(r["record_order"]),
                    "duration_seconds": dur_s,
                    "n_seizures": expected_n_sz,
                    "ictal_seconds": float(r["ictal_seconds"]),
                    "nonictal_seconds": float(r["nonictal_seconds"]),
                    "usable_nonictal_seconds": round(usable_ni, 4),
                }
            )

        parts, info = assign_records_chronological(enriched, split_cfg, min_usable_nonictal_s=block_s)
        if parts is None:
            msg = f"Patient {pid} skipped: {info['reason']}"
            if on_invalid == "error":
                raise ValueError(msg)
            print(f"[Stage 04 WARN] {msg}")
            skipped_patients.append({"patient_id": pid, "reason": info["reason"]})
            per_patient_audit[pid] = info
            continue

        # Verify zero EDF overlap
        rec_sets = {sp: {r["record_id"] for r in parts[sp]} for sp in SPLITS}
        overlap = bool(
            (rec_sets["train"] & rec_sets["validation"])
            or (rec_sets["train"] & rec_sets["test"])
            or (rec_sets["validation"] & rec_sets["test"])
        )
        assert not overlap, f"EDF record overlap detected for {pid}"

        valid_patients.append(pid)
        total_dur = sum(float(r["duration_seconds"]) for r in enriched)
        total_ictal = sum(float(r["ictal_seconds"]) for r in enriched)

        for sp in SPLITS:
            sp_recs = parts[sp]
            for r in sp_recs:
                manifest_rows.append(
                    {
                        "patient_id": pid,
                        "record_id": r["record_id"],
                        "file": r["file"],
                        "record_order": r["record_order"],
                        "split": sp,
                        "duration_seconds": round(r["duration_seconds"], 4),
                        "n_seizures": r["n_seizures"],
                        "ictal_seconds": round(r["ictal_seconds"], 4),
                        "nonictal_seconds": round(r["nonictal_seconds"], 4),
                    }
                )
            sp_dur = sum(float(r["duration_seconds"]) for r in sp_recs)
            sp_ictal = sum(float(r["ictal_seconds"]) for r in sp_recs)
            sp_nonictal = sum(float(r["nonictal_seconds"]) for r in sp_recs)
            sp_sz = sum(int(r["n_seizures"]) for r in sp_recs)
            r_dur = sp_dur / total_dur if total_dur > 0 else 0.0
            r_ict = sp_ictal / total_ictal if total_ictal > 0 else 0.0
            summary_rows.append(
                {
                    "patient_id": pid,
                    "split": sp,
                    "n_records": len(sp_recs),
                    "n_seizures": sp_sz,
                    "duration_seconds": round(sp_dur, 4),
                    "ictal_seconds": round(sp_ictal, 4),
                    "nonictal_seconds": round(sp_nonictal, 4),
                    "target_ratio": target_ratios[sp],
                    "actual_duration_ratio": round(r_dur, 6),
                    "actual_ictal_ratio": round(r_ict, 6),
                    "duration_deviation": round(r_dur - target_ratios[sp], 6),
                    "ictal_deviation": round(r_ict - target_ratios[sp], 6),
                }
            )

        per_patient_audit[pid] = {
            **info,
            "record_overlap": False,
            "n_records_total": len(enriched),
            "records_by_split": {sp: [r["record_id"] for r in parts[sp]] for sp in SPLITS},
            "seizures_by_split": {sp: sum(int(r["n_seizures"]) for r in parts[sp]) for sp in SPLITS},
            "status": "PASS",
        }
        print(
            f"[Stage 04] {pid}: records="
            f"{len(parts['train'])}/{len(parts['validation'])}/{len(parts['test'])}, "
            f"seizures={per_patient_audit[pid]['seizures_by_split']['train']}/"
            f"{per_patient_audit[pid]['seizures_by_split']['validation']}/"
            f"{per_patient_audit[pid]['seizures_by_split']['test']} | "
            f"err={info['combined_error']:.4f} (dur={info['duration_error']:.4f}, ictal={info['ictal_error']:.4f})"
        )

    if not valid_patients:
        raise RuntimeError(f"No valid patients satisfied Stage 04 record-level split rules. Skipped: {skipped_patients}")

    overall_status = "PARTIAL_PASS" if skipped_patients else "PASS"
    audit_payload = {
        "strategy": split_cfg["strategy"],
        "unit": split_cfg.get("unit", "record"),
        "order": split_cfg.get("order", "chronological"),
        "configured_patients": list(cfg["patients"]),
        "valid_patients": valid_patients,
        "skipped_patients": skipped_patients,
        "record_overlap": False,
        "per_patient": per_patient_audit,
        "status": overall_status,
    }
    if skipped_patients:
        print(
            f"[Stage 04 {overall_status}] {len(skipped_patients)} patient(s) skipped: "
            f"{[s['patient_id'] for s in skipped_patients]}"
        )

    if write_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        m_path = OUT_DIR / "record_split_manifest.csv"
        savecsv(m_path, manifest_rows)
        savecsv(OUT_DIR / "record_split_summary.csv", summary_rows)
        savejson(
            OUT_DIR / "split_config.json",
            {
                "patients": list(cfg["patients"]),
                "seed": int(cfg["seed"]),
                "split": split_cfg,
                "sampling": sampling_cfg,
            },
        )
        audit_payload["record_split_manifest_hash"] = digest(m_path)
        savejson(OUT_DIR / "split_audit.json", audit_payload)
        _plot_record_split_distribution(summary_rows, OUT_DIR / "figures" / "record_split_distribution.png")
        print(f"Stage 04 completed: {OUT_DIR}")

    return {
        "manifest_rows": manifest_rows,
        "summary_rows": summary_rows,
        "audit": audit_payload,
    }


def main() -> None:
    build_record_splits(write_outputs=True)


if __name__ == "__main__":
    main()
