"""Stage 01: Complete CHB-MIT EDF dataset inspection, completeness & channel audit.

Audits all configured patients dynamically from week5_config.json against each
patient's official *-summary.txt manifest (and *.edf.seizures companion files if present).
Verifies EDF readability, header vs actual duration, seizure interval bounds,
sampling rate, and 21-channel canonical montage availability without loading full
datasets simultaneously into memory.

Outputs saved to 01_inspection_output/:
  - dataset_summary.csv
  - record_manifest.csv
  - seizure_manifest.csv
  - channel_audit.csv
  - completeness_audit.json
  - patient_summary.json
  - {patient_id}/record_manifest.csv, seizure_manifest.csv, summary.json
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from chbmit_pipeline import (
    BASE,
    check_channel_redundancy,
    inspect_patient_completeness,
    load_week5_config,
    read_edf_header_info,
    savecsv,
    savejson,
)

OUT_ROOT = BASE / "01_inspection_output"


def inspect_dataset(cfg: Dict[str, Any] = None, write_outputs: bool = True) -> Dict[str, Any]:
    cfg = cfg if cfg is not None else load_week5_config()
    patients = list(cfg["patients"])
    expected_fs = float(cfg["fs"])
    canonical = list(cfg["canonical_channels"])
    canonical_set = set(canonical)

    ds_cfg = cfg.get("dataset", {})
    require_complete = bool(ds_cfg.get("require_complete_records", True))
    on_missing = str(ds_cfg.get("on_missing_record", "error")).strip().lower()
    on_invalid_patient = str(ds_cfg.get("on_invalid_patient", "skip")).strip().lower()

    dataset_summary_rows: List[Dict[str, Any]] = []
    record_manifest_rows: List[Dict[str, Any]] = []
    seizure_manifest_rows: List[Dict[str, Any]] = []
    channel_audit_rows: List[Dict[str, Any]] = []
    completeness_per_patient: Dict[str, Any] = {}
    patient_summaries: Dict[str, Any] = {}
    valid_patients: List[str] = []
    invalid_patients: List[Dict[str, Any]] = []

    for patient_id in patients:
        try:
            comp = inspect_patient_completeness(BASE, patient_id)
        except Exception as exc:
            msg = f"Patient {patient_id} failed discovery: {exc}"
            if on_invalid_patient == "error":
                raise RuntimeError(msg) from exc
            print(f"[Stage 01 WARN] {msg}")
            invalid_patients.append({"patient_id": patient_id, "reason": str(exc)})
            completeness_per_patient[patient_id] = {"status": "INVALID", "reason": str(exc)}
            continue

        expected_files = comp["expected_files"]
        available_paths = comp["available_paths"]
        missing_files = comp["missing_files"]
        extra_files = comp["extra_files"]
        ann = comp["annotations"]
        companion_files = set(comp["seizure_companion_files"])

        if extra_files:
            msg = f"Patient {patient_id} has EDFs not listed in {comp['summary_path'].name}: {extra_files}"
            if on_missing == "error":
                raise ValueError(msg)
            print(f"[Stage 01 WARN] {msg}")

        if require_complete and missing_files:
            msg = (
                f"Patient {patient_id} is missing {len(missing_files)}/{len(expected_files)} "
                f"expected EDF files from {comp['summary_path'].name}: "
                f"{missing_files[:8]}{'...' if len(missing_files) > 8 else ''}"
            )
            if on_missing == "error":
                raise FileNotFoundError(msg)
            print(f"[Stage 01 WARN] {msg}")

        # Check *.edf.seizures companion file existence against summary seizure presence
        # (file-existence check only; binary WFDB seizure start/end timestamps are NOT parsed)
        companion_audit = {
            "check_scope": "file_existence_only_not_timestamp_validation",
            "companion_files_present": len(companion_files),
            "checked": len(companion_files) > 0,
            "mismatches": [],
        }
        if companion_files:
            for edf_name, intervals in ann.items():
                has_comp = f"{edf_name}.seizures" in companion_files
                has_sz = len(intervals) > 0
                if has_sz != has_comp:
                    companion_audit["mismatches"].append(
                        {
                            "file": edf_name,
                            "summary_n_seizures": len(intervals),
                            "has_seizures_companion_file": has_comp,
                        }
                    )

        p_records: List[Dict[str, Any]] = []
        p_seizures: List[Dict[str, Any]] = []
        p_redundancy: List[Dict[str, Any]] = []
        redundancy_checked = False
        extra_channel_union = set()
        missing_channel_records = []
        bad_records = []

        total_dur_s = 0.0
        total_ictal_s = 0.0
        total_nonictal_s = 0.0
        total_seizures = 0
        observed_fs = set()

        for order_idx, edf_path in enumerate(available_paths, start=1):
            edf_name = edf_path.name
            intervals = ann[edf_name]
            status_issues: List[str] = []

            try:
                hdr = read_edf_header_info(edf_path)
            except Exception as exc:
                status_issues.append(f"read_error:{exc}")
                bad_records.append({"file": edf_name, "issues": status_issues})
                p_records.append(
                    {
                        "patient_id": patient_id,
                        "record_id": edf_path.stem,
                        "file": edf_name,
                        "record_order": order_idx,
                        "duration_seconds": 0.0,
                        "sampling_frequency": 0.0,
                        "n_channels": 0,
                        "n_seizures": len(intervals),
                        "ictal_seconds": 0.0,
                        "nonictal_seconds": 0.0,
                        "file_size_bytes": int(edf_path.stat().st_size),
                        "status": "ERROR",
                    }
                )
                continue

            dur_s = float(hdr["duration_seconds"])
            fs = float(hdr["sampling_frequency"])
            observed_fs.add(fs)
            raw_ch_names = hdr["channel_names"]

            if not hdr["header_duration_matches"]:
                status_issues.append(
                    f"header_duration_mismatch({hdr['header_duration_seconds']}!={dur_s})"
                )
            if fs != expected_fs:
                status_issues.append(f"fs_mismatch({fs}!={expected_fs})")

            missing_chs = [ch for ch in canonical if ch not in raw_ch_names]
            extra_chs = [ch for ch in raw_ch_names if ch not in canonical_set]
            extra_channel_union.update(extra_chs)
            if missing_chs:
                status_issues.append(f"missing_canonical_channels({len(missing_chs)})")
                missing_channel_records.append({"file": edf_name, "missing_channels": missing_chs})

            # Validate seizure intervals against actual EDF duration
            file_ictal_s = 0.0
            for sz_idx, (s_start, s_end) in enumerate(intervals, start=1):
                if s_start < 0 or s_end <= s_start or s_end > dur_s + 1e-3:
                    status_issues.append(f"invalid_seizure_bounds({s_start}-{s_end}>{dur_s:.2f})")
                else:
                    file_ictal_s += float(s_end - s_start)
                    p_seizures.append(
                        {
                            "patient_id": patient_id,
                            "record_id": hdr["record_id"],
                            "file": edf_name,
                            "event_id": f"{hdr['record_id']}_sz{sz_idx}",
                            "seizure_index_in_file": sz_idx,
                            "start_seconds": int(s_start),
                            "end_seconds": int(s_end),
                            "duration_seconds": int(s_end - s_start),
                        }
                    )

            file_nonictal_s = max(0.0, dur_s - file_ictal_s)
            rec_status = "OK" if not status_issues else ";".join(status_issues)
            if status_issues:
                bad_records.append({"file": edf_name, "issues": status_issues})

            # Check actual channel redundancy on the first readable EDF that contains redundant derivations
            if not redundancy_checked and not status_issues:
                red = check_channel_redundancy(edf_path)
                if red:
                    for row in red:
                        row["patient_id"] = patient_id
                    p_redundancy.extend(red)
                    redundancy_checked = True

            total_dur_s += dur_s
            total_ictal_s += file_ictal_s
            total_nonictal_s += file_nonictal_s
            total_seizures += len(intervals)

            p_records.append(
                {
                    "patient_id": patient_id,
                    "record_id": hdr["record_id"],
                    "file": edf_name,
                    "record_order": order_idx,
                    "duration_seconds": round(dur_s, 4),
                    "sampling_frequency": fs,
                    "n_channels": hdr["n_channels"],
                    "n_seizures": len(intervals),
                    "ictal_seconds": round(file_ictal_s, 4),
                    "nonictal_seconds": round(file_nonictal_s, 4),
                    "file_size_bytes": hdr["file_size_bytes"],
                    "status": rec_status,
                }
            )

            channel_audit_rows.append(
                {
                    "patient_id": patient_id,
                    "record_id": hdr["record_id"],
                    "file": edf_name,
                    "n_channels": hdr["n_channels"],
                    "has_all_21_canonical": len(missing_chs) == 0,
                    "missing_canonical_channels": "|".join(missing_chs),
                    "excluded_extra_channels": "|".join(extra_chs),
                }
            )

        n_ok_records = sum(1 for r in p_records if r["status"] == "OK")
        patient_ok = (
            len(available_paths) > 0
            and (not require_complete or len(missing_files) == 0)
            and len(bad_records) == 0
            and len(companion_audit["mismatches"]) == 0
        )

        dataset_summary_rows.append(
            {
                "patient_id": patient_id,
                "expected_edf_files": len(expected_files),
                "available_edf_files": len(available_paths),
                "missing_edf_files": len(missing_files),
                "extra_edf_files": len(extra_files),
                "ok_edf_files": n_ok_records,
                "total_duration_seconds": round(total_dur_s, 2),
                "total_duration_hours": round(total_dur_s / 3600.0, 4),
                "n_seizures": total_seizures,
                "total_ictal_seconds": round(total_ictal_s, 2),
                "total_nonictal_seconds": round(total_nonictal_s, 2),
                "sampling_frequencies_hz": "|".join(str(f) for f in sorted(observed_fs)),
                "status": "PASS" if patient_ok else "WARN_OR_INCOMPLETE",
            }
        )

        record_manifest_rows.extend(p_records)
        seizure_manifest_rows.extend(p_seizures)

        p_comp = {
            "patient_id": patient_id,
            "summary_file": comp["summary_path"].name,
            "expected_edf_count": len(expected_files),
            "available_edf_count": len(available_paths),
            "missing_edf_files": missing_files,
            "extra_edf_files": extra_files,
            "ok_edf_count": n_ok_records,
            "bad_records": bad_records,
            "seizure_companion_audit": companion_audit,
            "excluded_extra_channels_union": sorted(extra_channel_union),
            "channel_redundancy_evidence": p_redundancy,
            "status": "PASS" if patient_ok else "FAIL",
        }
        completeness_per_patient[patient_id] = p_comp

        p_summary = {
            "patient_id": patient_id,
            "expected_edf_files": len(expected_files),
            "available_edf_files": len(available_paths),
            "missing_edf_files": len(missing_files),
            "total_duration_seconds": round(total_dur_s, 2),
            "total_duration_hours": round(total_dur_s / 3600.0, 4),
            "n_seizures": total_seizures,
            "total_ictal_seconds": round(total_ictal_s, 2),
            "total_nonictal_seconds": round(total_nonictal_s, 2),
            "canonical_channels": canonical,
            "excluded_extra_channels_note": "Extra ECG/VNS/placeholder or redundant channels are excluded from CNN input.",
            "excluded_extra_channels": sorted(extra_channel_union),
            "status": "PASS" if patient_ok else "FAIL",
        }
        patient_summaries[patient_id] = p_summary

        if patient_ok:
            valid_patients.append(patient_id)
        else:
            invalid_patients.append(
                {
                    "patient_id": patient_id,
                    "missing_edf_count": len(missing_files),
                    "bad_record_count": len(bad_records),
                    "companion_mismatch_count": len(companion_audit["mismatches"]),
                }
            )

        if write_outputs:
            p_out = OUT_ROOT / patient_id
            p_out.mkdir(parents=True, exist_ok=True)
            if p_records:
                savecsv(p_out / "record_manifest.csv", p_records)
            if p_seizures:
                savecsv(p_out / "seizure_manifest.csv", p_seizures)
            savejson(p_out / "summary.json", p_summary)

        print(
            f"[Stage 01] {patient_id}: EDFs={len(available_paths)}/{len(expected_files)} "
            f"(ok={n_ok_records}, missing={len(missing_files)}), "
            f"dur={total_dur_s / 3600.0:.2f}h, seizures={total_seizures} ({total_ictal_s:.0f}s ictal) | "
            f"status={p_summary['status']}"
        )

    completeness_audit = {
        "configured_patients": patients,
        "valid_patients": valid_patients,
        "invalid_patients": invalid_patients,
        "require_complete_records": require_complete,
        "expected_fs_hz": expected_fs,
        "canonical_channels_count": len(canonical),
        "canonical_channels": canonical,
        "per_patient": completeness_per_patient,
        "overall_status": "PASS" if len(valid_patients) > 0 and len(invalid_patients) == 0 else "WARN",
    }

    if write_outputs:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        if dataset_summary_rows:
            savecsv(OUT_ROOT / "dataset_summary.csv", dataset_summary_rows)
        if record_manifest_rows:
            savecsv(OUT_ROOT / "record_manifest.csv", record_manifest_rows)
        if seizure_manifest_rows:
            savecsv(OUT_ROOT / "seizure_manifest.csv", seizure_manifest_rows)
        if channel_audit_rows:
            savecsv(OUT_ROOT / "channel_audit.csv", channel_audit_rows)
        savejson(OUT_ROOT / "completeness_audit.json", completeness_audit)
        savejson(OUT_ROOT / "patient_summary.json", patient_summaries)
        print(f"Stage 01 completed: {OUT_ROOT}")

    return {
        "dataset_summary": dataset_summary_rows,
        "record_manifest": record_manifest_rows,
        "seizure_manifest": seizure_manifest_rows,
        "completeness_audit": completeness_audit,
        "patient_summary": patient_summaries,
    }


def main() -> None:
    inspect_dataset(write_outputs=True)


if __name__ == "__main__":
    main()
