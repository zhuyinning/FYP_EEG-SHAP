"""Stage 05: Split-first, memory-safe labeled ictal & nonictal EEG window extraction.

Reads Stage 04 EDF record-level splits (04_record_splits/record_split_manifest.csv)
and processes one patient, one split (train/validation/test), and one EDF file at a time.

Key guarantees:
  - Peak RAM is bounded to a single EDF recording (freed immediately after each file).
  - Nonictal windows are sampled independently INSIDE each split (including non-seizure EDFs),
    strictly outside seizure +/- buffer_seconds, quality-screened, evenly spread across
    records and recording time, and never borrowed across splits.
  - Ictal windows remain strictly inside official seizure annotations; seizures shorter
    than window_seconds are logged explicitly rather than padded outside annotations.
  - Every output window & manifest row carries its fixed Stage 04 `split` label.

Outputs saved to 05_labeled_windows/{patient_id}/ and combined at 05_labeled_windows/.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from chbmit_pipeline import (
    BASE,
    evaluate_multichannel_quality,
    get_active_outer_configs,
    load_record_split_audit,
    load_record_split_manifest,
    load_week5_config,
    read_edf_multichannel,
    readcsv,
    savecsv,
    savejson,
)


def _deterministic_seed(*parts) -> int:
    token = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(token[:8], "little")


def slice_interval(start_sample: int, stop_sample: int, win_samples: int, step_samples: int) -> List[Tuple[int, int]]:
    """Slice [start_sample, stop_sample) into fixed-length windows strictly inside bounds."""
    if stop_sample - start_sample < win_samples:
        return []
    spans: List[Tuple[int, int]] = []
    pos = start_sample
    while pos + win_samples <= stop_sample:
        spans.append((pos, pos + win_samples))
        pos += step_samples
    # Cover trailing remainder by shifting the final window back (strictly inside bounds, no duplicates)
    last_start = stop_sample - win_samples
    if spans and spans[-1][0] < last_start:
        spans.append((last_start, stop_sample))
    return spans


def is_outside_seizure_buffer(
    start_s: float,
    stop_s: float,
    seizures: List[Tuple[float, float]],
    buffer_s: float,
) -> bool:
    for s_start, s_end in seizures:
        if not (stop_s <= s_start - buffer_s or start_s >= s_end + buffer_s):
            return False
    return True


def select_balanced_nonictal_blocks(
    candidates_by_record: Dict[str, List[Dict[str, Any]]],
    n_target_blocks: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Evenly sample up to n_target_blocks across records & time strata without replacement."""
    non_empty_recs = [rec_id for rec_id, cands in candidates_by_record.items() if cands]
    if not non_empty_recs or n_target_blocks <= 0:
        return []

    total_available = sum(len(candidates_by_record[r]) for r in non_empty_recs)
    target = min(n_target_blocks, total_available)

    # Round-robin quota allocation across all records with available clean blocks
    quotas = {r: 0 for r in non_empty_recs}
    remaining = target
    while remaining > 0:
        progressed = False
        for r in non_empty_recs:
            if quotas[r] < len(candidates_by_record[r]) and remaining > 0:
                quotas[r] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    selected: List[Dict[str, Any]] = []
    for r in non_empty_recs:
        q = quotas[r]
        if q <= 0:
            continue
        cands = candidates_by_record[r]  # already sorted chronologically by start_s
        if q >= len(cands):
            selected.extend(cands)
        else:
            # Stratified temporal sampling: pick 1 candidate per quantile bin with deterministic RNG
            bins = np.array_split(np.arange(len(cands)), q)
            for b in bins:
                pick = int(rng.choice(b))
                selected.append(cands[pick])

    selected.sort(key=lambda x: (x["record_order"], x["start_s"]))
    return selected


def main() -> None:
    cfg = load_week5_config()
    fs = float(cfg["fs"])
    fs_int = int(round(fs))
    canonical = list(cfg["canonical_channels"])
    thresholds = cfg["quality_thresholds"]
    sampling_cfg = cfg.get("sampling", {})
    buffer_s = float(sampling_cfg.get("seizure_buffer_seconds", cfg.get("seizure_buffer_seconds", 60.0)))
    block_s = int(sampling_cfg.get("nonictal_block_seconds", cfg.get("nonictal_block_seconds", 4)))
    balance_classes = bool(sampling_cfg.get("balance_classes", True))
    ni_ratio = float(sampling_cfg.get("nonictal_to_ictal_ratio", 1.0))
    edge_guard_s = int(cfg.get("edge_guard_seconds", 2))
    base_seed = int(cfg["seed"])

    active_outer = get_active_outer_configs(cfg)
    outer_cfgs = {k: cfg["outer_window_configs"][k] for k in active_outer}
    primary_oc = cfg["primary_outer_config"]
    if primary_oc not in outer_cfgs:
        raise ValueError(f"Primary outer config {primary_oc!r} not in active configs {active_outer}")

    rec_split_rows = load_record_split_manifest(verify_hash=True)
    rec_split_audit = load_record_split_audit()
    stage04_valid_patients = list(rec_split_audit["valid_patients"])
    on_invalid = str(cfg.get("split", {}).get("on_invalid_patient", "skip")).strip().lower()

    rec01_path = BASE / "01_inspection_output" / "record_manifest.csv"
    if not rec01_path.exists():
        raise FileNotFoundError(f"Missing Stage 01 record manifest: {rec01_path}. Run 01_inspect_chbmit.py first.")
    s01_n_seizures = {
        (str(r["patient_id"]), str(r["record_id"])): int(r["n_seizures"])
        for r in readcsv(rec01_path)
    }

    sz_path = BASE / "01_inspection_output" / "seizure_manifest.csv"
    if not sz_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 01 seizure manifest: {sz_path}. Refusing to assume zero seizures."
        )
    sz_rows = readcsv(sz_path)
    seizures_by_rec: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for sr in sz_rows:
        seizures_by_rec[(str(sr["patient_id"]), str(sr["record_id"]))].append(
            {
                "event_id": str(sr["event_id"]),
                "start_s": int(float(sr["start_seconds"])),
                "end_s": int(float(sr["end_seconds"])),
            }
        )

    out_root = BASE / "05_labeled_windows"
    out_root.mkdir(parents=True, exist_ok=True)

    combined_manifests: Dict[str, List[Dict[str, Any]]] = {k: [] for k in outer_cfgs}
    summary_per_patient: Dict[str, Any] = {}
    valid_patients: List[str] = []
    skipped_patients: List[Dict[str, Any]] = []

    for patient_id in stage04_valid_patients:
        p_out = out_root / patient_id
        p_rec_rows = [r for r in rec_split_rows if str(r["patient_id"]) == patient_id]

        # Storage per outer config for this patient
        cfg_windows: Dict[str, List[np.ndarray]] = {k: [] for k in outer_cfgs}
        cfg_meta: Dict[str, List[Dict[str, Any]]] = {k: [] for k in outer_cfgs}
        short_seizures_logged: List[Dict[str, Any]] = []
        split_sampling_report: Dict[str, Any] = {}
        patient_abort_reason = None

        for sp in ("train", "validation", "test"):
            sp_recs = sorted(
                [r for r in p_rec_rows if str(r["split"]) == sp],
                key=lambda r: int(r["record_order"]),
            )
            assert sp_recs, f"No records for {patient_id} split={sp}"

            # ------------------------------------------------------------------
            # Pass 1 (within split, 1 EDF at a time):
            #   - Extract all ictal windows for every active outer config
            #   - Scan clean candidate nonictal blocks (metadata only, no signal kept)
            # ------------------------------------------------------------------
            candidates_by_rec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            ictal_count_primary = 0
            total_candidate_blocks_scanned = 0

            for rec in sp_recs:
                rec_id = str(rec["record_id"])
                edf_name = str(rec["file"])
                rec_order = int(rec["record_order"])
                edf_path = BASE / patient_id / edf_name
                sz_list = seizures_by_rec.get((patient_id, rec_id), [])
                expected_n_sz = int(rec["n_seizures"])
                if (patient_id, rec_id) not in s01_n_seizures:
                    raise ValueError(f"Record ({patient_id}, {rec_id}) missing from Stage 01 record_manifest.csv")
                if s01_n_seizures[(patient_id, rec_id)] != expected_n_sz:
                    raise ValueError(
                        f"n_seizures mismatch for {patient_id}/{rec_id}: Stage 01={s01_n_seizures[(patient_id, rec_id)]} "
                        f"vs Stage 04={expected_n_sz}"
                    )
                if len(sz_list) != expected_n_sz:
                    raise ValueError(
                        f"Seizure event count mismatch for {patient_id}/{rec_id}: "
                        f"record_manifest n_seizures={expected_n_sz} vs seizure_manifest events={len(sz_list)}"
                    )
                sz_intervals = [(float(s["start_s"]), float(s["end_s"])) for s in sz_list]

                data_uv, rec_fs, _ = read_edf_multichannel(edf_path, canonical, expected_fs=fs)
                assert rec_fs == fs
                n_samples = int(data_uv.shape[1])
                dur_s = n_samples / fs

                # 1a. Extract ictal windows for all active outer configs
                for sz in sz_list:
                    ev_id = sz["event_id"]
                    s_start_samp = int(round(sz["start_s"] * fs))
                    s_stop_samp = int(round(sz["end_s"] * fs))
                    s_stop_samp = min(s_stop_samp, n_samples)

                    for oc_name, oc in outer_cfgs.items():
                        win_samp = int(round(oc["window_seconds"] * fs))
                        step_samp = int(round(win_samp * (1.0 - oc["overlap"])))
                        spans = slice_interval(s_start_samp, s_stop_samp, win_samp, step_samp)
                        if not spans:
                            short_seizures_logged.append(
                                {
                                    "patient_id": patient_id,
                                    "split": sp,
                                    "record_id": rec_id,
                                    "event_id": ev_id,
                                    "outer_config": oc_name,
                                    "seizure_duration_s": round((s_stop_samp - s_start_samp) / fs, 4),
                                    "required_window_s": oc["window_seconds"],
                                    "action": "skipped_shorter_than_window",
                                }
                            )
                            continue

                        for w_idx, (a, b) in enumerate(spans):
                            assert a >= s_start_samp and b <= s_stop_samp
                            seg = data_uv[:, a:b].copy()
                            flags, qstats = evaluate_multichannel_quality(seg, fs, thresholds)
                            wid = f"{patient_id}_{rec_id}_{oc_name}_ictal_{ev_id}_w{w_idx:03d}"
                            cfg_windows[oc_name].append(seg.astype(np.float32))
                            cfg_meta[oc_name].append(
                                {
                                    "window_id": wid,
                                    "patient_id": patient_id,
                                    "record_id": rec_id,
                                    "file": edf_name,
                                    "event_id": ev_id,
                                    "split": sp,
                                    "label": 1,
                                    "label_name": "ictal",
                                    "start_sample": a,
                                    "stop_sample": b,
                                    "start_seconds": round(a / fs, 4),
                                    "stop_seconds": round(b / fs, 4),
                                    "sampling_rate_hz": fs,
                                    "n_channels": len(canonical),
                                    "quality_flags": "|".join(flags) if flags else "clean",
                                    "quality_passed": int(len(flags) == 0),
                                    **qstats,
                                }
                            )
                            if oc_name == primary_oc:
                                ictal_count_primary += 1

                # 1b. Scan nonictal candidate blocks (non-overlapping block_s blocks outside seizure buffer)
                max_start_s = int(math.floor(dur_s)) - edge_guard_s - block_s
                for start_s in range(edge_guard_s, max_start_s + 1, block_s):
                    stop_s = start_s + block_s
                    if not is_outside_seizure_buffer(start_s, stop_s, sz_intervals, buffer_s):
                        continue
                    total_candidate_blocks_scanned += 1
                    a = start_s * fs_int
                    b = stop_s * fs_int
                    if b > n_samples:
                        continue
                    flags, _ = evaluate_multichannel_quality(data_uv[:, a:b], fs, thresholds)
                    if not flags:
                        candidates_by_rec[rec_id].append(
                            {
                                "record_id": rec_id,
                                "file": edf_name,
                                "record_order": rec_order,
                                "start_s": start_s,
                                "stop_s": stop_s,
                                "start_sample": a,
                                "stop_sample": b,
                            }
                        )

                del data_uv
                gc.collect()

            # ------------------------------------------------------------------
            # Independent per-split nonictal block selection
            # ------------------------------------------------------------------
            primary_win_s = float(outer_cfgs[primary_oc]["window_seconds"])
            primary_step_s = primary_win_s * (1.0 - float(outer_cfgs[primary_oc]["overlap"]))
            wins_per_block_primary = max(1, len(slice_interval(0, block_s * fs_int, int(round(primary_win_s * fs)), int(round(primary_step_s * fs)))))

            if balance_classes:
                target_nonictal_windows = int(round(ictal_count_primary * ni_ratio))
                target_blocks = int(math.ceil(target_nonictal_windows / wins_per_block_primary))
            else:
                target_nonictal_windows = sum(len(v) for v in candidates_by_rec.values()) * wins_per_block_primary
                target_blocks = sum(len(v) for v in candidates_by_rec.values())

            rng_split = np.random.default_rng(_deterministic_seed(base_seed, patient_id, sp, "nonictal_sampling"))
            selected_blocks = select_balanced_nonictal_blocks(candidates_by_rec, target_blocks, rng_split)
            total_clean_blocks_avail = sum(len(v) for v in candidates_by_rec.values())
            shortfall = len(selected_blocks) < target_blocks
            if shortfall:
                print(
                    f"[Stage 05 WARN] {patient_id}/{sp}: clean nonictal blocks available "
                    f"({len(selected_blocks)}) < target ({target_blocks}); using all available without cross-split borrowing."
                )

            blocks_by_rec: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for blk in selected_blocks:
                blocks_by_rec[blk["record_id"]].append(blk)

            # ------------------------------------------------------------------
            # Pass 2 (within split, 1 EDF at a time): extract selected nonictal windows
            # ------------------------------------------------------------------
            nonictal_extracted_primary = 0
            for rec in sp_recs:
                rec_id = str(rec["record_id"])
                sel_for_rec = blocks_by_rec.get(rec_id, [])
                if not sel_for_rec:
                    continue
                edf_name = str(rec["file"])
                edf_path = BASE / patient_id / edf_name
                data_uv, _, _ = read_edf_multichannel(edf_path, canonical, expected_fs=fs)

                for b_idx, blk in enumerate(sel_for_rec):
                    b_start = blk["start_sample"]
                    b_stop = blk["stop_sample"]
                    for oc_name, oc in outer_cfgs.items():
                        win_samp = int(round(oc["window_seconds"] * fs))
                        step_samp = int(round(win_samp * (1.0 - oc["overlap"])))
                        spans = slice_interval(b_start, b_stop, win_samp, step_samp)
                        for w_idx, (a, b) in enumerate(spans):
                            if oc_name == primary_oc and balance_classes and nonictal_extracted_primary >= target_nonictal_windows:
                                break
                            seg = data_uv[:, a:b].copy()
                            flags, qstats = evaluate_multichannel_quality(seg, fs, thresholds)
                            wid = f"{patient_id}_{rec_id}_{oc_name}_nonictal_b{blk['start_s']:05d}_w{w_idx:02d}"
                            cfg_windows[oc_name].append(seg.astype(np.float32))
                            cfg_meta[oc_name].append(
                                {
                                    "window_id": wid,
                                    "patient_id": patient_id,
                                    "record_id": rec_id,
                                    "file": edf_name,
                                    "event_id": "",
                                    "split": sp,
                                    "label": 0,
                                    "label_name": "nonictal",
                                    "start_sample": a,
                                    "stop_sample": b,
                                    "start_seconds": round(a / fs, 4),
                                    "stop_seconds": round(b / fs, 4),
                                    "sampling_rate_hz": fs,
                                    "n_channels": len(canonical),
                                    "quality_flags": "|".join(flags) if flags else "clean",
                                    "quality_passed": int(len(flags) == 0),
                                    **qstats,
                                }
                            )
                            if oc_name == primary_oc:
                                nonictal_extracted_primary += 1

                del data_uv
                gc.collect()

            total_sp_primary = ictal_count_primary + nonictal_extracted_primary
            shortfall_windows = max(0, target_nonictal_windows - nonictal_extracted_primary)
            actual_ni_ratio = (
                round(nonictal_extracted_primary / ictal_count_primary, 4) if ictal_count_primary > 0 else 0.0
            )
            split_sampling_report[sp] = {
                "n_records": len(sp_recs),
                "n_ictal_primary": ictal_count_primary,
                "target_nonictal_primary": target_nonictal_windows,
                "n_nonictal_primary": nonictal_extracted_primary,
                "actual_nonictal_to_ictal_ratio": actual_ni_ratio,
                "actual_ictal_fraction": round(ictal_count_primary / max(total_sp_primary, 1), 4),
                "actual_nonictal_fraction": round(nonictal_extracted_primary / max(total_sp_primary, 1), 4),
                "candidate_blocks_scanned": total_candidate_blocks_scanned,
                "clean_blocks_available": total_clean_blocks_avail,
                "clean_blocks_selected": len(selected_blocks),
                "records_contributing_nonictal": len(blocks_by_rec),
                "shortfall": shortfall or (shortfall_windows > 0),
                "shortfall_windows": shortfall_windows,
            }
            if shortfall or shortfall_windows > 0:
                print(
                    f"[Stage 05 WARN] {patient_id}/{sp}: nonictal shortfall={shortfall_windows} windows "
                    f"(actual nonictal/ictal={nonictal_extracted_primary}/{ictal_count_primary}, "
                    f"ratio={actual_ni_ratio:.3f})."
                )
            if ictal_count_primary == 0 or nonictal_extracted_primary == 0:
                patient_abort_reason = (
                    f"Split '{sp}' for patient {patient_id} is missing a class "
                    f"(ictal={ictal_count_primary}, nonictal={nonictal_extracted_primary}). "
                    "Stopping further processing for this patient."
                )
                break

        if patient_abort_reason is not None:
            if on_invalid == "error":
                raise ValueError(patient_abort_reason)
            print(f"[Stage 05 WARN] {patient_abort_reason}")
            skipped_patients.append({"patient_id": patient_id, "reason": patient_abort_reason})
            summary_per_patient[patient_id] = {
                "patient_id": patient_id,
                "status": "SKIPPED_MISSING_CLASS",
                "reason": patient_abort_reason,
                "split_sampling": split_sampling_report,
                "short_seizures_logged": short_seizures_logged,
            }
            continue

        # Save per-patient NPZs and manifests for each active outer config
        p_out.mkdir(parents=True, exist_ok=True)
        valid_patients.append(patient_id)
        patient_cfg_stats = {}
        for oc_name in outer_cfgs:
            rows = cfg_meta[oc_name]
            arr = np.stack(cfg_windows[oc_name], axis=0).astype(np.float32)
            assert np.isfinite(arr).all(), f"Non-finite samples in {patient_id}/{oc_name}"
            assert len({r["window_id"] for r in rows}) == len(rows), f"Duplicate window_id in {patient_id}/{oc_name}"

            np.savez(
                p_out / f"windows_{oc_name}.npz",
                windows=arr,
                labels=np.array([r["label"] for r in rows], dtype=np.int64),
                splits=np.array([r["split"] for r in rows]),
                window_ids=np.array([r["window_id"] for r in rows]),
                record_ids=np.array([r["record_id"] for r in rows]),
                event_ids=np.array([r["event_id"] for r in rows]),
                start_samples=np.array([r["start_sample"] for r in rows], dtype=np.int64),
                stop_samples=np.array([r["stop_sample"] for r in rows], dtype=np.int64),
                channel_names=np.array(canonical),
                fs=np.float32(fs),
            )
            savecsv(p_out / f"window_manifest_{oc_name}.csv", rows)
            combined_manifests[oc_name].extend(rows)

            patient_cfg_stats[oc_name] = {
                "total_windows": len(rows),
                "n_ictal": sum(1 for r in rows if r["label"] == 1),
                "n_nonictal": sum(1 for r in rows if r["label"] == 0),
                "by_split": {
                    sp: {
                        "total": sum(1 for r in rows if r["split"] == sp),
                        "ictal": sum(1 for r in rows if r["split"] == sp and r["label"] == 1),
                        "nonictal": sum(1 for r in rows if r["split"] == sp and r["label"] == 0),
                    }
                    for sp in ("train", "validation", "test")
                },
                "shape": list(arr.shape),
            }

        p_summary = {
            "patient_id": patient_id,
            "active_outer_configs": active_outer,
            "split_sampling": split_sampling_report,
            "short_seizures_logged": short_seizures_logged,
            "configs": patient_cfg_stats,
        }
        savejson(p_out / "window_summary.json", p_summary)
        summary_per_patient[patient_id] = p_summary

        st = patient_cfg_stats[primary_oc]
        print(
            f"[Stage 05] {patient_id} ({primary_oc}): total={st['total_windows']} "
            f"(ictal={st['n_ictal']}, nonictal={st['n_nonictal']}) | "
            f"train={st['by_split']['train']['total']}, "
            f"val={st['by_split']['validation']['total']}, "
            f"test={st['by_split']['test']['total']}"
        )

    if not valid_patients:
        raise RuntimeError(f"No valid patients produced complete two-class splits in Stage 05. Skipped: {skipped_patients}")

    for oc_name, rows in combined_manifests.items():
        if rows:
            savecsv(out_root / f"window_manifest_{oc_name}.csv", rows)

    savejson(
        out_root / "window_summary.json",
        {
            "valid_patients": valid_patients,
            "skipped_patients": skipped_patients,
            "canonical_channels": canonical,
            "fs": fs,
            "active_outer_configs": active_outer,
            "primary_outer_config": primary_oc,
            "sampling_config": sampling_cfg,
            "per_patient": summary_per_patient,
        },
    )
    print(f"Stage 05 completed: {out_root}")


if __name__ == "__main__":
    main()
