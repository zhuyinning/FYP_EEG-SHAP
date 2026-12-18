"""Stage 11b: Final Within-Subject Window Split Mapping & Leakage Validation.

Inherits fixed EDF record-level splits directly from Stage 04 (04_record_splits/)
and Stage 05 (05_labeled_windows/). Never re-selects EDF records or re-assigns
windows. Preserves the exact 11_within_subject_splits/ output interface for Week 7/8.

Verifies:
  - Stage 04 record_split_manifest.csv vs Stage 05 window_manifest split consistency
  - Zero record overlap, event overlap, window overlap, and signal time overlap
  - Label & split consistency between clean windows and Stage 06 artifact pairs
  - Complete 1-to-9 synthetic artifact pairing per source window
  - Presence of both classes (ictal & nonictal) in train, validation, and test
  - SHA-256 hash saved in split_audit.json for downstream integrity checks
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from chbmit_pipeline import (
    BASE,
    digest,
    load_record_split_audit,
    load_record_split_manifest,
    load_week5_config,
    load_week7_config,
    plt,
    readcsv,
    savecsv,
    savejson,
)

OUT_DIR = BASE / "11_within_subject_splits"
SPLITS = ("train", "validation", "test")


def _natural_record_key(record_id: str) -> Tuple:
    parts = re.split(r"(\d+)", str(record_id))
    return tuple(int(p) if p.isdigit() else p for p in parts)


def load_patient_manifest(patient_id: str, cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load Stage 05 window manifest and Stage 06 pair manifest for one patient."""
    oc = cfg["outer_config"]
    w_path = BASE / "05_labeled_windows" / patient_id / f"window_manifest_{oc}.csv"
    if not w_path.exists():
        comb_w = BASE / "05_labeled_windows" / f"window_manifest_{oc}.csv"
        if not comb_w.exists():
            raise FileNotFoundError(f"Missing window manifest for {patient_id}: {w_path}")
        raw_w = [r for r in readcsv(comb_w) if r["patient_id"] == patient_id]
    else:
        raw_w = readcsv(w_path)

    p_path = BASE / "06_artifact_pairs" / patient_id / f"pair_manifest_{oc}.csv"
    if not p_path.exists():
        comb_p = BASE / "06_artifact_pairs" / f"pair_manifest_{oc}.csv"
        if not comb_p.exists():
            raise FileNotFoundError(f"Missing pair manifest for {patient_id}: {p_path}")
        raw_p = [r for r in readcsv(comb_p) if r["patient_id"] == patient_id]
    else:
        raw_p = readcsv(p_path)

    rows = []
    for r in raw_w:
        sp = str(r.get("split", "")).strip()
        if sp not in SPLITS:
            raise ValueError(
                f"Window {r.get('window_id')} for {patient_id} has invalid or missing split={sp!r}. "
                "Re-run Stage 04 and Stage 05."
            )
        rows.append(
            {
                "patient_id": str(r["patient_id"]).strip(),
                "record_id": str(r["record_id"]).strip(),
                "window_id": str(r["window_id"]).strip(),
                "event_id": str(r.get("event_id", "")).strip(),
                "label": int(r["label"]),
                "start_sample": int(r["start_sample"]),
                "stop_sample": int(r["stop_sample"]),
                "start_seconds": float(r["start_seconds"]),
                "stop_seconds": float(r["stop_seconds"]),
                "split": sp,
            }
        )
    rows.sort(key=lambda x: (_natural_record_key(x["record_id"]), x["start_sample"], x["window_id"]))
    return rows, raw_p


def validate_patient_split(
    assigned_rows: Sequence[Dict[str, Any]],
    pair_rows: Sequence[Dict[str, Any]],
    stage04_record_map: Dict[str, str],
    split_cfg: Dict[str, Any],
    expected_pairs_per_window: int = 9,
) -> Dict[str, Any]:
    """Audit Stage 04 consistency, zero overlap, label/split consistency, and 1-to-9 pairing."""
    by_split = {sp: [r for r in assigned_rows if r["split"] == sp] for sp in SPLITS}

    # Stage 04 <-> Stage 05 record-to-split consistency
    stage04_consistency = all(
        r["record_id"] in stage04_record_map and stage04_record_map[r["record_id"]] == r["split"]
        for r in assigned_rows
    )

    # Window overlap
    win_sets = {sp: {r["window_id"] for r in by_split[sp]} for sp in SPLITS}
    window_overlap = bool(
        (win_sets["train"] & win_sets["validation"])
        or (win_sets["train"] & win_sets["test"])
        or (win_sets["validation"] & win_sets["test"])
    )

    # Record overlap
    rec_sets = {sp: {r["record_id"] for r in by_split[sp]} for sp in SPLITS}
    record_overlap = bool(
        (rec_sets["train"] & rec_sets["validation"])
        or (rec_sets["train"] & rec_sets["test"])
        or (rec_sets["validation"] & rec_sets["test"])
    )

    # Event overlap
    ev_sets = {sp: {r["event_id"] for r in by_split[sp] if r["event_id"]} for sp in SPLITS}
    event_overlap = bool(
        (ev_sets["train"] & ev_sets["validation"])
        or (ev_sets["train"] & ev_sets["test"])
        or (ev_sets["validation"] & ev_sets["test"])
    )

    # Signal time overlap across splits within same record
    time_overlap = False
    for rec_id in {r["record_id"] for r in assigned_rows}:
        rec_rows = sorted(
            [r for r in assigned_rows if r["record_id"] == rec_id],
            key=lambda x: (x["start_sample"], x["stop_sample"]),
        )
        for a, b in zip(rec_rows, rec_rows[1:]):
            if a["split"] != b["split"] and int(b["start_sample"]) < int(a["stop_sample"]):
                time_overlap = True

    # Both classes present in every split
    both_classes_present = all(
        any(r["label"] == 0 for r in by_split[sp]) and any(r["label"] == 1 for r in by_split[sp])
        for sp in SPLITS
    )

    # Label, split, and 1-to-9 pairing consistency against Stage 06
    src_map = {r["window_id"]: r for r in assigned_rows}
    pair_conds_by_wid: Dict[str, set] = defaultdict(set)
    label_consistency = True
    pair_split_consistency = True
    for pr in pair_rows:
        swid = str(pr["source_window_id"]).strip()
        if swid not in src_map:
            continue
        pair_conds_by_wid[swid].add((str(pr["artifact_type"]), float(pr["target_snr_db"])))
        if int(pr["label"]) != int(src_map[swid]["label"]):
            label_consistency = False
        if "split" in pr and str(pr["split"]).strip() != src_map[swid]["split"]:
            pair_split_consistency = False

    complete_artifact_pairing = all(
        len(pair_conds_by_wid[wid]) == expected_pairs_per_window for wid in src_map
    )

    req_both = bool(split_cfg.get("require_both_classes", True))
    passed = (
        stage04_consistency
        and not window_overlap
        and not record_overlap
        and not event_overlap
        and not time_overlap
        and label_consistency
        and pair_split_consistency
        and complete_artifact_pairing
        and (both_classes_present if req_both else True)
    )

    return {
        "stage04_consistency": stage04_consistency,
        "record_overlap": record_overlap,
        "event_overlap": event_overlap,
        "window_overlap": window_overlap,
        "time_overlap": time_overlap,
        "label_consistency": label_consistency,
        "pair_split_consistency": pair_split_consistency,
        "complete_artifact_pairing": complete_artifact_pairing,
        "both_classes_present": both_classes_present,
        "status": "PASS" if passed else "FAIL",
    }


def _plot_split_distribution(summary_rows: Sequence[Dict[str, Any]], out_path: Path, dpi: int = 300) -> None:
    patients = []
    for r in summary_rows:
        if r["patient_id"] not in patients:
            patients.append(r["patient_id"])
    if not patients:
        return

    fig, axes = plt.subplots(1, len(patients), figsize=(max(6.2, 5.2 * len(patients)), 4.6), constrained_layout=True)
    if len(patients) == 1:
        axes = [axes]

    x = np.arange(len(SPLITS))
    w = 0.34
    for ax, pid in zip(axes, patients):
        p_rows = {r["split"]: r for r in summary_rows if r["patient_id"] == pid}
        nonictal = [int(p_rows[sp]["n_nonictal"]) for sp in SPLITS]
        ictal = [int(p_rows[sp]["n_ictal"]) for sp in SPLITS]
        actual_pct = [100.0 * float(p_rows[sp]["actual_ratio"]) for sp in SPLITS]
        target_pct = [100.0 * float(p_rows[sp]["target_ratio"]) for sp in SPLITS]

        b1 = ax.bar(x - w / 2, nonictal, width=w, color="#4c78a8", alpha=0.88, label="Nonictal (0)")
        b2 = ax.bar(x + w / 2, ictal, width=w, color="#e45756", alpha=0.88, label="Ictal (1)")
        for bars in (b1, b2):
            for bar in bars:
                h = int(bar.get_height())
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, str(h), ha="center", va="bottom", fontsize=8.5)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{sp.title()}\n({a:.1f}% vs {t:.0f}%)" for sp, a, t in zip(SPLITS, actual_pct, target_pct)],
            fontsize=8.5,
        )
        ax.set_ylabel("Clean Source Windows")
        ax.set_title(f"Patient {pid}: Final Window Split Distribution", fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper right")
        ax.grid(axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def save_split_outputs(
    manifest_rows: List[Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
    audit_payload: Dict[str, Any],
    split_cfg: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.csv"
    summary_path = output_dir / "split_summary.csv"
    audit_path = output_dir / "split_audit.json"
    cfg_path = output_dir / "split_config.json"

    savecsv(manifest_path, manifest_rows)
    savecsv(summary_path, summary_rows)
    savejson(cfg_path, split_cfg)

    manifest_hash = digest(manifest_path)
    audit_payload["split_manifest_hash"] = manifest_hash
    savejson(audit_path, audit_payload)

    _plot_split_distribution(summary_rows, output_dir / "figures" / "split_distribution.png")
    return audit_payload


def build_splits(cfg: Optional[Dict[str, Any]] = None, write_outputs: bool = True) -> Dict[str, Any]:
    """Validate and materialize final window-level split manifest inherited from Stage 04/05."""
    cfg = cfg if cfg is not None else load_week7_config()
    w5_cfg = load_week5_config()
    split_cfg = cfg["split"]
    seed = int(cfg["seed"])
    on_invalid = str(split_cfg.get("on_invalid_patient", "skip")).strip().lower()
    expected_pairs = len(w5_cfg["artifact_config"]["types"]) * len(w5_cfg["artifact_config"]["snr_db"])

    s04_rows = load_record_split_manifest(verify_hash=True)
    s04_audit = load_record_split_audit()
    s04_valid = list(s04_audit["valid_patients"])

    s05_summary_path = BASE / "05_labeled_windows" / "window_summary.json"
    s05_valid = s04_valid
    s05_skipped: List[Dict[str, Any]] = []
    if s05_summary_path.exists():
        s05_summary = json.loads(s05_summary_path.read_text(encoding="utf-8"))
        s05_valid = list(s05_summary.get("valid_patients", s04_valid))
        s05_skipped = list(s05_summary.get("skipped_patients", []))

    configured_patients = list(cfg["patients"])
    target_patients = [p for p in configured_patients if p in s04_valid and p in s05_valid]

    s04_map_by_patient: Dict[str, Dict[str, str]] = defaultdict(dict)
    for r in s04_rows:
        s04_map_by_patient[str(r["patient_id"])][str(r["record_id"])] = str(r["split"])

    target_ratios = {
        "train": float(split_cfg["train_ratio"]),
        "validation": float(split_cfg["validation_ratio"]),
        "test": float(split_cfg["test_ratio"]),
    }

    manifest_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    valid_patients: List[str] = []
    skipped_patients: List[Dict[str, Any]] = list(s04_audit.get("skipped_patients", [])) + s05_skipped
    per_patient_audit: Dict[str, Any] = {}

    for pid in target_patients:
        rows, pair_rows = load_patient_manifest(pid, cfg)
        p_audit = validate_patient_split(
            rows,
            pair_rows,
            s04_map_by_patient[pid],
            split_cfg,
            expected_pairs_per_window=expected_pairs,
        )
        if p_audit["status"] != "PASS":
            msg = f"Patient {pid} failed Stage 11b split validation: {p_audit}"
            if on_invalid == "error":
                raise ValueError(msg)
            print(f"[Stage 11b WARN] {msg}")
            skipped_patients.append({"patient_id": pid, "reason": msg})
            per_patient_audit[pid] = p_audit
            continue

        valid_patients.append(pid)
        for r in rows:
            manifest_rows.append(
                {
                    "patient_id": r["patient_id"],
                    "record_id": r["record_id"],
                    "window_id": r["window_id"],
                    "event_id": r["event_id"],
                    "label": r["label"],
                    "start_sample": r["start_sample"],
                    "stop_sample": r["stop_sample"],
                    "start_seconds": r["start_seconds"],
                    "stop_seconds": r["stop_seconds"],
                    "split": r["split"],
                }
            )

        total_clean = len(rows)
        for sp in SPLITS:
            sp_rows = [r for r in rows if r["split"] == sp]
            n_clean = len(sp_rows)
            n_nonictal = sum(1 for r in sp_rows if r["label"] == 0)
            n_ictal = sum(1 for r in sp_rows if r["label"] == 1)
            n_records = len({r["record_id"] for r in sp_rows})
            n_seizures = len({r["event_id"] for r in sp_rows if r["event_id"]})
            summary_rows.append(
                {
                    "patient_id": pid,
                    "split": sp,
                    "n_records": n_records,
                    "n_seizures": n_seizures,
                    "n_nonictal": n_nonictal,
                    "n_ictal": n_ictal,
                    "n_clean": n_clean,
                    "n_contaminated": n_clean * expected_pairs,
                    "target_ratio": target_ratios[sp],
                    "actual_ratio": round(n_clean / max(total_clean, 1), 6),
                }
            )

        per_patient_audit[pid] = {
            **p_audit,
            "records_by_split": {
                sp: sorted({r["record_id"] for r in rows if r["split"] == sp}, key=_natural_record_key)
                for sp in SPLITS
            },
            "n_clean_total": total_clean,
        }

    if not valid_patients:
        raise RuntimeError(f"No valid patients passed Stage 11b split validation. Skipped: {skipped_patients}")

    overall_audit = {
        "strategy": split_cfg["strategy"],
        "unit": split_cfg.get("unit", "record"),
        "order": split_cfg.get("order", "chronological"),
        "inherited_from_stage04": True,
        "stage04_record_split_hash": s04_audit.get("record_split_manifest_hash", ""),
        "outer_config": cfg["outer_config"],
        "transform": cfg["transform"],
        "configured_patients": configured_patients,
        "valid_patients": valid_patients,
        "skipped_patients": skipped_patients,
        "stage04_consistency": all(per_patient_audit[p]["stage04_consistency"] for p in valid_patients),
        "record_overlap": any(per_patient_audit[p]["record_overlap"] for p in valid_patients),
        "event_overlap": any(per_patient_audit[p]["event_overlap"] for p in valid_patients),
        "window_overlap": any(per_patient_audit[p]["window_overlap"] for p in valid_patients),
        "time_overlap": any(per_patient_audit[p]["time_overlap"] for p in valid_patients),
        "label_consistency": all(per_patient_audit[p]["label_consistency"] for p in valid_patients),
        "pair_split_consistency": all(per_patient_audit[p]["pair_split_consistency"] for p in valid_patients),
        "complete_artifact_pairing": all(per_patient_audit[p]["complete_artifact_pairing"] for p in valid_patients),
        "both_classes_present": all(per_patient_audit[p]["both_classes_present"] for p in valid_patients),
        "per_patient": per_patient_audit,
        "status": "PASS",
    }

    if write_outputs:
        split_cfg_snapshot = {
            "patients": configured_patients,
            "seed": seed,
            "outer_config": cfg["outer_config"],
            "transform": cfg["transform"],
            "split": split_cfg,
            "inherited_from_stage04": True,
        }
        overall_audit = save_split_outputs(
            manifest_rows, summary_rows, overall_audit, split_cfg_snapshot, OUT_DIR
        )

    return {
        "manifest_rows": manifest_rows,
        "summary_rows": summary_rows,
        "audit": overall_audit,
    }


def main() -> None:
    res = build_splits(write_outputs=True)
    audit = res["audit"]
    print(
        f"[Stage 11b] PASS (inherited from Stage 04): valid_patients={audit['valid_patients']} | "
        f"skipped={len(audit['skipped_patients'])} | "
        f"manifest_rows={len(res['manifest_rows'])} | "
        f"hash={audit['split_manifest_hash'][:12]}..."
    )
    print(f"Stage 11b completed: {OUT_DIR}")


if __name__ == "__main__":
    main()
