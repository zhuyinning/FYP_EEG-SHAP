"""Stage 08: PyTorch Dataset and DataLoader for CHB-MIT STFT/CWT time-frequency tensors.

Supports three modes:
  - clean (default): original windows without injected artifacts.
  - contaminated: all injected versions with their source labels.
  - paired: matched original and injected tensors for each pair_id.
Both individual modes return x [C, F, T]. Paired returns x_original and x_augmented.
All modes include y, window_id, pair_id, artifact_type, snr_db and patient_id.

Running this module directly executes full DataLoader batch verification across
STFT and CWT, all three modes, and saves reports to
08_dataloader_verification/{chb01,chb03,chb05}/.
"""
import gc
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from chbmit_pipeline import (
    BASE,
    get_active_transforms,
    load_week5_config,
    readcsv,
    savejson,
)


MODES = ("clean", "contaminated", "paired")
SPLITS = ("train", "validation", "test")


class SpectrogramDataset(Dataset):
    """PyTorch Dataset reading one (outer_config, transform_name) tensor configuration."""

    def __init__(
        self,
        tensor_root: Path,
        outer_config: str = "w2s_o0",
        transform_name: str = "cwt_f32",
        patients: list = None,
        patient_id: str = None,
        split: str = None,
        mode: str = "clean",
        log_power: bool = True,
        log_eps: float = 1e-12,
        window_ids=None,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unsupported mode: {mode}. Choose from {MODES}.")
        if split is not None and split not in SPLITS:
            raise ValueError(f"Unsupported split: {split}. Choose from {SPLITS} or None.")
        if patient_id is not None:
            patients = [patient_id]

        self.tensor_root = Path(tensor_root)
        self.outer_config = outer_config
        self.transform_name = transform_name
        self.mode = mode
        self.split = split
        self.log_power = log_power
        self.log_eps = float(log_eps)
        allowed_wids = None if window_ids is None else {str(w) for w in window_ids}

        if patients is None:
            patients = sorted(
                p.name for p in self.tensor_root.iterdir()
                if p.is_dir() and (p / f"tensors_{outer_config}_{transform_name}.npz").exists()
            )
        if not patients:
            raise FileNotFoundError(
                f"No patient tensor bundles found for {outer_config}/{transform_name} in {self.tensor_root}"
            )

        self._bundles = []
        self._index = []  # list of lightweight tuples pointing into self._bundles
        self.frequencies_hz = None
        self.times_s = None
        self.channel_names = None

        for b_idx, pid in enumerate(patients):
            npz_path = self.tensor_root / pid / f"tensors_{outer_config}_{transform_name}.npz"
            with np.load(npz_path, allow_pickle=False) as d:
                orig_p = None if mode == "contaminated" else d["orig_power"].astype(np.float32)
                aug_p = None if mode == "clean" else d["aug_power"].astype(np.float32)
                src_idx = d["pair_source_indices"].astype(np.int64)
                orig_wids = [str(v) for v in d["orig_window_ids"]]
                orig_labels = d["orig_labels"].astype(np.int64)
                orig_splits = [str(v) for v in d["orig_splits"]] if "orig_splits" in d else [""] * len(orig_wids)
                pair_ids = [str(v) for v in d["pair_ids"]]
                pair_labels = d["pair_labels"].astype(np.int64)
                pair_splits = (
                    [str(v) for v in d["pair_splits"]]
                    if "pair_splits" in d
                    else [orig_splits[int(s)] for s in src_idx]
                )
                art_types = [str(v) for v in d["artifact_types"]]
                target_snrs = d["target_snr_db"].astype(np.float32)
                if self.frequencies_hz is None:
                    self.frequencies_hz = d["frequencies_hz"].copy()
                    self.times_s = d["times_s"].copy()
                    self.channel_names = [str(v) for v in d["channel_names"]]

            self._bundles.append(
                {
                    "patient_id": pid,
                    "orig_power": orig_p,
                    "aug_power": aug_p,
                }
            )

            if mode == "clean":
                for i, wid in enumerate(orig_wids):
                    sp_val = orig_splits[i]
                    if split is not None and sp_val != split:
                        continue
                    if allowed_wids is not None and wid not in allowed_wids:
                        continue
                    self._index.append((
                        b_idx, i, i, int(orig_labels[i]), wid,
                        f"{wid}__none", "none", float("inf"), pid, sp_val,
                    ))
            else:
                for j, pair_id in enumerate(pair_ids):
                    source = int(src_idx[j])
                    wid = orig_wids[source]
                    sp_val = pair_splits[j]
                    if split is not None and sp_val != split:
                        continue
                    if allowed_wids is not None and wid not in allowed_wids:
                        continue
                    self._index.append((
                        b_idx, source, j, int(pair_labels[j]), wid,
                        pair_id, art_types[j], float(target_snrs[j]), pid, sp_val,
                    ))

    def indices_for_window_ids(self, window_ids) -> list:
        """Return dataset indices whose source window_id is in window_ids."""
        target = {str(w) for w in window_ids}
        return [idx for idx, entry in enumerate(self._index) if entry[4] in target]

    def _format_power(self, arr: np.ndarray) -> torch.Tensor:
        if self.log_power:
            arr = 10.0 * np.log10(np.maximum(arr, 0.0) + self.log_eps)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        b_idx, source, pos, y, wid, pair_id, artifact, snr, patient, sp_val = self._index[idx]
        bundle = self._bundles[b_idx]
        sample = {
            "y": torch.tensor(y, dtype=torch.long),
            "window_id": wid,
            "pair_id": pair_id,
            "artifact_type": artifact,
            "snr_db": torch.tensor(snr, dtype=torch.float32),
            "patient_id": patient,
            "split": sp_val,
        }
        if self.mode == "paired":
            sample["x_original"] = self._format_power(bundle["orig_power"][source])
            sample["x_augmented"] = self._format_power(bundle["aug_power"][pos])
        else:
            key = "orig_power" if self.mode == "clean" else "aug_power"
            sample["x"] = self._format_power(bundle[key][pos])
        return sample


def create_dataloader(
    tensor_root: Path,
    outer_config: str = "w2s_o0",
    transform_name: str = "cwt_f32",
    patients: list = None,
    patient_id: str = None,
    split: str = None,
    mode: str = "clean",
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    log_power: bool = True,
    window_ids=None,
) -> tuple:
    ds = SpectrogramDataset(
        tensor_root=tensor_root,
        outer_config=outer_config,
        transform_name=transform_name,
        patients=patients,
        patient_id=patient_id,
        split=split,
        mode=mode,
        log_power=log_power,
        window_ids=window_ids,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return ds, loader


def verify_and_report():
    cfg = load_week5_config()
    tensor_root = BASE / "07_tf_tensors"
    out_root = BASE / "08_dataloader_verification"
    out_root.mkdir(parents=True, exist_ok=True)
    outer_cfg = cfg["primary_outer_config"]
    bsz = int(cfg["dataloader_config"]["batch_size"])

    # Load ground-truth Stage 05 window manifest for label, patient, and split consistency checks
    src_rows = readcsv(BASE / "05_labeled_windows" / f"window_manifest_{outer_cfg}.csv")
    gt_label = {r["window_id"]: int(r["label"]) for r in src_rows}
    gt_patient = {r["window_id"]: r["patient_id"] for r in src_rows}
    gt_split = {r["window_id"]: r.get("split", "") for r in src_rows}
    valid_patients = []
    for r in src_rows:
        if r["patient_id"] not in valid_patients:
            valid_patients.append(r["patient_id"])

    active_transforms = get_active_transforms(cfg, outer_cfg)
    if not active_transforms:
        active_transforms = [cfg.get("primary_transform", "cwt_f32")]

    torch.manual_seed(int(cfg["seed"]))
    n_conds = len(cfg["artifact_config"]["types"]) * len(cfg["artifact_config"]["snr_db"])

    # Aggregate summary per (transform_name, mode) while keeping peak RAM bounded to 1 patient
    agg_lens = {(t_name, mode): 0 for t_name in active_transforms for mode in MODES}
    agg_first_batch = {}

    for pid in valid_patients:
        p_out = out_root / pid
        p_out.mkdir(parents=True, exist_ok=True)
        p_checks = {}

        for t_name in active_transforms:
            result = {"splits": {sp: {} for sp in SPLITS}}
            for mode in MODES:
                # Single NPZ load per (patient, transform, mode); reuse via Subset across splits
                ds, loader = create_dataloader(
                    tensor_root=tensor_root,
                    outer_config=outer_cfg,
                    transform_name=t_name,
                    patient_id=pid,
                    split=None,
                    mode=mode,
                    batch_size=bsz,
                    shuffle=True,
                )
                agg_lens[(t_name, mode)] += len(ds)

                for b_i, batch in enumerate(loader):
                    if mode != "paired":
                        x = batch["x"]
                        assert torch.isfinite(x).all(), f"NaN/Inf in x ({pid}, {t_name}, {mode})"
                        if mode == "clean":
                            assert all(a == "none" for a in batch["artifact_type"])
                        elif mode == "contaminated":
                            assert "none" not in batch["artifact_type"]
                            assert torch.isfinite(batch["snr_db"]).all()
                        shape_info = {"x": list(x.shape), "y": list(batch["y"].shape)}
                    else:
                        xo, xa = batch["x_original"], batch["x_augmented"]
                        assert torch.isfinite(xo).all() and torch.isfinite(xa).all(), (
                            f"NaN/Inf ({pid}, {t_name}, paired)"
                        )
                        assert torch.isfinite(batch["snr_db"]).all(), "Paired snr_db should be finite"
                        shape_info = {
                            "x_original": list(xo.shape),
                            "x_augmented": list(xa.shape),
                            "y": list(batch["y"].shape),
                        }

                    y_list = batch["y"].tolist()
                    for wid, y_val, patient, sp_val in zip(
                        batch["window_id"], y_list, batch["patient_id"], batch["split"]
                    ):
                        assert patient == pid, f"Unexpected patient {patient} != {pid}"
                        assert gt_label[wid] == y_val, f"Label mismatch for {wid}"
                        assert gt_patient[wid] == patient, f"Patient mismatch for {wid}"
                        if gt_split[wid]:
                            assert gt_split[wid] == sp_val, f"Split mismatch for {wid}"

                    if b_i == 0 and (t_name, mode) not in agg_first_batch:
                        agg_first_batch[(t_name, mode)] = {
                            **shape_info,
                            "sample_y": y_list[:6],
                            "sample_artifact_types": list(batch["artifact_type"][:6]),
                            "sample_snr_db": [
                                "inf" if not np.isfinite(v) else float(v)
                                for v in batch["snr_db"].tolist()[:6]
                            ],
                            "sample_window_ids": list(batch["window_id"][:3]),
                            "sample_pair_ids": list(batch["pair_id"][:3]),
                        }

                # Per-split verification via Subset on the already-loaded single-patient Dataset
                for sp in SPLITS:
                    sp_idxs = [idx for idx, entry in enumerate(ds._index) if entry[9] == sp]
                    assert sp_idxs, f"No samples for {pid}/{t_name}/{mode}/split={sp}"
                    sp_loader = DataLoader(Subset(ds, sp_idxs), batch_size=bsz, shuffle=False, num_workers=0)
                    sp_batch = next(iter(sp_loader))
                    assert all(s == sp for s in sp_batch["split"])
                    result["splits"][sp][f"{mode}_len"] = len(sp_idxs)
                    keys = {"x_original": "x_orig", "x_augmented": "x_aug"} if mode == "paired" else {"x": "x"}
                    for key, name in keys.items():
                        assert torch.isfinite(sp_batch[key]).all()
                        result["splits"][sp][f"{mode}_batch_{name}_shape"] = list(sp_batch[key].shape)
                    del sp_loader

                del ds, loader
                gc.collect()

            for sp in SPLITS:
                sp_res = result["splits"][sp]
                assert sp_res["contaminated_len"] == sp_res["clean_len"] * n_conds
                assert sp_res["paired_len"] == sp_res["contaminated_len"]
            p_checks[t_name] = dict(result, finite=True)

        savejson(p_out / "patient_dataloader_check.json", {"patient_id": pid, "checks": p_checks})
        print(f"[PASS] Patient {pid} verified across {active_transforms} (modes={MODES}, splits={SPLITS})")

    checks = []
    for t_name in active_transforms:
        for mode in MODES:
            rec = {
                "outer_config": outer_cfg,
                "transform_name": t_name,
                "mode": mode,
                "dataset_len": agg_lens[(t_name, mode)],
                "batch_size": bsz,
                "first_batch": agg_first_batch[(t_name, mode)],
                "finite_check": "PASS",
                "label_consistency_check": "PASS",
                "patient_consistency_check": "PASS",
                "split_consistency_check": "PASS",
            }
            checks.append(rec)
            print(f"[PASS] {t_name:14s} | mode={mode:12s} | total_len={rec['dataset_len']:5d}")

    savejson(
        out_root / "dataloader_verification.json",
        {
            "outer_config": outer_cfg,
            "active_transforms": active_transforms,
            "valid_patients": valid_patients,
            "batch_size": bsz,
            "checks": checks,
            "all_passed": True,
        },
    )
    print(f"Stage 08 completed: {out_root}")


if __name__ == "__main__":
    verify_and_report()
