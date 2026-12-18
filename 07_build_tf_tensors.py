"""Stage 07: Batch STFT and CWT time-frequency tensor generation & parameter benchmarking.

Implements the requested clean interface:
    stft_power(window, fs, config) -> power, frequencies_hz, times_s
    cwt_power(window, fs, config)  -> power, frequencies_hz, times_s
    build_tensors(manifest, transform_config, output_dir)

Outputs float32 [C, F, T] tensors per patient into 07_tf_tensors/{chb01,chb03,chb05}/
along with frequency/time axes, full configs, and generation-cost benchmarks.
"""
import gc
from pathlib import Path
import json
import time
import numpy as np
import pywt
from scipy.signal import stft

from chbmit_pipeline import (
    BASE,
    get_active_outer_configs,
    get_active_transforms,
    load_week5_config,
    savecsv,
    savejson,
)


def stft_power(window: np.ndarray, fs: float, config: dict):
    """Compute STFT power spectrum |STFT|^2 on [C, N] or [B, C, N] input.

    Returns:
        power: float32 array of shape [C, F, T] or [B, C, F, T]
        frequencies_hz: float32 array [F]
        times_s: float32 array [T]
    """
    arr = np.asarray(window, dtype=np.float32)
    f, t, z = stft(
        arr,
        fs=fs,
        window=config.get("window", "hann"),
        nperseg=int(config["nperseg"]),
        noverlap=int(config["noverlap"]),
        nfft=int(config.get("nfft", config["nperseg"])),
        detrend=False,
        boundary=None,
        padded=False,
        scaling="psd",
        axis=-1,
    )
    pwr = (np.abs(z) ** 2).astype(np.float32)
    fmin = float(config.get("fmin_hz", 0.0))
    fmax = float(config.get("fmax_hz", fs / 2.0))
    fmask = (f >= fmin) & (f <= fmax)
    f_sel = f[fmask].astype(np.float32)
    t_sel = t.astype(np.float32)
    if pwr.ndim == 3:
        pwr = pwr[:, fmask, :]
    else:
        pwr = pwr[:, :, fmask, :]
    return pwr, f_sel, t_sel


def cwt_power(window: np.ndarray, fs: float, config: dict):
    """Compute Complex Morlet CWT coefficient power |CWT|^2 on [C, N] or [B, C, N] input.

    Returns:
        power: float32 array of shape [C, F, T] or [B, C, F, T]
        frequencies_hz: float32 array [F]
        times_s: float32 array [T]
    """
    arr = np.asarray(window, dtype=np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None, ...]  # [1, C, N]

    wavelet = str(config.get("wavelet", "cmor1.5-1.0"))
    n_freqs = int(config["n_freqs"])
    fmin = float(config.get("fmin_hz", 1.0))
    fmax = float(config.get("fmax_hz", 40.0))
    pool = int(config.get("time_pool_factor", 8))

    freqs = np.geomspace(fmin, fmax, n_freqs).astype(np.float64)
    scales = pywt.frequency2scale(wavelet, freqs / float(fs))

    # Process in chunks to keep peak RAM modest
    bsz = arr.shape[0]
    chunk_size = 32
    out_chunks = []
    n_samp = arr.shape[-1]
    t_full = (np.arange(n_samp, dtype=np.float64) + 0.5) / float(fs)

    for start in range(0, bsz, chunk_size):
        sub = arr[start : start + chunk_size]
        coef, _ = pywt.cwt(sub, scales, wavelet, sampling_period=1.0 / float(fs), axis=-1, method="fft")
        # coef shape: [F, b, C, N] -> [b, C, F, N]
        p_chunk = (np.abs(coef) ** 2).astype(np.float32).transpose(1, 2, 0, 3)
        if pool > 1:
            trim = (n_samp // pool) * pool
            p_chunk = p_chunk[..., :trim].reshape(
                p_chunk.shape[0], p_chunk.shape[1], p_chunk.shape[2], trim // pool, pool
            ).mean(axis=-1)
        out_chunks.append(p_chunk)

    pwr = np.concatenate(out_chunks, axis=0)
    if pool > 1:
        trim = (n_samp // pool) * pool
        times_s = t_full[:trim].reshape(trim // pool, pool).mean(axis=-1).astype(np.float32)
    else:
        times_s = t_full.astype(np.float32)

    if single:
        pwr = pwr[0]
    return pwr, freqs.astype(np.float32), times_s


def build_tensors(manifest: list, transform_config: dict, output_dir: Path) -> list:
    """Batch-build STFT or CWT tensors from Stage 06 patient pair files.

    Args:
        manifest: list of dicts with keys: patient_id, outer_config, pair_npz_path, transform_name
        transform_config: dict specifying STFT or CWT parameters
        output_dir: root directory (07_tf_tensors) where per-patient subfolders live

    Returns:
        list of metadata/benchmark dicts for every saved tensor bundle.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    kind = transform_config["transform"]
    fn = stft_power if kind == "stft" else cwt_power

    records = []
    for item in manifest:
        patient_id = item["patient_id"]
        outer_cfg = item["outer_config"]
        t_name = item["transform_name"]
        pair_npz = Path(item["pair_npz_path"])

        p_out = output_dir / patient_id
        p_out.mkdir(parents=True, exist_ok=True)

        with np.load(pair_npz, allow_pickle=False) as d:
            orig_w = d["orig_windows"]
            aug_w = d["augmented_windows"]
            fs = float(d["sampling_rate_hz"])
            meta = {
                "pair_source_indices": d["pair_source_indices"],
                "orig_window_ids": d["orig_window_ids"],
                "orig_labels": d["orig_labels"],
                "orig_splits": d["orig_splits"],
                "orig_event_ids": d["orig_event_ids"],
                "orig_record_ids": d["orig_record_ids"],
                "pair_ids": d["pair_ids"],
                "pair_labels": d["pair_labels"],
                "pair_splits": d["pair_splits"],
                "artifact_types": d["artifact_types"],
                "target_snr_db": d["target_snr_db"],
                "achieved_snr_db": d["achieved_snr_db"],
                "channel_names": d["channel_names"],
                "sampling_rate_hz": d["sampling_rate_hz"],
            }

        t0 = time.perf_counter()
        orig_p, freqs_hz, times_s = fn(orig_w, fs, transform_config)
        aug_p, _, _ = fn(aug_w, fs, transform_config)
        elapsed_s = time.perf_counter() - t0

        assert orig_p.dtype == np.float32 and aug_p.dtype == np.float32
        assert orig_p.shape[1:] == aug_p.shape[1:], f"Shape mismatch: {orig_p.shape} vs {aug_p.shape}"
        assert np.isfinite(orig_p).all() and np.isfinite(aug_p).all(), (
            f"Non-finite values in {patient_id}/{outer_cfg}/{t_name}"
        )
        assert np.array_equal(meta["pair_labels"], meta["orig_labels"][meta["pair_source_indices"]])
        assert np.array_equal(meta["pair_splits"], meta["orig_splits"][meta["pair_source_indices"]])

        out_path = p_out / f"tensors_{outer_cfg}_{t_name}.npz"
        np.savez_compressed(
            out_path,
            orig_power=orig_p,
            aug_power=aug_p,
            frequencies_hz=freqs_hz,
            times_s=times_s,
            transform_name=np.array(t_name),
            transform_type=np.array(kind),
            outer_config=np.array(outer_cfg),
            transform_config_json=np.array(json.dumps(transform_config)),
            **meta,
        )

        n_total = int(orig_p.shape[0] + aug_p.shape[0])
        c, f_dim, t_dim = int(orig_p.shape[1]), int(orig_p.shape[2]), int(orig_p.shape[3])
        kb_per_window = (c * f_dim * t_dim * 4) / 1024.0
        file_mb = out_path.stat().st_size / (1024.0 * 1024.0)

        records.append(
            {
                "patient_id": patient_id,
                "outer_config": outer_cfg,
                "transform_name": t_name,
                "transform_type": kind,
                "num_orig_windows": int(orig_p.shape[0]),
                "num_aug_windows": int(aug_p.shape[0]),
                "num_total_windows": n_total,
                "tensor_shape_CFT": f"[{c}, {f_dim}, {t_dim}]",
                "C": c,
                "F": f_dim,
                "T": t_dim,
                "freq_min_hz": round(float(freqs_hz.min()), 4),
                "freq_max_hz": round(float(freqs_hz.max()), 4),
                "generation_seconds": round(elapsed_s, 4),
                "ms_per_window": round((elapsed_s / max(n_total, 1)) * 1000.0, 4),
                "uncompressed_kb_per_window": round(kb_per_window, 2),
                "compressed_file_mb": round(file_mb, 3),
                "tensor_file": str(out_path.relative_to(BASE)),
            }
        )
        del orig_w, aug_w, orig_p, aug_p, meta
        gc.collect()
    return records


def main():
    cfg = load_week5_config()
    pair_root = BASE / "06_artifact_pairs"
    out_root = BASE / "07_tf_tensors"
    out_root.mkdir(parents=True, exist_ok=True)

    ps_path = pair_root / "artifact_pair_summary.json"
    if ps_path.exists():
        patients = list(json.loads(ps_path.read_text(encoding="utf-8")).get("patients", cfg["patients"]))
    else:
        patients = list(cfg["patients"])

    active_outer = get_active_outer_configs(cfg)
    all_records = []
    for outer_cfg in active_outer:
        transform_names = get_active_transforms(cfg, outer_cfg)
        for t_name in transform_names:
            t_cfg = cfg["transform_configs"][t_name]
            manifest = [
                {
                    "patient_id": pid,
                    "outer_config": outer_cfg,
                    "transform_name": t_name,
                    "pair_npz_path": pair_root / pid / f"pairs_{outer_cfg}.npz",
                }
                for pid in patients
            ]
            recs = build_tensors(manifest, t_cfg, out_root)
            all_records.extend(recs)
            tot_s = sum(r["generation_seconds"] for r in recs)
            tot_w = sum(r["num_total_windows"] for r in recs)
            print(
                f"Built {outer_cfg:7s} | {t_name:14s} | shape={recs[0]['tensor_shape_CFT']:14s} "
                f"| {tot_w:4d} windows in {tot_s:5.2f}s ({tot_s/max(tot_w, 1)*1000:.2f} ms/win)"
            )

    savecsv(out_root / "tensor_manifest.csv", all_records)

    # Per-patient manifests & summaries
    for pid in patients:
        p_recs = [r for r in all_records if r["patient_id"] == pid]
        savecsv(out_root / pid / "tensor_manifest.csv", p_recs)
        savejson(
            out_root / pid / "patient_tensor_summary.json",
            {
                "patient_id": pid,
                "num_bundles": len(p_recs),
                "total_compressed_mb": round(sum(r["compressed_file_mb"] for r in p_recs), 3),
                "total_generation_seconds": round(sum(r["generation_seconds"] for r in p_recs), 3),
            },
        )

    # Aggregate benchmark by (outer_config, transform_name)
    agg = []
    seen = []
    for r in all_records:
        key = (r["outer_config"], r["transform_name"])
        if key not in seen:
            seen.append(key)
    for outer_cfg, t_name in seen:
        grp = [r for r in all_records if r["outer_config"] == outer_cfg and r["transform_name"] == t_name]
        tot_w = sum(r["num_total_windows"] for r in grp)
        tot_s = sum(r["generation_seconds"] for r in grp)
        tot_mb = sum(r["compressed_file_mb"] for r in grp)
        agg.append(
            {
                "outer_config": outer_cfg,
                "transform_name": t_name,
                "transform_type": grp[0]["transform_type"],
                "tensor_shape_CFT": grp[0]["tensor_shape_CFT"],
                "num_patients": len(grp),
                "total_windows_all_patients": tot_w,
                "total_generation_seconds": round(tot_s, 4),
                "avg_ms_per_window": round((tot_s / max(tot_w, 1)) * 1000.0, 4),
                "uncompressed_kb_per_window": grp[0]["uncompressed_kb_per_window"],
                "total_compressed_mb": round(tot_mb, 3),
            }
        )

    savejson(
        out_root / "benchmark_summary.json",
        {
            "patients": patients,
            "primary_config_only": bool(cfg.get("processing", {}).get("primary_config_only", False)),
            "transform_configs": cfg["transform_configs"],
            "outer_window_configs": cfg["outer_window_configs"],
            "aggregates": agg,
        },
    )
    print(f"Stage 07 completed: {out_root}")


if __name__ == "__main__":
    main()
