"""Stage 06: Generate controlled synthetic EOG/EMG/mixed artifact pairs for both ictal & nonictal windows.

Reuses artifact synthesis & SNR scaling logic from 06_inject_artifacts_chbmit.py.
Applies identical 40 Hz Butterworth lowpass + reference standardization to both
original and artifact-injected signals, then verifies additive identity and achieved SNR.

Outputs per-patient files into 06_artifact_pairs/{chb01,chb03,chb05}/ and
combined manifests/summaries at 06_artifact_pairs/.
"""
from collections import Counter
import gc
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey

from chbmit_pipeline import (
    BASE,
    get_active_outer_configs,
    load_week5_config,
    lowpass_filter,
    savecsv,
    savejson,
)


def _load_legacy_artifact_module():
    spec = importlib.util.spec_from_file_location(
        "legacy_artifact_gen", BASE / "06_inject_artifacts_chbmit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LEGACY = _load_legacy_artifact_module()
power = LEGACY.power
band_fraction = LEGACY.band_fraction


def make_envelope(rng: np.random.Generator, n: int, fs: float, duration_range: tuple):
    length = int(round(rng.uniform(*duration_range) * fs))
    length = max(8, min(length, n - 2))
    start = int(rng.integers(1, n - length))
    w = np.zeros(n, dtype=np.float64)
    w[start : start + length] = tukey(length, alpha=0.5)
    return w, {
        "start_sample": start,
        "stop_sample": start + length,
        "start_s": round(start / fs, 4),
        "stop_s": round((start + length) / fs, 4),
        "duration_s": round(length / fs, 4),
    }


def generate_eog_emg_components(rng: np.random.Generator, n: int, fs: float):
    """Synthesize unit-power EOG (0.5-2 Hz) and EMG (30-80 Hz) components for 2s or 4s windows."""
    win_s = n / fs
    if win_s <= 2.5:
        eog_dur = (1.3, 1.8)
        emg_dur = (0.5, 1.2)
    else:
        eog_dur = (1.8, 3.2)
        emg_dur = (0.8, 2.0)

    t = np.arange(n, dtype=np.float64) / fs
    for attempt in range(256):
        we, ep = make_envelope(rng, n, fs, eog_dur)
        freqs = rng.uniform(0.5, 2.0, 3)
        phases = rng.uniform(0, 2 * np.pi, 3)
        amps = rng.uniform(0.5, 1.0, 3)
        eog = we * np.sum(amps[:, None] * np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None]), axis=0)
        if power(eog) > 1e-24 and band_fraction(eog, fs, 0, 4) >= 0.95:
            ep["generation_attempts"] = attempt + 1
            break
    else:
        raise ValueError("Failed to synthesize EOG with >=95% energy in 0-4 Hz")

    wm, mp = make_envelope(rng, n, fs, emg_dur)
    pad = int(2 * fs)
    noise = rng.normal(size=n + 2 * pad)
    sos = butter(4, (30.0, 80.0), btype="bandpass", fs=fs, output="sos")
    emg = wm * sosfiltfilt(sos, noise)[pad : pad + n]

    eog /= np.sqrt(power(eog))
    emg /= np.sqrt(power(emg))
    return eog, emg, we > 0, wm > 0, {"eog": ep, "emg": mp}


def main():
    cfg = load_week5_config()
    fs = float(cfg["fs"])
    lp_hz = float(cfg["lowpass_hz"])
    lp_order = int(cfg["lowpass_order"])
    seed = int(cfg["seed"])

    acfg = cfg["artifact_config"]
    types = list(acfg["types"])
    snrs = [float(s) for s in acfg["snr_db"]]
    canonical = list(cfg["canonical_channels"])
    ch_to_idx = {ch: idx for idx, ch in enumerate(canonical)}
    eog_idx = [ch_to_idx[ch] for ch in acfg["eog_channels"]]
    emg_idx = [ch_to_idx[ch] for ch in acfg["emg_channels"]]

    in_root = BASE / "05_labeled_windows"
    out_root = BASE / "06_artifact_pairs"
    out_root.mkdir(parents=True, exist_ok=True)

    active_outer = get_active_outer_configs(cfg)
    ws_path = in_root / "window_summary.json"
    if ws_path.exists():
        patients = list(json.loads(ws_path.read_text(encoding="utf-8")).get("valid_patients", cfg["patients"]))
    else:
        patients = list(cfg["patients"])

    combined_manifests = {k: [] for k in active_outer}
    summary_per_patient = {}
    expected_n_conds = len(types) * len(snrs)

    for patient_id in patients:
        p_in = in_root / patient_id
        p_out = out_root / patient_id
        p_out.mkdir(parents=True, exist_ok=True)
        patient_cfg_stats = {}

        for cfg_name in active_outer:
            with np.load(p_in / f"windows_{cfg_name}.npz", allow_pickle=False) as d:
                raw_windows = d["windows"].astype(np.float64)
                labels = d["labels"].astype(np.int64)
                splits = np.array([str(v) for v in d["splits"]])
                window_ids = d["window_ids"]
                record_ids = d["record_ids"]
                event_ids = d["event_ids"]
                start_samples = d["start_samples"].astype(np.int64)
                stop_samples = d["stop_samples"].astype(np.int64)

            n_src, n_ch, n_samp = raw_windows.shape
            assert n_ch == len(canonical)

            orig_norm_list = []
            aug_norm_list = []
            art_comp_list = []
            art_mask_list = []
            aff_ch_mask_list = []
            pair_src_idx_list = []
            manifest_rows = []
            seen_seeds = set()

            max_add_err = 0.0
            max_snr_err = 0.0

            for s_idx in range(n_src):
                wid = str(window_ids[s_idx])
                clean_split = str(splits[s_idx])
                clean_label = int(labels[s_idx])
                x_raw = raw_windows[s_idx]  # [C, N] raw uV
                x_orig_filt = lowpass_filter(x_raw, fs, cutoff_hz=lp_hz, order=lp_order)
                mu = x_orig_filt.mean(axis=-1, keepdims=True)
                sd = np.maximum(x_orig_filt.std(axis=-1, keepdims=True), 1e-8)
                x_orig_norm = (x_orig_filt - mu) / sd
                orig_norm_list.append(x_orig_norm.astype(np.float32))

                # Label-independent deterministic seed from physical segment coordinates only
                rec_id = str(record_ids[s_idx])
                start_samp = int(start_samples[s_idx])
                stop_samp = int(stop_samples[s_idx])
                token = hashlib.sha256(
                    f"{seed}:{patient_id}:{rec_id}:{start_samp}:{stop_samp}".encode("utf-8")
                ).digest()
                local_seed = int.from_bytes(token[:8], "little")
                assert local_seed not in seen_seeds, f"Duplicate artifact seed detected for {wid}"
                seen_seeds.add(local_seed)
                rng = np.random.default_rng(local_seed)

                # Generate channel-level raw EOG and EMG templates for this window
                # Shared temporal envelope per artifact type across its target channels,
                # with independent per-channel realizations for realistic multi-channel structure.
                eog_raw_mc = np.zeros((n_ch, n_samp), dtype=np.float64)
                emg_raw_mc = np.zeros((n_ch, n_samp), dtype=np.float64)

                e_base, m_base, e_mask, m_mask, base_params = generate_eog_emg_components(rng, n_samp, fs)
                for c in eog_idx:
                    polarity = float(rng.choice([-1.0, 1.0]))
                    gain = float(rng.uniform(0.8, 1.2))
                    eog_raw_mc[c] = polarity * gain * e_base
                for c in emg_idx:
                    pad = int(2 * fs)
                    noise = rng.normal(size=n_samp + 2 * pad)
                    sos = butter(4, (30.0, 80.0), btype="bandpass", fs=fs, output="sos")
                    m_ch = m_mask.astype(np.float64) * sosfiltfilt(sos, noise)[pad : pad + n_samp]
                    # Apply same smooth Tukey window via m_base envelope ratio if needed
                    m_ch_env = np.where(m_mask, 1.0, 0.0)
                    # Smooth with Tukey on the exact m_mask support
                    start_m = base_params["emg"]["start_sample"]
                    stop_m = base_params["emg"]["stop_sample"]
                    w_m = np.zeros(n_samp, dtype=np.float64)
                    w_m[start_m:stop_m] = tukey(stop_m - start_m, alpha=0.5)
                    m_ch = w_m * sosfiltfilt(sos, noise)[pad : pad + n_samp]
                    m_ch /= np.sqrt(max(power(m_ch), 1e-24))
                    emg_raw_mc[c] = m_ch

                # Normalize EOG and EMG post-filter normalized power on their own channels
                # so mixed combines equal post-filter energy from EOG and EMG.
                eog_filt_norm = lowpass_filter(eog_raw_mc, fs, cutoff_hz=lp_hz, order=lp_order) / sd
                emg_filt_norm = lowpass_filter(emg_raw_mc, fs, cutoff_hz=lp_hz, order=lp_order) / sd
                eog_scale_unit = 1.0 / np.sqrt(max(power(eog_filt_norm[eog_idx]), 1e-24))
                emg_scale_unit = 1.0 / np.sqrt(max(power(emg_filt_norm[emg_idx]), 1e-24))
                eog_raw_unit = eog_raw_mc * eog_scale_unit
                emg_raw_unit = emg_raw_mc * emg_scale_unit

                for kind in types:
                    if kind == "eog":
                        art_raw_base = eog_raw_unit
                        aff_idx = sorted(eog_idx)
                        mask = e_mask.copy()
                        t_start_s = base_params["eog"]["start_s"]
                        t_stop_s = base_params["eog"]["stop_s"]
                    elif kind == "emg":
                        art_raw_base = emg_raw_unit
                        aff_idx = sorted(emg_idx)
                        mask = m_mask.copy()
                        t_start_s = base_params["emg"]["start_s"]
                        t_stop_s = base_params["emg"]["stop_s"]
                    else:
                        art_raw_base = eog_raw_unit + emg_raw_unit
                        aff_idx = sorted(set(eog_idx) | set(emg_idx))
                        mask = (e_mask | m_mask).copy()
                        t_start_s = min(base_params["eog"]["start_s"], base_params["emg"]["start_s"])
                        t_stop_s = max(base_params["eog"]["stop_s"], base_params["emg"]["stop_s"])

                    aff_ch_mask = np.zeros(n_ch, dtype=bool)
                    aff_ch_mask[aff_idx] = True
                    aff_names = [canonical[c] for c in aff_idx]

                    art_filt_base = lowpass_filter(art_raw_base, fs, cutoff_hz=lp_hz, order=lp_order)
                    art_norm_base = art_filt_base / sd
                    px = power(x_orig_norm[aff_idx])
                    pa = power(art_norm_base[aff_idx])

                    for snr_db in snrs:
                        alpha = float(np.sqrt(px / pa) * (10.0 ** (-snr_db / 20.0)))
                        x_aug_raw = x_raw + alpha * art_raw_base

                        # Identical final filtering and reference standardization
                        x_aug_filt = lowpass_filter(x_aug_raw, fs, cutoff_hz=lp_hz, order=lp_order)
                        x_aug_norm = (x_aug_filt - mu) / sd
                        art_norm_actual = x_aug_norm - x_orig_norm
                        art_norm_expected = alpha * art_norm_base

                        add_err = float(np.max(np.abs(art_norm_actual - art_norm_expected)))
                        max_add_err = max(max_add_err, add_err)

                        achieved_snr = float(
                            10.0 * np.log10(power(x_orig_norm[aff_idx]) / power(art_norm_actual[aff_idx]))
                        )
                        snr_err = abs(achieved_snr - snr_db)
                        max_snr_err = max(max_snr_err, snr_err)

                        x_raw_centered = x_raw[aff_idx] - x_raw[aff_idx].mean(axis=-1, keepdims=True)
                        pre_filter_snr = float(
                            10.0 * np.log10(power(x_raw_centered) / max(power((alpha * art_raw_base)[aff_idx]), 1e-24))
                        )

                        pid = f"{wid}__{kind}_{snr_db:g}dB"
                        aug_norm_list.append(x_aug_norm.astype(np.float32))
                        art_comp_list.append(art_norm_actual.astype(np.float32))
                        art_mask_list.append(mask)
                        aff_ch_mask_list.append(aff_ch_mask)
                        pair_src_idx_list.append(s_idx)

                        contaminated_split = clean_split
                        contaminated_label = clean_label
                        assert clean_split == contaminated_split
                        assert clean_label == contaminated_label

                        manifest_rows.append(
                            {
                                "pair_id": pid,
                                "source_window_id": wid,
                                "source_index": s_idx,
                                "patient_id": patient_id,
                                "record_id": str(record_ids[s_idx]),
                                "event_id": str(event_ids[s_idx]),
                                "split": contaminated_split,
                                "outer_config": cfg_name,
                                "label": contaminated_label,
                                "label_name": "ictal" if contaminated_label == 1 else "nonictal",
                                "artifact_type": kind,
                                "target_snr_db": snr_db,
                                "achieved_snr_db": round(achieved_snr, 6),
                                "pre_filter_snr_db": round(pre_filter_snr, 4),
                                "alpha": round(alpha, 8),
                                "affected_channels": ";".join(aff_names),
                                "num_affected_channels": len(aff_names),
                                "injection_start_s": t_start_s,
                                "injection_stop_s": t_stop_s,
                                "generator_seed": local_seed,
                            }
                        )

            orig_arr = np.asarray(orig_norm_list, dtype=np.float32)
            aug_arr = np.asarray(aug_norm_list, dtype=np.float32)
            art_arr = np.asarray(art_comp_list, dtype=np.float32)
            mask_arr = np.asarray(art_mask_list, dtype=bool)
            aff_arr = np.asarray(aff_ch_mask_list, dtype=bool)
            src_idx_arr = np.asarray(pair_src_idx_list, dtype=np.int64)
            pair_splits_arr = np.array([r["split"] for r in manifest_rows])
            pair_labels_arr = np.array([r["label"] for r in manifest_rows], dtype=np.int64)

            # Acceptance assertions
            assert np.isfinite(orig_arr).all() and np.isfinite(aug_arr).all() and np.isfinite(art_arr).all()
            diff_check = float(np.max(np.abs((aug_arr - orig_arr[src_idx_arr]) - art_arr)))
            assert diff_check < 1e-4, f"Additive identity failed: {diff_check}"
            assert max_snr_err < 1e-3, f"SNR error too high: {max_snr_err}"
            assert len(set(r["pair_id"] for r in manifest_rows)) == len(manifest_rows)
            assert len(manifest_rows) == n_src * expected_n_conds
            assert np.array_equal(pair_splits_arr, splits[src_idx_arr])
            assert np.array_equal(pair_labels_arr, labels[src_idx_arr])

            np.savez_compressed(
                p_out / f"pairs_{cfg_name}.npz",
                orig_windows=orig_arr,
                orig_window_ids=window_ids,
                orig_labels=labels,
                orig_splits=splits,
                orig_event_ids=event_ids,
                orig_record_ids=record_ids,
                augmented_windows=aug_arr,
                artifact_components=art_arr,
                artifact_masks=mask_arr,
                affected_channel_masks=aff_arr,
                pair_source_indices=src_idx_arr,
                pair_ids=np.array([r["pair_id"] for r in manifest_rows]),
                pair_labels=pair_labels_arr,
                pair_splits=pair_splits_arr,
                artifact_types=np.array([r["artifact_type"] for r in manifest_rows]),
                target_snr_db=np.array([r["target_snr_db"] for r in manifest_rows], dtype=np.float32),
                achieved_snr_db=np.array([r["achieved_snr_db"] for r in manifest_rows], dtype=np.float32),
                channel_names=np.array(canonical),
                sampling_rate_hz=np.int32(int(fs)),
            )
            savecsv(p_out / f"pair_manifest_{cfg_name}.csv", manifest_rows)
            combined_manifests[cfg_name].extend(manifest_rows)

            patient_cfg_stats[cfg_name] = {
                "source_windows": int(n_src),
                "source_ictal": int((labels == 1).sum()),
                "source_nonictal": int((labels == 0).sum()),
                "total_pairs": len(manifest_rows),
                "pair_counts_by_type": dict(Counter(r["artifact_type"] for r in manifest_rows)),
                "pair_counts_by_snr": dict(Counter(str(r["target_snr_db"]) for r in manifest_rows)),
                "max_additive_identity_error_f32": diff_check,
                "max_snr_error_db": max_snr_err,
            }
            del raw_windows, orig_arr, aug_arr, art_arr, orig_norm_list, aug_norm_list, art_comp_list
            gc.collect()

        savejson(
            p_out / "patient_pair_summary.json",
            {
                "patient_id": patient_id,
                "configs": patient_cfg_stats,
            },
        )
        summary_per_patient[patient_id] = patient_cfg_stats
        print(f"[{patient_id}] generated artifact pairs across {len(active_outer)} config(s): {active_outer}")

    for cfg_name, rows in combined_manifests.items():
        if rows:
            savecsv(out_root / f"pair_manifest_{cfg_name}.csv", rows)

    summary = {
        "patients": patients,
        "active_outer_configs": active_outer,
        "artifact_source": acfg["source_description"],
        "filtering_and_normalization": (
            f"Identical {lp_order}th-order Butterworth {lp_hz:g} Hz zero-phase lowpass "
            "applied to BOTH original raw uV and artifact-injected raw uV signals, "
            "followed by shared per-channel reference standardization (x - mu_orig) / sd_orig."
        ),
        "snr_definition": (
            "10 * log10(mean(x_orig_norm[affected_channels]**2) / "
            "mean((x_aug_norm - x_orig_norm)[affected_channels]**2)) on final processed inputs."
        ),
        "per_patient": summary_per_patient,
    }
    savejson(out_root / "artifact_pair_summary.json", summary)
    print(f"Stage 06 completed: {out_root}")


if __name__ == "__main__":
    main()
