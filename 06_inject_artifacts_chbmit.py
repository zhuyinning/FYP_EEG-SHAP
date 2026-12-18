"""Generate controlled EOG-like/EMG-like contamination of Week 3 windows.

Run: .venv/bin/python 06_inject_artifacts_chbmit.py
Defaults: nonictal_candidate/test, 3 artifact types x 5 SNRs, fixed seed. No source changes.
These are synthetic perturbations of filtered scalp nonictal candidates,
not a physiological model of scalp artifact propagation. Masks identify injected
time support, not seizure events or all artifacts already present in the source.
"""
from pathlib import Path
import argparse
import subprocess
import sys
import csv
import hashlib
import json
import os
import platform

BASE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(BASE / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt, stft
from scipy.signal.windows import tukey

TYPES = ('eog', 'emg', 'mixed')


def power(x):
    """Mean square over the entire 2-second window, including inactive samples."""
    return float(np.mean(np.asarray(x, dtype=np.float64) ** 2))


def scale_to_snr(clean, artifact, snr_db):
    if clean.shape != artifact.shape or not np.isfinite(clean).all() or not np.isfinite(artifact).all():
        raise ValueError('Clean and artifact must have equal shapes and finite values')
    px, pa = power(clean), power(artifact)
    if px <= 1e-24 or pa <= 1e-24 or not np.isfinite(snr_db):
        raise ValueError('SNR scaling requires finite SNR and nonzero powers')
    alpha = np.sqrt(px / pa) * 10.0 ** (-float(snr_db) / 20.0)
    return alpha * artifact, float(alpha)


def envelope(rng, n, fs, duration):
    length = int(round(rng.uniform(*duration) * fs))
    length = min(length, n - 2)
    start = int(rng.integers(1, n - length))
    w = np.zeros(n)
    w[start:start + length] = tukey(length, alpha=0.5)
    return w, {'start_sample': start, 'stop_sample_exclusive': start + length,
               'duration_s': length / fs}


def generate_artifacts(rng, n, fs):
    """Smooth finite support; frequency limits describe target energy, not brick walls.

    EOG: random 0.5-2 Hz sinusoidal components under a broad Tukey envelope.
    EMG: Gaussian noise filtered at 30-80 Hz with context before cropping/gating.
    Gating broadens spectra; measured final band fractions are exported.
    """
    if fs / 2 <= 80 or n / fs < 1.9:
        raise ValueError('Requires Nyquist >80 Hz and windows at least 1.9 seconds')
    t = np.arange(n) / fs
    # Reject large DC offsets/leakage after gating, without changing mask support.
    for attempt in range(256):
        we, ep = envelope(rng, n, fs, (1.3, 1.8))
        frequencies = rng.uniform(0.5, 2.0, 3)
        phases = rng.uniform(0, 2 * np.pi, 3)
        amplitudes = rng.uniform(0.5, 1.0, 3)
        eog = we * np.sum(amplitudes[:, None] * np.sin(
            2 * np.pi * frequencies[:, None] * t + phases[:, None]), axis=0)
        if power(eog) > 1e-24 and band_fraction(eog, fs, 0, 4) >= 0.95:
            ep['generation_attempts'] = attempt + 1
            break
    else:
        raise ValueError('Could not generate EOG with >=95% energy at 0<f<4 Hz')
    wm, mp = envelope(rng, n, fs, (0.5, 1.2))
    pad = int(2 * fs)
    noise = rng.normal(size=n + 2 * pad)
    sos = butter(4, (30, 80), btype='bandpass', fs=fs, output='sos')
    emg = wm * sosfiltfilt(sos, noise)[pad:pad + n]
    # Normalize after gating, so mixed components have equal whole-window power.
    eog /= np.sqrt(power(eog))
    emg /= np.sqrt(power(emg))
    ep.update(frequencies_hz=frequencies.tolist(), phases_rad=phases.tolist(),
              relative_amplitudes=amplitudes.tolist())
    return eog, emg, we > 0, wm > 0, {'eog': ep, 'emg': mp}


def band_fraction(x, fs, low, high):
    p = abs(np.fft.rfft(x)) ** 2
    p[1:-1] *= 2  # All supported windows have even length.
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return float(p[(f > low) & (f < high)].sum() / p.sum())


def spectrogram(x, fs):
    # Identical transform for both members of every pair; no independent scaling.
    f, t, z = stft(x, fs=fs, window='hann', nperseg=128, noverlap=96,
                   nfft=128, detrend=False, boundary=None, padded=False,
                   scaling='psd', axis=-1)
    return f, t, abs(z) ** 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def examples(out, clean, polluted, eog_mask, emg_mask, kinds, snrs, ids, fs, f, t, cp, pp):
    for kind in TYPES:
        eligible = np.flatnonzero(kinds == kind)
        k = int(eligible[np.argmin(abs(snrs[eligible]))])
        tx = np.arange(clean.shape[1]) / fs
        fig, axes = plt.subplots(4, 1, figsize=(10, 9), constrained_layout=True)
        axes[0].plot(tx, clean[k], lw=0.8, label='Reference')
        axes[0].plot(tx, polluted[k], lw=0.7, alpha=0.8, label='Polluted')
        axes[0].set(ylabel='Dimensionless', title=f'{ids[k]} | {kind.upper()} | {snrs[k]:g} dB')
        axes[0].legend(loc='upper right')
        axes[1].step(tx, eog_mask[k].astype(int), where='mid', label='EOG support')
        axes[1].step(tx, emg_mask[k].astype(int), where='mid', linestyle='--', label='EMG support')
        axes[1].set(ylabel='Injection mask', ylim=(-0.1, 1.4))
        axes[1].legend(loc='upper right')
        a, b = 10 * np.log10(cp[k] + 1e-12), 10 * np.log10(pp[k] + 1e-12)
        vmax = float(max(a.max(), b.max())); vmin = vmax - 70
        for ax, s, title in zip(axes[2:], (a, b), ('Reference spectrogram', 'Polluted spectrogram')):
            im = ax.pcolormesh(t, f, s, shading='auto', vmin=vmin, vmax=vmax, cmap='viridis')
            ax.set(ylabel='Frequency (Hz)', ylim=(0, 100), title=title)
        fig.colorbar(im, ax=list(axes[2:]), label='10 log10(|STFT|² + 1e-12)')
        for ax in axes:
            ax.set_xlabel('Time (s)')
        fig.savefig(out / f'example_{kind}.png', dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--channel', default='all', help='All channels, or an exact MNE channel name')
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'all'), default='test')
    parser.add_argument('--label', choices=('nonictal_candidate', 'all'), default='nonictal_candidate')
    parser.add_argument('--snr-db', nargs='+', type=float, default=[-10, -5, 0, 5, 10])
    parser.add_argument('--seed', type=int, default=20261129)
    parser.add_argument('--output', type=Path, default=BASE / '06_artifact_dataset')
    args = parser.parse_args()
    require(args.seed >= 0, 'Seed must be nonnegative')
    require(all(np.isfinite(args.snr_db)) and len(set(args.snr_db)) == len(args.snr_db), 'SNRs must be finite and unique')
    require(all(-60 <= s <= 60 for s in args.snr_db), 'Supported SNR range: -60 to 60 dB')
    source = BASE / '05_candidate_dataset/candidate_windows.npz'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source, allow_pickle=False) as d:
        x = d['standardized'].copy(); labels = d['labels'].copy()
        splits = d['splits'].copy(); ids = d['segment_ids'].copy()
        fs = float(d['sampling_rate_hz'])
        channels = d['channels'].copy()
    require(x.ndim == 2 and x.shape[1] == 512 and fs == 256, 'Expected Week 3 512-point, 256 Hz windows')
    require(np.isfinite(x).all() and np.allclose(x.std(axis=1), 1), 'Invalid standardized references')
    selected = np.flatnonzero(((labels == args.label) if args.label != 'all' else np.ones(len(x), bool)) &
                              ((splits == args.split) if args.split != 'all' else np.ones(len(x), bool)))
    if args.channel == 'all':
        out=args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
        summaries=[]
        for channel in sorted(set(channels[selected])):
            destination=out / str(channel)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--channel', str(channel), '--split', args.split, '--label', args.label, '--seed', str(args.seed), '--snr-db', *map(str,args.snr_db), '--output', str(destination)], check=True)
            item=json.loads((destination/'verification_summary.json').read_text())
            summaries.append(dict(channel=str(channel), **item))
            print(f'Completed channel {channel}', flush=True)
        require(bool(summaries), 'No matching channels')
        summary=dict(channels=len(summaries),reference_windows=sum(r['reference_windows'] for r in summaries),paired_instances=sum(r['paired_instances'] for r in summaries),max_snr_error_db=max(r['max_snr_error_db'] for r in summaries),source_unchanged=all(r['source_unchanged'] for r in summaries),per_channel=summaries)
        (out/'verification_summary.json').write_text(json.dumps(summary,indent=2))
        (out/'generation_config.json').write_text(json.dumps(dict(storage='One subfolder per channel; each contains paired_signals.npz, paired_spectrograms.npz, manifest, figures, full configuration',selected_split=args.split,source_sha256=source_hash,channels=[r['channel'] for r in summaries]),indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='per_channel'},indent=2)); return
    selected=selected[channels[selected]==args.channel]
    require(len(selected) > 0, 'No matching windows')
    records, clean, polluted, ae, am, me, mm, achieved = [], [], [], [], [], [], [], []
    for i in selected:
        # Per-source stable seed: selecting another split/order does not alter this window.
        token = hashlib.sha256(f'{args.seed}:{ids[i]}'.encode()).digest()
        local_seed = int.from_bytes(token[:8], 'little')
        rng = np.random.default_rng(local_seed)
        e, m, emask, mmask, parameters = generate_artifacts(rng, x.shape[1], fs)
        fractions = {'eog_fraction_0_to_4_hz': band_fraction(e, fs, 0, 4),
                     'emg_fraction_above_30_hz': band_fraction(m, fs, 30, fs / 2 + 1)}
        for kind in TYPES:
            eraw = e if kind != 'emg' else np.zeros_like(e)
            mraw = m if kind != 'eog' else np.zeros_like(m)
            for s in args.snr_db:
                noise, alpha = scale_to_snr(x[i], eraw + mraw, s)
                y = x[i] + noise
                actual = 10 * np.log10(power(x[i]) / power(y - x[i]))
                clean.append(x[i]); polluted.append(y)
                ae.append(alpha * eraw); am.append(alpha * mraw)
                me.append(emask if kind != 'emg' else np.zeros_like(emask))
                mm.append(mmask if kind != 'eog' else np.zeros_like(mmask))
                achieved.append(actual)
                records.append(dict(pair_id=f'{ids[i]}_{kind}_{s:g}dB', segment_id=str(ids[i]),
                    source_file=str(ids[i]).split('__')[0] + '.edf', source_row_index=int(i), channel=str(channels[i]),
                    label=str(labels[i]), split=str(splits[i]), artifact_type=kind,
                    target_snr_db=float(s), achieved_snr_db=float(actual), alpha=alpha,
                    generator_seed=local_seed, **fractions, parameters_json=json.dumps(parameters)))
    clean, polluted, ae, am = map(np.asarray, (clean, polluted, ae, am))
    me, mm = np.asarray(me), np.asarray(mm)
    snrs = np.array([r['target_snr_db'] for r in records])
    kinds = np.array([r['artifact_type'] for r in records])
    pair_ids = np.array([r['pair_id'] for r in records])
    artifact = ae + am
    require(np.isfinite(polluted).all(), 'Nonfinite output')
    require(np.allclose(polluted - clean, artifact, atol=1e-12), 'Additive identity failed')
    require(np.array_equal(polluted[~(me | mm)], clean[~(me | mm)]), 'Changed values outside masks')
    require(np.max(abs(np.asarray(achieved) - snrs)) < 1e-8, 'SNR verification failed')
    require(len(set(pair_ids)) == len(pair_ids), 'Duplicate pair IDs')
    f, t, cp = spectrogram(clean, fs)
    _, _, pp = spectrogram(polluted, fs)
    require(np.isfinite(cp).all() and np.isfinite(pp).all() and cp.shape == pp.shape, 'Invalid spectrograms')
    out = args.output.resolve()
    require(out != source.parent and out not in (BASE, BASE/'Z', BASE/'S'), 'Use a dedicated output directory')
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'paired_signals.npz', clean=clean, polluted=polluted,
        artifact=artifact, eog_artifact=ae, emg_artifact=am, eog_mask=me, emg_mask=mm,
        artifact_mask=me | mm, pair_ids=pair_ids,
        channels=np.array([r['channel'] for r in records]), segment_ids=np.array([r['segment_id'] for r in records]),
        source_row_indices=np.array([r['source_row_index'] for r in records]),
        labels=np.array([r['label'] for r in records]), splits=np.array([r['split'] for r in records]),
        artifact_types=kinds, target_snr_db=snrs, achieved_snr_db=achieved, sampling_rate_hz=fs)
    np.savez_compressed(out / 'paired_spectrograms.npz', clean_power=cp, polluted_power=pp,
                        frequencies_hz=f, times_s=t, pair_ids=pair_ids)
    with (out / 'pair_manifest.csv').open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    config = dict(channel=args.channel,seed=args.seed, selected_label=args.label, selected_split=args.split,
        snr_db=args.snr_db, source=str(source), source_sha256=source_hash,
        upstream_config=json.loads((source.parent/'preprocessing_config.json').read_text()),
        snr_definition='10log10(mean(clean**2)/mean(injected_artifact**2)), whole window, no mean removal',
        normalization='Use Week 3 standardized references; no post-injection normalization or lowpass',
        mixed='Equal component whole-window RMS before sum; scale measured sum to target SNR',
        mask='Positive support of generating envelope; zeros outside; not seizure annotation or time-frequency mask',
        eog='3 random sinusoids, candidate frequencies U(0.5,2) Hz, Tukey envelope 1.3-1.8 s; rejection sampling until >=95% total energy at 0<f<4 Hz (max 256 attempts)',
        emg='Gaussian noise, 4th-order Butterworth SOS forward/backward 30-80 Hz; 2 s context each side; Tukey envelope 0.5-1.2 s',
        spectral_limit='Smooth finite gating causes out-of-band leakage; fractions measured on final gated components using rectangular-window FFT, excluding DC from EOG band',
        stft=dict(window='hann', nperseg=128, noverlap=96, nfft=128, detrend=False,
                  boundary=None, padded=False, scaling='psd', stored='abs(STFT)**2; no one-sided power doubling',
                  frequency_spacing_hz=2, hop_seconds=0.125),
        limitations=['Basic-screened references, not certified artifact-free',
            'CHB-MIT scalp nonictal candidates with synthetic EOG-like/EMG-like perturbations',
            '40 Hz reference lowpass makes high-frequency contamination easier to separate',
            '2-second windows limit slow-wave frequency resolution',
            'Within-record temporal split with gaps; one subject; no record or subject independence claim'],
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__))
    summary = dict(reference_windows=len(selected), paired_instances=len(records), signal_shape=list(clean.shape),
        spectrogram_shape=list(cp.shape), max_snr_error_db=float(np.max(abs(np.asarray(achieved)-snrs))),
        additive_identity_passed=True, outside_mask_unchanged=True,
        minimum_eog_fraction_0_to_4_hz=min(r['eog_fraction_0_to_4_hz'] for r in records),
        minimum_emg_fraction_above_30_hz=min(r['emg_fraction_above_30_hz'] for r in records),
        source_unchanged=hashlib.sha256(source.read_bytes()).hexdigest() == source_hash)
    require(summary['source_unchanged'], 'Input changed during processing')
    (out/'generation_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (out/'verification_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    examples(out, clean, polluted, me, mm, kinds, snrs, pair_ids, fs, f, t, cp, pp)
    print(json.dumps(summary, indent=2))
    print(f'Output: {out}')


if __name__ == '__main__':
    main()
