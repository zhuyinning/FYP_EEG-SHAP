"""Stage 11 (Week 6): Model architecture blueprint, within-subject split audit,
and real-batch forward/backward-pass verification.

Implements:
  1. Layer-by-layer architecture trace (eval + no_grad) for STFT [16, 21, 21, 13] and CWT [16, 21, 32, 64]
  2. Real CWT training batch forward pass + backward pass & gradient finiteness check (model.train())
  3. Paired-mode (x_original, x_augmented) forward checks (eval + no_grad) on Training split only
  4. Per-patient within-subject split disjointness audit against Stage 11b split_manifest.csv

Outputs saved to 10_week6_model_blueprint/.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import torch.nn as nn

from chbmit_pipeline import (
    BASE,
    get_valid_patients_from_split,
    load_split_audit,
    load_split_manifest,
    plt,
    readcsv,
    savecsv,
    savejson,
)


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DS_MOD = _load_module("stage08_dataset", "08_spectrogram_dataset.py")
CNN_MOD = _load_module("stage10_cnn", "10_cnn_model.py")

create_dataloader = DS_MOD.create_dataloader
build_model = CNN_MOD.build_model
count_parameters = CNN_MOD.count_parameters
load_week6_config = CNN_MOD.load_week6_config
trace_architecture = CNN_MOD.trace_architecture


def summarize_dataset_counts(tensor_root, outer_cfg, transform, patients, window_ids=None):
    clean, _ = create_dataloader(
        tensor_root, outer_cfg, transform, patients, mode="clean", window_ids=window_ids
    )
    contaminated, _ = create_dataloader(
        tensor_root, outer_cfg, transform, patients, mode="contaminated", window_ids=window_ids
    )
    sources = {e[4]: (e[8], e[3], e[9]) for e in clean._index}
    assert len(sources) == len(clean)
    assert {e[4] for e in contaminated._index} == set(sources)
    assert all(sources[e[4]] == (e[8], e[3], e[9]) for e in contaminated._index)
    assert len({e[5] for e in contaminated._index}) == len(contaminated)
    patients_seen = sorted({patient for patient, _, _ in sources.values()})
    ictal = sum(label for _, label, _ in sources.values())
    return {
        "actual_patients": patients_seen,
        "num_patients": len(patients_seen),
        "num_original_windows": len(clean),
        "num_original_ictal": ictal,
        "num_original_nonictal": len(clean) - ictal,
        "num_augmented_samples": len(contaminated),
    }, set(sources)


def audit_within_subject_splits(cfg: dict, tensor_root: Path, split_rows: list, patients: list) -> dict:
    """Check that train/validation/test splits are disjoint per patient and match tensors."""
    outer_cfg = cfg["input"]["primary_outer_config"]
    t_name = cfg["input"]["cwt_compatibility_transform"]
    reports = []
    for pid in patients:
        p_rows = [r for r in split_rows if r["patient_id"] == pid]
        by_split = {
            sp: {r["window_id"] for r in p_rows if r["split"] == sp}
            for sp in ("train", "validation", "test")
        }
        assert by_split["train"].isdisjoint(by_split["validation"])
        assert by_split["train"].isdisjoint(by_split["test"])
        assert by_split["validation"].isdisjoint(by_split["test"])
        split_counts = {}
        for sp, wids in by_split.items():
            counts, seen = summarize_dataset_counts(tensor_root, outer_cfg, t_name, [pid], window_ids=wids)
            assert seen == wids
            split_counts[sp] = counts
        reports.append(
            {
                "patient_id": pid,
                "splits": split_counts,
                "zero_window_overlap": True,
            }
        )
    return {"within_subject": reports}


def plot_architecture_blueprint(out_path: Path, stft_rows: list, cwt_rows: list, total_params: int):
    """Draw a clean horizontal blueprint diagram of SpectrogramCNN2D showing STFT & CWT shapes."""
    fig, ax = plt.subplots(figsize=(13.5, 4.4), constrained_layout=True)
    ax.axis("off")

    activation = "BN + ReLU" if any("BatchNorm2d" in r["stage"] for r in stft_rows) else "ReLU"
    stages = [
        ("Input\nSpectrogram", "STFT: [B, 21, 21, 13]\nCWT:  [B, 21, 32, 64]", "#eaf2f8", "#2e86c1"),
        (f"Conv Block 1\n3×3 (21→16)\n{activation}\nMaxPool 2×2", "STFT: [B, 16, 10, 6]\nCWT:  [B, 16, 16, 32]", "#e8f8f5", "#17a589"),
        (f"Conv Block 2\n3×3 (16→32)\n{activation}\nMaxPool 2×2", "STFT: [B, 32, 5, 3]\nCWT:  [B, 32, 8, 16]", "#e8f8f5", "#17a589"),
        (f"Conv Block 3\n3×3 (32→64)\n{activation}\n(No Pool)", "STFT: [B, 64, 5, 3]\nCWT:  [B, 64, 8, 16]", "#fef9e7", "#d4ac0d"),
        ("Global Avg Pool\nAdaptiveAvg(1×1)\n+ Flatten", "Unified:\n[B, 64]", "#f4ecf7", "#8e44ad"),
        ("Classifier Head\nDropout (0.3)\nLinear (64→2)", "Logits:\n[B, 2]\n(0=nonictal, 1=ictal)", "#fdedec", "#c0392b"),
    ]

    n = len(stages)
    box_w = 0.138
    gap = 0.026
    start_x = 0.02
    y_bot, box_h = 0.24, 0.56

    for i, (title, shape_txt, fc, ec) in enumerate(stages):
        x = start_x + i * (box_w + gap)
        rect = plt.Rectangle((x, y_bot), box_w, box_h, facecolor=fc, edgecolor=ec, lw=2.0, zorder=2)
        ax.add_patch(rect)
        ax.text(
            x + box_w / 2,
            y_bot + box_h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#1b2631",
            zorder=3,
        )
        ax.text(
            x + box_w / 2,
            y_bot + box_h * 0.22,
            shape_txt,
            ha="center",
            va="center",
            fontsize=7.8,
            family="monospace",
            color="#2c3e50",
            zorder=3,
        )
        if i < n - 1:
            ax.annotate(
                "",
                xy=(x + box_w + gap - 0.003, y_bot + box_h / 2),
                xytext=(x + box_w + 0.003, y_bot + box_h / 2),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#566573"),
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Week 6 Architecture Blueprint: SpectrogramCNN2D (Total Trainable Params = {total_params:,} | Loss: CrossEntropyLoss | AdamW lr=1e-3, wd=1e-4)",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def check_training_batch(cfg: dict, tensor_root: Path, patient_id: str, train_wids: set, mode: str) -> dict:
    """Use a fresh model per patient so BatchNorm statistics never carry over."""
    torch.manual_seed(int(cfg["seed"]))
    model = build_model(cfg)
    outer_cfg = cfg["input"]["primary_outer_config"]
    cwt_name = cfg["input"]["cwt_compatibility_transform"]
    hcfg = cfg["hyperparameters_initial"]
    bsz = int(hcfg["batch_size"])

    _, dl_train_cwt = create_dataloader(
        tensor_root=tensor_root,
        outer_config=outer_cfg,
        transform_name=cwt_name,
        patients=[patient_id],
        mode=mode,
        batch_size=bsz,
        shuffle=True,
        window_ids=train_wids,
    )
    batch_cwt = next(iter(dl_train_cwt))
    x_cwt = batch_cwt["x"]
    y_cwt = batch_cwt["y"]
    actual_bsz = int(x_cwt.shape[0])
    actual_batch_patients = sorted(set(batch_cwt["patient_id"]))

    assert list(x_cwt.shape) == [actual_bsz, 21, 32, 64], f"Unexpected CWT shape: {list(x_cwt.shape)}"
    assert list(y_cwt.shape) == [actual_bsz] and y_cwt.dtype == torch.int64
    assert actual_batch_patients == [patient_id]
    assert set(batch_cwt["window_id"]) <= train_wids

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hcfg["learning_rate"]),
        weight_decay=float(hcfg["weight_decay"]),
    )

    model.train()
    optimizer.zero_grad()
    logits_cwt = model(x_cwt)
    loss_cwt = criterion(logits_cwt, y_cwt)

    assert list(logits_cwt.shape) == [actual_bsz, 2], f"Unexpected logits shape: {list(logits_cwt.shape)}"
    assert torch.isfinite(logits_cwt).all(), "Non-finite CWT logits"
    assert torch.isfinite(loss_cwt), "Non-finite CWT loss"

    loss_cwt.backward()
    grad_checked_tensors = 0
    max_grad_norm = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
            grad_checked_tensors += 1
            max_grad_norm = max(max_grad_norm, float(param.grad.norm().item()))
    optimizer.zero_grad()

    model.eval()
    _, dl_train_paired = create_dataloader(
        tensor_root=tensor_root,
        outer_config=outer_cfg,
        transform_name=cwt_name,
        patients=[patient_id],
        mode="paired",
        batch_size=bsz,
        shuffle=False,
        window_ids=train_wids,
    )
    batch_paired = next(iter(dl_train_paired))
    assert set(batch_paired["window_id"]) <= train_wids
    with torch.no_grad():
        logits_orig = model(batch_paired["x_original"])
        logits_aug = model(batch_paired["x_augmented"])
        assert torch.isfinite(logits_orig).all() and torch.isfinite(logits_aug).all()

    return {
        "cwt_train_forward_and_backward_check": {
            "mode": "model.train() with loss.backward() (no optimizer.step)",
            "outer_config": outer_cfg,
            "transform": cwt_name,
            "patient_id": patient_id,
            "input_shape": list(x_cwt.shape),
            "label_shape": list(y_cwt.shape),
            "label_dtype": str(y_cwt.dtype),
            "output_logits_shape": list(logits_cwt.shape),
            "logits_finite": True,
            "untrained_cross_entropy_loss": round(float(loss_cwt.item()), 6),
            "backward_gradient_finiteness_check": {
                "status": "PASS",
                "checked_parameter_tensors": grad_checked_tensors,
                "all_grads_non_none_and_finite": True,
                "max_param_grad_l2_norm": round(max_grad_norm, 6),
            },
        },
        "paired_mode_forward_check": {
            "mode": "model.eval() + torch.no_grad()",
            "transform": cwt_name,
            "x_original_shape": list(batch_paired["x_original"].shape),
            "x_augmented_shape": list(batch_paired["x_augmented"].shape),
            "logits_original_shape": list(logits_orig.shape),
            "logits_augmented_shape": list(logits_aug.shape),
            "both_finite": True,
        },
    }


def main():
    cfg = load_week6_config()
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    tensor_root = BASE / "07_tf_tensors"
    out_root = BASE / "10_week6_model_blueprint"
    out_root.mkdir(parents=True, exist_ok=True)

    split_rows = load_split_manifest()
    split_audit_11b = load_split_audit()
    patients = get_valid_patients_from_split(split_audit_11b)
    bsz = int(cfg["hyperparameters_initial"]["batch_size"])

    model = build_model(cfg)
    pcounts = count_parameters(model)
    use_bn = cfg["architecture"]["use_batchnorm"]
    expected = 26418 if use_bn else 26194
    assert pcounts["trainable_params"] == expected, f"Expected {expected:,} parameters, got {pcounts}"

    stft_trace = trace_architecture(model, (bsz, 21, 21, 13))
    cwt_trace = trace_architecture(model, (bsz, 21, 32, 64))
    savecsv(out_root / "architecture_table_stft.csv", stft_trace)
    savecsv(out_root / "architecture_table_cwt.csv", cwt_trace)
    plot_architecture_blueprint(
        out_root / "architecture_blueprint.png", stft_trace, cwt_trace, pcounts["trainable_params"]
    )

    split_audit = audit_within_subject_splits(cfg, tensor_root, split_rows, patients)
    checks = []
    for pid in patients:
        train_wids = {r["window_id"] for r in split_rows if r["patient_id"] == pid and r["split"] == "train"}
        checks.append({
            "patient_id": pid,
            "n_train_source_windows": len(train_wids),
            "conditions": {
                mode: check_training_batch(cfg, tensor_root, pid, train_wids, mode)
                for mode in ("clean", "contaminated")
            },
        })

    savejson(out_root / "splitting_audit.json", split_audit)
    savejson(out_root / "hyperparameters_table.json", cfg["hyperparameters_initial"])
    verification_log = {
        "purpose": "Pre-training sanity checks on within-subject training batches only.",
        "seed": seed,
        "model_name": cfg["architecture"]["name"],
        "use_batchnorm": use_bn,
        "parameter_counts": pcounts,
        "strategy": "within_subject",
        "valid_patients": patients,
        "patients": checks,
        "overall_status": "PASS",
    }
    savejson(out_root / "week6_verification_log.json", verification_log)

    print(json.dumps(verification_log, indent=2, ensure_ascii=False))
    print(f"Stage 11 completed: {out_root}")


if __name__ == "__main__":
    main()
