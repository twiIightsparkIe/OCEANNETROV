from pathlib import Path
from datetime import datetime
import hashlib
import json
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.perf_counter()
ROOT = Path("runs")

PATHS = {
    "classifier": ROOT / "coral_v3_classifiers",
    "fusion": ROOT / "coral_v3_fusion_optimization",
    "operating": ROOT / "coral_v3_operating_threshold",
    "latency": ROOT / "coral_v3_latency_benchmark",
    "enhancement": ROOT / "coral_v3d_inference_full",
    "cache": ROOT / "coral_v3_development_cache",
}

OUT = ROOT / "coral_v3_ablation"

if OUT.exists():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUT = ROOT / f"coral_v3_ablation_{stamp}"


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


source_hashes = {}


def register(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    source_hashes[str(path)] = sha256(path)
    return path


def read_csv(group, filename, expected=None):
    path = register(PATHS[group] / filename)
    df = pd.read_csv(path)

    if expected is not None:
        assert len(df) == expected, (
            f"{filename}: expected {expected}, got {len(df)}"
        )

    print(f"PASS: {filename} | rows={len(df)}")
    return df


def read_json(group, filename):
    path = register(PATHS[group] / filename)
    data = json.loads(path.read_text())

    assert data.get("pilot", False) is False

    if "completed" in data:
        assert data["completed"] is True

    for key in (
        "historical_test_loaded",
        "external_lini_loaded",
        "rov_footage_loaded",
    ):
        assert data.get(key, False) is False

    print(f"PASS: {filename}")
    return data


def one(df, **conditions):
    mask = pd.Series(True, index=df.index)

    for column, value in conditions.items():
        if isinstance(value, (float, int)):
            mask &= np.isclose(
                pd.to_numeric(df[column]),
                value,
            )
        else:
            mask &= df[column].astype(str) == str(value)

    result = df.loc[mask]

    assert len(result) == 1, (
        f"Expected one row for {conditions}, "
        f"found {len(result)}"
    )

    return result.iloc[0]


def check_detection_metrics(df):
    tp = df["TP"].to_numpy(float)
    fp = df["FP"].to_numpy(float)
    fn = df["FN"].to_numpy(float)

    assert np.all(tp + fn == 779)

    expected = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp),
        where=(2 * tp + fp + fn) > 0,
    )

    assert np.allclose(
        expected,
        df["micro_f1"],
        atol=1e-5,
    )


def save(df, filename):
    df.to_csv(OUT / filename, index=False)


def plot_bar(df, labels, metrics, title, filename):
    x = np.arange(len(df))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, metric in enumerate(metrics):
        values = df[metric].to_numpy(float) * 100
        offset = (i - (len(metrics) - 1) / 2) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=metric,
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            padding=2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=220)
    plt.close(fig)


print("=" * 75)
print("OCEAN-NET — CORAL COMPONENT ABLATION")
print("=" * 75)

# -------------------------------------------------
# 1. LOAD AND VERIFY EXPERIMENTAL ARTIFACTS
# -------------------------------------------------

classifier_receipt = read_json(
    "classifier", "completion_receipt.json"
)

fusion_receipt = read_json(
    "fusion", "optimization_summary.json"
)

operating_receipt = read_json(
    "operating", "optimization_summary.json"
)

latency_receipt = read_json(
    "latency", "benchmark_receipt.json"
)

enhancement_receipt = read_json(
    "enhancement", "evaluation_receipt.json"
)

cache_receipt = read_json(
    "cache", "cache_receipt.json"
)

assert cache_receipt["images"] == 54
assert cache_receipt["ground_truth_boxes"] == 779

for receipt in (
    fusion_receipt,
    operating_receipt,
    latency_receipt,
    enhancement_receipt,
):
    assert receipt["images"] == 54
    assert receipt["cache_sha256"] == cache_receipt["cache_sha256"]

cache_path = register(
    PATHS["cache"] / "predictions.jsonl"
)

assert sha256(cache_path) == cache_receipt["cache_sha256"]

classifier = read_csv(
    "classifier", "experiment_comparison.csv", 2
)

fusion = read_csv(
    "fusion", "all_configurations.csv", 71
)

operating = read_csv(
    "operating", "all_operating_points.csv", 1349
)

best_operating = read_csv(
    "operating", "best_per_configuration.csv", 71
)

latency = read_csv(
    "latency", "configuration_summary.csv", 8
)

enhancement = read_csv(
    "enhancement", "configuration_summary.csv", 12
)

per_image = read_csv(
    "enhancement", "per_image_results.csv", 648
)

per_class = read_csv(
    "enhancement", "per_class_summary.csv", 84
)

fusion_per_image = read_csv(
    "fusion", "per_image_metrics.csv", 3834
)

for df in (fusion, operating, enhancement):
    check_detection_metrics(df)

assert fusion_receipt["fixed_confidence"] == 0.25
assert fusion_receipt["fixed_iou"] == 0.50
assert operating_receipt["iou_threshold"] == 0.50

assert per_image["image"].nunique() == 54
assert fusion_per_image["image"].nunique() == 54

assert set(per_image["image"]) == set(
    fusion_per_image["image"]
)

OUT.mkdir(parents=True)

# -------------------------------------------------
# 2. BASELINE AND OPERATING THRESHOLD
# -------------------------------------------------

baseline = one(
    fusion,
    configuration="V3A_baseline",
)

baseline_default = one(
    operating,
    configuration="V3A_baseline",
    operating_threshold=0.25,
)

baseline_optimized = one(
    best_operating,
    configuration="V3A_baseline",
)

threshold_table = operating[
    operating["configuration"] == "V3A_baseline"
].sort_values("operating_threshold").copy()

save(threshold_table, "A2_threshold_sensitivity.csv")

fig, ax = plt.subplots(figsize=(9, 5))

for metric in (
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_f1",
):
    ax.plot(
        threshold_table["operating_threshold"],
        threshold_table[metric] * 100,
        marker="o",
        markersize=3,
        label=metric,
    )

ax.axvline(
    baseline_optimized["operating_threshold"],
    linestyle="--",
    label="Selected threshold",
)

ax.set_xlabel("Operating confidence threshold")
ax.set_ylabel("Score (%)")
ax.set_title("A2 — Operating threshold sensitivity")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "A2_threshold_sensitivity.png", dpi=220)
plt.close(fig)

# -------------------------------------------------
# 3. TWO-STAGE ARCHITECTURE AND WEIGHTED LOSS
# Fixed candidate and operating thresholds.
# -------------------------------------------------

b_full = one(
    fusion,
    variant="V3B",
    candidate_threshold=0.001,
    fusion="F1",
)

c_full = one(
    fusion,
    variant="V3C",
    candidate_threshold=0.001,
    fusion="F1",
)

architecture = pd.DataFrame([
    baseline.to_dict(),
    b_full.to_dict(),
    c_full.to_dict(),
])

architecture.insert(
    0,
    "component",
    [
        "YOLO11s",
        "YOLO + EfficientNet standard CE",
        "YOLO + EfficientNet weighted CE",
    ],
)

save(architecture, "A3_A4_architecture_comparison.csv")

plot_bar(
    architecture,
    ["YOLO", "V3B standard CE", "V3C weighted CE"],
    ["micro_f1", "macro_f1", "mAP50", "mAP50_95"],
    "A3-A4 — Detection architecture comparison",
    "A3_A4_architecture_comparison.png",
)

# Crop classification is a separate task.
# Do not mix its F1 with detection F1.

save(classifier, "A4_crop_classifier_comparison.csv")

plot_bar(
    classifier,
    classifier["experiment"].tolist(),
    [
        "val_accuracy",
        "val_balanced_accuracy",
        "val_macro_f1",
    ],
    "A4 — Ground-truth crop classification",
    "A4_crop_classifier_comparison.png",
)

# -------------------------------------------------
# 4. CANDIDATE FILTERING
# -------------------------------------------------

candidate = fusion[
    (fusion["variant"] == "V3B")
    & (fusion["fusion"] == "F1")
].sort_values("candidate_threshold").copy()

assert len(candidate) == 7

candidate["micro_f1_change_pp"] = (
    candidate["micro_f1"] - b_full["micro_f1"]
) * 100

candidate["mAP50_change_pp"] = (
    candidate["mAP50"] - b_full["mAP50"]
) * 100

candidate["mAP50_95_change_pp"] = (
    candidate["mAP50_95"] - b_full["mAP50_95"]
) * 100

save(candidate, "A5_candidate_filtering.csv")

fig, ax = plt.subplots(figsize=(10, 6))

for metric in ("micro_f1", "mAP50", "mAP50_95"):
    ax.plot(
        candidate["candidate_threshold"],
        candidate[metric] * 100,
        marker="o",
        label=metric,
    )

ax.set_xscale("log")
ax.set_xlabel("Candidate confidence threshold")
ax.set_ylabel("Detection score (%)")

ax2 = ax.twinx()

ax2.plot(
    candidate["candidate_threshold"],
    candidate["crop_reduction_percent"],
    linestyle="--",
    marker="s",
    color="black",
    label="Crop reduction",
)

ax2.set_ylabel("Classifier workload reduction (%)")

lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [line.get_label() for line in lines])

ax.set_title("A5 — Accuracy versus classifier workload")
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "A5_candidate_filtering.png", dpi=220)
plt.close(fig)

# -------------------------------------------------
# 5. CONFIDENCE FUSION
# -------------------------------------------------

fusion_table = fusion[
    (fusion["variant"] == "V3B")
    & np.isclose(fusion["candidate_threshold"], 0.25)
].sort_values("fusion").copy()

assert len(fusion_table) == 5

optimized_fusion = best_operating[
    (best_operating["variant"] == "V3B")
    & np.isclose(
        best_operating["candidate_threshold"], 0.25
    )
][[
    "configuration",
    "operating_threshold",
    "micro_f1",
    "macro_f1",
]]

fusion_table = fusion_table.merge(
    optimized_fusion,
    on="configuration",
    suffixes=("_fixed", "_optimized"),
    validate="one_to_one",
)

assert len(fusion_table) == 5

save(fusion_table, "A6_confidence_fusion.csv")

plot_bar(
    fusion_table,
    fusion_table["fusion"].tolist(),
    ["micro_f1_fixed", "micro_f1_optimized"],
    "A6 — Confidence fusion and threshold interaction",
    "A6_confidence_fusion.png",
)

# -------------------------------------------------
# 6. UNDERWATER ENHANCEMENT
# -------------------------------------------------

save(enhancement, "A7_enhancement_comparison.csv")

enhancement_matrix = enhancement.pivot(
    index="configuration",
    columns="method",
    values="micro_f1",
)

methods = [
    "E0_original",
    "E1_gray_world",
    "E2_clahe",
    "E3_combined",
]

plot_bar(
    enhancement_matrix.reset_index(),
    enhancement_matrix.index.tolist(),
    methods,
    "A7 — Underwater enhancement ablation",
    "A7_enhancement_comparison.png",
)

save(per_class, "A7_per_class_results.csv")

# -------------------------------------------------
# 7. ACTUAL COMPUTATIONAL EFFICIENCY
# -------------------------------------------------

save(latency, "A8_actual_latency.csv")

fig, ax = plt.subplots(figsize=(11, 7))

ax.scatter(
    latency["mean_latency_ms"],
    latency["micro_f1"] * 100,
    s=65,
)

for _, row in latency.iterrows():
    ax.annotate(
        row["configuration"],
        (
            row["mean_latency_ms"],
            row["micro_f1"] * 100,
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=7,
    )

ax.set_xlabel("Measured mean inference latency (ms)")
ax.set_ylabel("Micro F1 (%)")
ax.set_title("A8 — Accuracy-latency trade-off")
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "A8_accuracy_latency.png", dpi=220)
plt.close(fig)

# Pareto frontier: maximize F1, minimize latency.

pareto = []

for i, row in latency.iterrows():
    dominated = (
        (latency["micro_f1"] >= row["micro_f1"])
        & (
            latency["mean_latency_ms"]
            <= row["mean_latency_ms"]
        )
        & (
            (latency["micro_f1"] > row["micro_f1"])
            | (
                latency["mean_latency_ms"]
                < row["mean_latency_ms"]
            )
        )
    ).any()

    if not dominated:
        pareto.append(row.to_dict())

save(
    pd.DataFrame(pareto),
    "A8_latency_pareto_frontier.csv",
)

# -------------------------------------------------
# 8. PAIRED IMAGE-LEVEL BOOTSTRAP
# Exploratory uncertainty only.
# -------------------------------------------------

rng = np.random.default_rng(42)
BOOTSTRAPS = 10000

def aggregate_f1(counts):
    tp = counts[..., 0]
    fp = counts[..., 1]
    fn = counts[..., 2]

    denominator = 2 * tp + fp + fn

    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(tp, dtype=float),
        where=denominator > 0,
    )


def paired_bootstrap(a, b, name):
    columns = ["TP", "FP", "FN"]

    assert not a["image"].duplicated().any()
    assert not b["image"].duplicated().any()

    a = a.set_index("image").sort_index()
    b = b.set_index("image").sort_index()

    assert a.index.equals(b.index)
    assert len(a) == 54

    av = a[columns].to_numpy()
    bv = b[columns].to_numpy()

    assert np.array_equal(
        av[:, 0] + av[:, 2],
        bv[:, 0] + bv[:, 2],
    )

    indices = rng.integers(
        0, len(a),
        size=(BOOTSTRAPS, len(a)),
    )

    af = aggregate_f1(av[indices].sum(axis=1))
    bf = aggregate_f1(bv[indices].sum(axis=1))

    delta = (bf - af) * 100

    observed = float(
        (
            aggregate_f1(bv.sum(axis=0))
            - aggregate_f1(av.sum(axis=0))
        ) * 100
    )

    return {
        "comparison": name,
        "images": len(a),
        "bootstrap_samples": BOOTSTRAPS,
        "observed_change_pp": observed,
        "ci95_lower_pp": float(np.quantile(delta, 0.025)),
        "ci95_upper_pp": float(np.quantile(delta, 0.975)),
        "resampling_unit": "image",
        "exploratory": True,
    }


bootstrap_results = []

def fusion_images(configuration):
    return fusion_per_image[
        fusion_per_image["configuration"] == configuration
    ].copy()


bootstrap_results.append(
    paired_bootstrap(
        fusion_images("V3A_baseline"),
        fusion_images("V3B_T0.001_F1"),
        "YOLO versus two-stage V3B",
    )
)

bootstrap_results.append(
    paired_bootstrap(
        fusion_images("V3B_T0.001_F1"),
        fusion_images("V3C_T0.001_F1"),
        "Standard CE versus weighted CE",
    )
)

bootstrap_results.append(
    paired_bootstrap(
        fusion_images("V3B_T0.001_F1"),
        fusion_images("V3B_T0.250_F1"),
        "Unfiltered versus filtered V3B",
    )
)

for config in enhancement["configuration"].unique():
    original = per_image[
        (per_image["configuration"] == config)
        & (per_image["method"] == "E0_original")
    ]

    for method in methods[1:]:
        modified = per_image[
            (per_image["configuration"] == config)
            & (per_image["method"] == method)
        ]

        bootstrap_results.append(
            paired_bootstrap(
                original,
                modified,
                f"{config}: original versus {method}",
            )
        )

bootstrap_table = pd.DataFrame(bootstrap_results)

save(
    bootstrap_table,
    "paired_bootstrap_uncertainty.csv",
)

fig, ax = plt.subplots(figsize=(12, 8))

y = np.arange(len(bootstrap_table))

ax.hlines(
    y,
    bootstrap_table["ci95_lower_pp"],
    bootstrap_table["ci95_upper_pp"],
)

ax.scatter(
    bootstrap_table["observed_change_pp"],
    y,
    s=35,
)

ax.axvline(0, linestyle="--", color="gray")

ax.set_yticks(y)
ax.set_yticklabels(
    bootstrap_table["comparison"],
    fontsize=8,
)

ax.set_xlabel("Change in micro F1 (percentage points)")
ax.set_title("Exploratory paired image-bootstrap intervals")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "paired_bootstrap_intervals.png", dpi=220)
plt.close(fig)

# -------------------------------------------------
# 9. MASTER COMPONENT EFFECT TABLE
# -------------------------------------------------

master = []

def effect(
    component,
    reference,
    modified,
    reference_name,
    modified_name,
    protocol,
):
    master.append({
        "component": component,
        "reference": reference_name,
        "modified": modified_name,
        "reference_micro_f1": float(reference["micro_f1"]),
        "modified_micro_f1": float(modified["micro_f1"]),
        "micro_f1_change_pp": float(
            (modified["micro_f1"] - reference["micro_f1"])
            * 100
        ),
        "reference_macro_f1": float(reference["macro_f1"]),
        "modified_macro_f1": float(modified["macro_f1"]),
        "macro_f1_change_pp": float(
            (modified["macro_f1"] - reference["macro_f1"])
            * 100
        ),
        "protocol": protocol,
    })


effect(
    "A2 Threshold optimization",
    baseline_default,
    baseline_optimized,
    "YOLO default",
    "YOLO optimized",
    "Same cached predictions; different operating threshold",
)

effect(
    "A3 Two-stage architecture",
    baseline,
    b_full,
    "YOLO",
    "V3B",
    "Fixed operating threshold 0.25; includes reclassification and fusion",
)

effect(
    "A4 Weighted training",
    b_full,
    c_full,
    "Standard CE",
    "Weighted CE",
    "Fixed candidate 0.001 and operating 0.25; F1 fusion",
)

b_filtered = one(
    fusion,
    variant="V3B",
    candidate_threshold=0.25,
    fusion="F1",
)

effect(
    "A5 Candidate filtering",
    b_full,
    b_filtered,
    "Candidate 0.001",
    "Candidate 0.250",
    "Fixed operating 0.25; F1 fusion",
)

for method in ("F1", "F2", "F3", "F4"):
    ref = one(
        fusion,
        variant="V3B",
        candidate_threshold=0.25,
        fusion="F0",
    )

    modified = one(
        fusion,
        variant="V3B",
        candidate_threshold=0.25,
        fusion=method,
    )

    effect(
        "A6 Confidence fusion",
        ref,
        modified,
        "F0",
        method,
        "Fixed candidate and operating thresholds 0.25",
    )

for config in enhancement["configuration"].unique():
    original = one(
        enhancement,
        configuration=config,
        method="E0_original",
    )

    for method in methods[1:]:
        modified = one(
            enhancement,
            configuration=config,
            method=method,
        )

        effect(
            "A7 Underwater enhancement",
            original,
            modified,
            f"{config}: original",
            method,
            "Actual inference; operating threshold fixed within configuration",
        )

master_table = pd.DataFrame(master)

save(master_table, "master_ablation_table.csv")

# -------------------------------------------------
# 10. VERIFY SOURCE INTEGRITY
# -------------------------------------------------

for path, expected in source_hashes.items():
    assert sha256(Path(path)) == expected, (
        f"Source modified: {path}"
    )

receipt = {
    "system": "OCEAN-NET",
    "experiment": "Coral component ablation",
    "images": 54,
    "ground_truth_objects": 779,
    "fusion_configurations": len(fusion),
    "operating_combinations": len(operating),
    "latency_configurations": len(latency),
    "enhancement_configurations": len(enhancement),
    "master_comparisons": len(master_table),
    "bootstrap_comparisons": len(bootstrap_table),
    "bootstrap_samples_per_comparison": BOOTSTRAPS,
    "bootstrap_seed": 42,
    "bootstrap_unit": "image",
    "source_session_independence_verified": False,
    "bootstrap_intervals_exploratory": True,
    "source_hashes": source_hashes,
    "source_integrity": "PASS",
    "cache_integrity": "PASS",
    "independent_test": False,
    "neural_network_inference": False,
    "retraining": False,
    "manual_annotation": False,
    "historical_test_loaded": False,
    "external_lini_loaded": False,
    "rov_footage_loaded": False,
    "final_model_selected": False,
    "limitations": [
        "Development data used for model selection",
        "Image-level bootstrap does not account for session dependence",
        "A3 combines reclassification and confidence fusion",
        "Crop classification and object detection are separate tasks",
        "Fixed-threshold comparisons depend on score scaling",
        "Latency measured on existing benchmark hardware",
        "Enhancement experiment did not evaluate mAP",
    ],
    "elapsed_seconds": time.perf_counter() - START,
    "completed": True,
}

(OUT / "ablation_receipt.json").write_text(
    json.dumps(receipt, indent=2)
)

# -------------------------------------------------
# 11. TERMINAL SUMMARY
# -------------------------------------------------

print("\n--- MASTER ABLATION RESULTS ---")

for _, row in master_table.iterrows():
    print(
        f"{row['component']:28s} | "
        f"{row['reference']} -> {row['modified']} | "
        f"F1={row['reference_micro_f1']:.4f}"
        f" -> {row['modified_micro_f1']:.4f} | "
        f"Delta={row['micro_f1_change_pp']:+.2f}pp"
    )

print("\n--- PAIRED BOOTSTRAP RESULTS ---")

for _, row in bootstrap_table.iterrows():
    print(
        f"{row['comparison']} | "
        f"Delta={row['observed_change_pp']:+.2f}pp | "
        f"95% interval="
        f"[{row['ci95_lower_pp']:+.2f}, "
        f"{row['ci95_upper_pp']:+.2f}]"
    )

print("\n--- LATENCY PARETO FRONTIER ---")

for row in pareto:
    print(
        f"{row['configuration']} | "
        f"F1={row['micro_f1']:.4f} | "
        f"Latency={row['mean_latency_ms']:.2f}ms"
    )

print("\n" + "=" * 75)
print("CORAL ABLATION ANALYSIS COMPLETED")
print("=" * 75)
print("Images: 54")
print("Ground truth objects: 779")
print(f"Component comparisons: {len(master_table)}")
print(f"Bootstrap comparisons: {len(bootstrap_table)}")
print(f"Bootstrap samples per comparison: {BOOTSTRAPS}")
print("Source integrity: PASS")
print("Cache integrity: PASS")
print("Neural network inference: NO")
print("Retraining: NO")
print("Manual annotation: NO")
print("Independent test: NO")
print("Final model selected: NO")
print(f"Elapsed seconds: {receipt['elapsed_seconds']:.2f}")
print(f"Results: {OUT.resolve()}")

