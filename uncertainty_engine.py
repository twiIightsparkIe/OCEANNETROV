from pathlib import Path
from datetime import datetime
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blue_carbon_engine import estimate_carbon, CO2_FACTOR
from carbon_scenarios import degradation, conservation

ROOT = Path(__file__).resolve().parent

RANGES = {
    "survey_area_m2": (90, 100, 110),
    "coverage_percent": (25, 50, 75),
    "aboveground_biomass_kg_m2": (.08, .15, .25),
    "belowground_biomass_kg_m2": (.20, .35, .60),
    "aboveground_carbon_fraction": (.25, .35, .45),
    "belowground_carbon_fraction": (.25, .35, .45),
    "sediment_depth_m": (.20, .30, .40),
    "sediment_dry_bulk_density_kg_m3": (800, 1000, 1300),
    "sediment_organic_carbon_fraction": (.005, .01, .02),
    "annual_sequestration_kg_c_m2": (.03, .08, .15),
    "habitat_loss_fraction": (.15, .30, .45),
    "carbon_release_fraction": (.25, .50, .75),
    "conservation_effectiveness": (.25, .50, .75)
}


def simulate(n=10000, seed=42, ranges=None):
    if n < 100:
        raise ValueError("Use at least 100 simulations")

    rng = np.random.default_rng(seed)

    ranges = RANGES if ranges is None else ranges

    if set(ranges) != set(RANGES):
        raise ValueError("All 13 parameters are required")

    samples = {}

    for name, values in ranges.items():
        low, mode, high = map(float, values)

        if not np.isfinite([low, mode, high]).all():
            raise ValueError(f"Non-finite range: {name}")

        if not 0 <= low <= mode <= high:
            raise ValueError(f"Invalid range: {name}")

        if name == "survey_area_m2" and low <= 0:
            raise ValueError("Survey area must be positive")

        if name == "coverage_percent" and high > 100:
            raise ValueError("Coverage cannot exceed 100%")

        if "fraction" in name or name == "conservation_effectiveness":
            if high > 1:
                raise ValueError(f"Invalid fraction: {name}")

        samples[name] = (
            np.full(n, low)
            if low == high
            else rng.triangular(low, mode, high, n)
        )

    x = pd.DataFrame(samples)

    a = x.survey_area_m2 * x.coverage_percent / 100

    ag = (
        a * x.aboveground_biomass_kg_m2
        * x.aboveground_carbon_fraction
    )

    bg = (
        a * x.belowground_biomass_kg_m2
        * x.belowground_carbon_fraction
    )

    sediment = (
        a * x.sediment_depth_m
        * x.sediment_dry_bulk_density_kg_m3
        * x.sediment_organic_carbon_fraction
    )

    stock = ag + bg + sediment

    annual = a * x.annual_sequestration_kg_c_m2

    loss = x.habitat_loss_fraction
    release = x.carbon_release_fraction
    effect = x.conservation_effectiveness

    risk = stock * loss
    emissions = risk * release * CO2_FACTOR
    protected_emissions = emissions * (1 - effect)

    y = pd.DataFrame({
        "habitat_area_m2": a,
        "aboveground_carbon_kg_c": ag,
        "belowground_carbon_kg_c": bg,
        "sediment_carbon_kg_c": sediment,
        "total_carbon_kg_c": stock,
        "stock_co2_equivalent_kg": stock * CO2_FACTOR,
        "annual_sequestration_kg_c": annual,
        "annual_sequestration_kg_co2e": annual * CO2_FACTOR,
        "lost_habitat_m2": a * loss,
        "carbon_at_risk_kg_c": risk,
        "bau_emissions_kg_co2e": emissions,
        "conservation_emissions_kg_co2e": protected_emissions,
        "avoided_emissions_kg_co2e": emissions - protected_emissions,
        "protected_carbon_kg_c": risk * effect,
        "preserved_habitat_m2": a * loss * effect,
        "preserved_annual_sequestration_kg_co2e":
            annual * loss * effect * CO2_FACTOR
    })

    assert np.isfinite(y.to_numpy()).all()
    assert (y >= 0).all().all()

    assert np.allclose(
        y.total_carbon_kg_c,
        y.aboveground_carbon_kg_c
        + y.belowground_carbon_kg_c
        + y.sediment_carbon_kg_c
    )

    assert np.allclose(
        y.bau_emissions_kg_co2e,
        y.conservation_emissions_kg_co2e
        + y.avoided_emissions_kg_co2e
    )

    assert (a <= x.survey_area_m2).all()
    assert (risk <= stock).all()

    return x, y


def summarize(y):
    rows = []

    for name in y.columns:
        v = y[name].to_numpy()

        rows.append({
            "metric": name,
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "std": float(v.std(ddof=1)),
            "minimum": float(v.min()),
            "p2_5": float(np.percentile(v, 2.5)),
            "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)),
            "p97_5": float(np.percentile(v, 97.5)),
            "maximum": float(v.max()),
            "coefficient_of_variation_percent":
                float(v.std(ddof=1) / v.mean() * 100)
                if v.mean() else None
        })

    return pd.DataFrame(rows)


def self_test():
    x, y = simulate(100, 42)
    x2, y2 = simulate(100, 42)

    assert x.equals(x2)
    assert y.equals(y2)

    # Compare vectorized calculations with original engines.
    for i in range(10):
        row = x.iloc[i].to_dict()

        stock = estimate_carbon(
            row["survey_area_m2"],
            row["coverage_percent"],
            row
        )

        d = degradation(
            stock,
            row["habitat_loss_fraction"],
            row["carbon_release_fraction"]
        )

        c = conservation(
            stock,
            row["habitat_loss_fraction"],
            row["conservation_effectiveness"],
            row["carbon_release_fraction"]
        )

        assert np.isclose(
            stock["total_carbon_kg_c"],
            y.iloc[i]["total_carbon_kg_c"]
        )

        assert np.isclose(
            d["potential_emissions_kg_co2e"],
            y.iloc[i]["bau_emissions_kg_co2e"]
        )

        assert np.isclose(
            c["potential_avoided_emissions_kg_co2e"],
            y.iloc[i]["avoided_emissions_kg_co2e"]
        )

    print("Random seed reproducibility: PASS")
    print("Carbon mass balance: PASS")
    print("Original engine consistency: PASS")
    print("Physical input bounds: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 65)
    print("OCEAN-NET — MONTE CARLO UNCERTAINTY ENGINE")
    print("=" * 65)

    self_test()

    x, y = simulate(args.simulations, args.seed)
    summary = summarize(y)

    output = ROOT / "runs" / (
        "uncertainty_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
    output.mkdir(parents=True)

    pd.concat([x, y], axis=1).to_csv(
        output / "monte_carlo_samples.csv", index=False
    )

    summary.to_csv(
        output / "uncertainty_summary.csv", index=False
    )

    pd.DataFrame([
        {
            "parameter": name,
            "minimum": low,
            "mode": mode,
            "maximum": high,
            "distribution": "triangular",
            "source": "illustrative_assumption",
            "empirically_verified": False
        }
        for name, (low, mode, high) in RANGES.items()
    ]).to_csv(
        output / "parameter_distributions.csv", index=False
    )

    # Spearman rank sensitivity analysis.
    targets = [
        "total_carbon_kg_c",
        "annual_sequestration_kg_co2e",
        "bau_emissions_kg_co2e",
        "avoided_emissions_kg_co2e"
    ]

    correlations = pd.concat(
        [x, y[targets]], axis=1
    ).corr(method="spearman").loc[x.columns, targets]

    correlations.to_csv(
        output / "spearman_sensitivity.csv"
    )

    # Nested-sample convergence diagnostics.
    convergence = []

    sizes = sorted(set(
        n for n in [100, 500, 1000, 2500, 5000,
                    10000, args.simulations]
        if n <= args.simulations
    ))

    for n in sizes:
        for metric in targets:
            v = y[metric].iloc[:n]

            convergence.append({
                "simulations": n,
                "metric": metric,
                "mean": float(v.mean()),
                "p2_5": float(v.quantile(.025)),
                "p97_5": float(v.quantile(.975)),
                "monte_carlo_mean_se":
                    float(v.std(ddof=1) / np.sqrt(n))
            })

    pd.DataFrame(convergence).to_csv(
        output / "convergence_analysis.csv", index=False
    )

    # Independent random-seed numerical stability check.
    _, repeat = simulate(
        args.simulations, args.seed + 1
    )

    stability = []

    for metric in targets:
        m1 = y[metric].mean()
        m2 = repeat[metric].mean()

        stability.append({
            "metric": metric,
            "primary_mean": float(m1),
            "repeat_mean": float(m2),
            "absolute_mean_difference": float(abs(m1 - m2)),
            "relative_mean_difference_percent":
                float(abs(m1 - m2) / m1 * 100)
                if m1 else None
        })

    pd.DataFrame(stability).to_csv(
        output / "seed_stability.csv", index=False
    )

    # Output distributions.
    for metric in targets:
        v = y[metric]
        low, high = v.quantile([.025, .975])

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.hist(v, bins=50, alpha=.8)
        ax.axvline(v.median(), linestyle="--", label="Median")
        ax.axvspan(low, high, alpha=.15, label="Central 95% interval")
        ax.set_xlabel(metric.replace("_", " "))
        ax.set_ylabel("Simulation frequency")
        ax.set_title("Illustrative Monte Carlo distribution")
        ax.legend()

        fig.tight_layout()
        fig.savefig(output / f"{metric}.png", dpi=180)
        plt.close(fig)

        # Ranked sensitivity plot.
        values = correlations[metric]
        values = values.loc[values.abs().sort_values().index]

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(values.index, values)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Spearman rank correlation")
        ax.set_title(f"Sensitivity: {metric}")

        fig.tight_layout()
        fig.savefig(
            output / f"sensitivity_{metric}.png", dpi=180
        )
        plt.close(fig)

    print("\n--- UNCERTAINTY SUMMARY ---")
    print(summary[[
        "metric", "mean", "median", "p2_5", "p97_5"
    ]].to_string(index=False))

    print("\n--- TOP UNCERTAINTY DRIVERS ---")

    for metric in targets:
        s = correlations[metric]
        top = s.loc[s.abs().nlargest(3).index]

        print("\n", metric)
        print(top.to_string())

    print("\n--- RANDOM SEED STABILITY ---")
    print(pd.DataFrame(stability).to_string(index=False))

    receipt = {
        "completed": True,
        "primary_simulations": args.simulations,
        "repeat_simulations": args.simulations,
        "seed": args.seed,
        "uncertain_parameters": len(RANGES),
        "output_metrics": len(y.columns),
        "distribution": "triangular",
        "independent_inputs_assumed": True,
        "interval": "central_95_percent_simulated_interval",
        "parameter_sources_verified": False,
        "field_calibration_verified": False,
        "ai_prediction_error_calibrated": False,
        "systematic_model_bias_corrected": False,
        "empirical_confidence_interval": False,
        "real_field_carbon_estimated": False,
        "engine_consistency": "PASS",
        "mass_balance": "PASS"
    }

    (output / "uncertainty_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n" + "=" * 65)
    print("MONTE CARLO UNCERTAINTY ENGINE COMPLETED")
    print("Primary simulations:", args.simulations)
    print("Repeat simulations:", args.simulations)
    print("Uncertain parameters:", len(RANGES))
    print("Output metrics:", len(y.columns))
    print("Sensitivity analysis: COMPLETED")
    print("Convergence analysis: COMPLETED")
    print("Seed stability analysis: COMPLETED")
    print("Estimate status: ILLUSTRATIVE SCENARIO")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
