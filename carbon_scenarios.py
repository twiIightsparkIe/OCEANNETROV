from pathlib import Path
from datetime import datetime
import argparse
import json
import math

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blue_carbon_engine import (
    estimate_carbon,
    DEFAULT_PARAMETERS,
    CO2_FACTOR
)

ROOT = Path(__file__).resolve().parent


def fraction(value, name):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid fraction: {name}")
    return value


def degradation(stock, loss, release):
    loss = fraction(loss, "habitat loss")
    release = fraction(release, "carbon release")

    area = stock["estimated_seagrass_area_m2"]
    total = stock["total_carbon_kg_c"]
    annual = stock["annual_sequestration_kg_c"]

    affected = total * loss
    emitted = affected * release

    return {
        "habitat_loss_percent": loss * 100,
        "carbon_release_fraction": release,

        "lost_habitat_m2": area * loss,
        "remaining_habitat_m2": area * (1 - loss),

        "aboveground_carbon_at_risk_kg":
            stock["aboveground_carbon_kg_c"] * loss,

        "belowground_carbon_at_risk_kg":
            stock["belowground_carbon_kg_c"] * loss,

        "sediment_carbon_at_risk_kg":
            stock["sediment_carbon_kg_c"] * loss,

        "carbon_stock_at_risk_kg_c": affected,
        "unaffected_carbon_stock_kg_c": total - affected,
        "affected_carbon_not_released_kg_c": affected - emitted,

        "potential_released_carbon_kg_c": emitted,
        "potential_emissions_kg_co2e": emitted * CO2_FACTOR,

        "lost_annual_sequestration_kg_c": annual * loss,
        "lost_annual_sequestration_kg_co2e":
            annual * loss * CO2_FACTOR,

        "remaining_annual_sequestration_kg_c":
            annual * (1 - loss),

        "estimate_status": "illustrative_scenario"
    }


def conservation(stock, bau_loss, effectiveness, release):
    effectiveness = fraction(
        effectiveness, "conservation effectiveness"
    )

    protected_loss = bau_loss * (1 - effectiveness)

    bau = degradation(stock, bau_loss, release)
    protected = degradation(stock, protected_loss, release)

    avoided_emissions = (
        bau["potential_emissions_kg_co2e"]
        - protected["potential_emissions_kg_co2e"]
    )

    preserved_annual = (
        bau["lost_annual_sequestration_kg_co2e"]
        - protected["lost_annual_sequestration_kg_co2e"]
    )

    return {
        "bau_habitat_loss_percent": bau_loss * 100,
        "conservation_effectiveness_percent": effectiveness * 100,
        "conservation_habitat_loss_percent": protected_loss * 100,

        "avoided_habitat_loss_m2":
            bau["lost_habitat_m2"]
            - protected["lost_habitat_m2"],

        "carbon_stock_protected_kg_c":
            bau["carbon_stock_at_risk_kg_c"]
            - protected["carbon_stock_at_risk_kg_c"],

        "bau_potential_emissions_kg_co2e":
            bau["potential_emissions_kg_co2e"],

        "conservation_potential_emissions_kg_co2e":
            protected["potential_emissions_kg_co2e"],

        "potential_avoided_emissions_kg_co2e":
            avoided_emissions,

        "preserved_annual_sequestration_kg_co2e":
            preserved_annual,

        "potential_emission_reduction_percent":
            avoided_emissions
            / bau["potential_emissions_kg_co2e"] * 100
            if bau["potential_emissions_kg_co2e"] else None,

        "conservation_effectiveness_verified": False,
        "causal_impact_verified": False,
        "estimate_status": "illustrative_scenario"
    }


def self_test():
    stock = estimate_carbon(100, 50)

    zero = degradation(stock, 0, .5)
    full = degradation(stock, 1, 1)
    no_release = degradation(stock, 1, 0)

    assert zero["potential_emissions_kg_co2e"] == 0

    assert math.isclose(
        full["potential_emissions_kg_co2e"],
        stock["stock_co2_equivalent_kg"]
    )

    assert no_release["potential_emissions_kg_co2e"] == 0

    d = degradation(stock, .3, .5)

    assert math.isclose(d["lost_habitat_m2"], 15)
    assert math.isclose(d["carbon_stock_at_risk_kg_c"], 47.625)

    assert math.isclose(
        d["potential_emissions_kg_co2e"], 87.3125
    )

    assert math.isclose(
        d["unaffected_carbon_stock_kg_c"]
        + d["affected_carbon_not_released_kg_c"]
        + d["potential_released_carbon_kg_c"],
        stock["total_carbon_kg_c"]
    )

    none = conservation(stock, .3, 0, .5)
    half = conservation(stock, .3, .5, .5)
    complete = conservation(stock, .3, 1, .5)

    assert none["potential_avoided_emissions_kg_co2e"] == 0

    assert math.isclose(
        half["potential_avoided_emissions_kg_co2e"],
        43.65625
    )

    assert math.isclose(
        complete["potential_avoided_emissions_kg_co2e"],
        d["potential_emissions_kg_co2e"]
    )

    for invalid in [-.1, 1.1, float("nan")]:
        try:
            degradation(stock, invalid, .5)
        except ValueError:
            continue
        raise AssertionError("Invalid fraction accepted")

    print("Zero-loss test: PASS")
    print("Complete-loss test: PASS")
    print("Zero-release test: PASS")
    print("Carbon mass balance: PASS")
    print("Conservation comparison: PASS")
    print("Invalid input rejection: PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--area", type=float, default=100)
    parser.add_argument("--coverage", type=float, default=50)
    parser.add_argument("--loss", type=float, default=.30)
    parser.add_argument("--release", type=float, default=.50)
    parser.add_argument("--effectiveness", type=float, default=.50)

    args = parser.parse_args()

    print("=" * 65)
    print("OCEAN-NET — ENVIRONMENTAL SCENARIO ENGINE")
    print("=" * 65)

    self_test()

    stock = estimate_carbon(args.area, args.coverage)

    selected_loss = degradation(
        stock, args.loss, args.release
    )

    selected_conservation = conservation(
        stock, args.loss,
        args.effectiveness, args.release
    )

    output = ROOT / "runs" / (
        "carbon_scenarios_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output.mkdir(parents=True)

    loss_rows = [
        degradation(stock, loss, args.release)
        for loss in [0, .10, .25, .50, .75, 1]
    ]

    conservation_rows = [
        conservation(stock, args.loss, e, args.release)
        for e in [0, .25, .50, .75, 1]
    ]

    sensitivity_rows = [
        degradation(stock, loss, release)
        for loss in [0, .10, .25, .50, .75, 1]
        for release in [0, .25, .50, .75, 1]
    ]

    losses = pd.DataFrame(loss_rows)
    benefits = pd.DataFrame(conservation_rows)

    losses.to_csv(
        output / "degradation_scenarios.csv", index=False
    )

    benefits.to_csv(
        output / "conservation_scenarios.csv", index=False
    )

    pd.DataFrame(sensitivity_rows).to_csv(
        output / "release_fraction_sensitivity.csv",
        index=False
    )

    result = {
        "baseline_carbon_stock": stock,
        "selected_degradation": selected_loss,
        "selected_conservation": selected_conservation,
        "assumptions": {
            "habitat_loss_fraction": args.loss,
            "release_fraction": args.release,
            "conservation_effectiveness": args.effectiveness,
            "parameters": DEFAULT_PARAMETERS,
            "parameter_sources_verified": False,
            "uniform_carbon_density_assumed": True,
            "release_timescale_specified": False,
            "annual_rate_constant_assumed": True,
            "net_ecosystem_ghg_balance_estimated": False,
            "conservation_costs_included": False
        },
        "real_field_carbon_estimated": False,
        "verified_carbon_credits": False
    }

    (output / "environmental_scenarios.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    # Degradation chart
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        losses["habitat_loss_percent"],
        losses["potential_emissions_kg_co2e"],
        marker="o", label="Potential emissions"
    )

    ax.set_xlabel("Habitat loss (%)")
    ax.set_ylabel("Potential emissions (kg CO2e)")
    ax.set_title("Illustrative habitat degradation scenario")
    ax.grid(alpha=.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output / "degradation_impact.png", dpi=180)
    plt.close(fig)

    # Conservation chart
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        benefits["conservation_effectiveness_percent"],
        benefits["potential_avoided_emissions_kg_co2e"],
        marker="o"
    )

    ax.set_xlabel("Assumed conservation effectiveness (%)")
    ax.set_ylabel("Potential avoided emissions (kg CO2e)")
    ax.set_title("Illustrative conservation impact")
    ax.grid(alpha=.25)

    fig.tight_layout()
    fig.savefig(output / "conservation_impact.png", dpi=180)
    plt.close(fig)

    # Release sensitivity heatmap
    matrix = pd.DataFrame(sensitivity_rows).pivot(
        index="carbon_release_fraction",
        columns="habitat_loss_percent",
        values="potential_emissions_kg_co2e"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    heat = ax.imshow(matrix.values, aspect="auto")

    ax.set_xticks(
        range(len(matrix.columns)),
        [f"{x:g}%" for x in matrix.columns]
    )

    ax.set_yticks(
        range(len(matrix.index)),
        [f"{x*100:g}%" for x in matrix.index]
    )

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(
                j, i, f"{matrix.iloc[i, j]:.1f}",
                ha="center", va="center",
                color="white" if matrix.iloc[i, j]
                < matrix.values.max() * .5 else "black"
            )

    ax.set_xlabel("Habitat loss")
    ax.set_ylabel("Carbon release fraction")
    ax.set_title("Potential emissions sensitivity")

    fig.colorbar(heat, ax=ax, label="kg CO2e")

    fig.tight_layout()
    fig.savefig(output / "release_sensitivity.png", dpi=180)
    plt.close(fig)

    print("\n--- SELECTED DEGRADATION SCENARIO ---")
    print(json.dumps(selected_loss, indent=2))

    print("\n--- SELECTED CONSERVATION SCENARIO ---")
    print(json.dumps(selected_conservation, indent=2))

    print("\n--- DEGRADATION COMPARISON ---")
    print(losses[[
        "habitat_loss_percent",
        "lost_habitat_m2",
        "carbon_stock_at_risk_kg_c",
        "potential_emissions_kg_co2e"
    ]].to_string(index=False))

    print("\n--- CONSERVATION COMPARISON ---")
    print(benefits[[
        "conservation_effectiveness_percent",
        "avoided_habitat_loss_m2",
        "potential_avoided_emissions_kg_co2e",
        "preserved_annual_sequestration_kg_co2e"
    ]].to_string(index=False))

    receipt = {
        "completed": True,
        "mathematical_validation": "PASS",
        "degradation_scenarios": len(loss_rows),
        "conservation_scenarios": len(conservation_rows),
        "sensitivity_scenarios": len(sensitivity_rows),
        "carbon_mass_balance": "PASS",
        "empirical_conservation_impact_verified": False,
        "real_field_carbon_estimated": False,
        "monte_carlo_completed": False
    }

    (output / "scenario_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n" + "=" * 65)
    print("ENVIRONMENTAL SCENARIO ENGINE COMPLETED")
    print("Carbon loss modelling: PASS")
    print("Conservation impact modelling: PASS")
    print("Release sensitivity analysis: PASS")
    print("Estimate status: ILLUSTRATIVE SCENARIO")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
