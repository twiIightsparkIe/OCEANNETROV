from pathlib import Path
from datetime import datetime
import argparse
import json
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blue_carbon_engine import estimate_carbon
from carbon_scenarios import conservation

ROOT = Path(__file__).resolve().parent

# Illustrative engineering assumptions, not measured hardware power.
DEFAULT = {
    "mission_hours": 1.0,
    "propulsion_w": 120.0,
    "camera_w": 5.0,
    "lighting_w": 20.0,
    "electronics_w": 15.0,
    "computer_w": 35.0,
    "processing_hours": 1.0,
    "charging_efficiency": 0.85,
    "grid_kg_co2e_kwh": 0.8,
    "training_hours": 10.0,
    "training_power_w": 40.0,
    "allocated_missions": 100
}


def estimate_footprint(parameters=None):
    p = dict(DEFAULT if parameters is None else parameters)

    for key in DEFAULT:
        if key not in p:
            raise ValueError(f"Missing parameter: {key}")

        if not math.isfinite(p[key]) or p[key] < 0:
            raise ValueError(f"Invalid parameter: {key}")

    if not 0 < p["charging_efficiency"] <= 1:
        raise ValueError("Invalid charging efficiency")

    if p["allocated_missions"] < 1:
        raise ValueError("Allocated missions must be >= 1")

    h = p["mission_hours"]

    components = {
        "propulsion_kwh": p["propulsion_w"] * h / 1000,
        "camera_kwh": p["camera_w"] * h / 1000,
        "lighting_kwh": p["lighting_w"] * h / 1000,
        "electronics_kwh": p["electronics_w"] * h / 1000
    }

    rov_energy = sum(components.values())
    charging_energy = rov_energy / p["charging_efficiency"]

    computing_energy = (
        p["computer_w"] * p["processing_hours"] / 1000
    )

    training_energy = (
        p["training_power_w"] * p["training_hours"] / 1000
    )

    allocated_training = (
        training_energy / p["allocated_missions"]
    )

    operational_energy = charging_energy + computing_energy
    total_energy = operational_energy + allocated_training

    ef = p["grid_kg_co2e_kwh"]

    return {
        **components,
        "rov_battery_energy_kwh": rov_energy,
        "rov_charging_energy_kwh": charging_energy,
        "charging_loss_kwh": charging_energy - rov_energy,
        "ai_computing_energy_kwh": computing_energy,
        "total_training_energy_kwh": training_energy,
        "allocated_training_energy_kwh": allocated_training,
        "operational_energy_kwh": operational_energy,
        "total_allocated_energy_kwh": total_energy,
        "rov_emissions_kg_co2e": charging_energy * ef,
        "computing_emissions_kg_co2e": computing_energy * ef,
        "training_emissions_kg_co2e": training_energy * ef,
        "allocated_training_emissions_kg_co2e":
            allocated_training * ef,
        "operational_emissions_kg_co2e":
            operational_energy * ef,
        "total_allocated_emissions_kg_co2e":
            total_energy * ef,
        "parameters": p,
        "estimate_status": "illustrative_scenario",
        "hardware_power_measured": False,
        "grid_factor_verified": False,
        "full_lifecycle_assessment": False
    }


def compare_benefits(footprint, avoided_emissions):
    if not math.isfinite(avoided_emissions) or avoided_emissions < 0:
        raise ValueError("Invalid avoided emissions")

    emissions = footprint["total_allocated_emissions_kg_co2e"]

    return {
        "assumed_avoided_emissions_kg_co2e": avoided_emissions,
        "allocated_system_emissions_kg_co2e": emissions,
        "conditional_difference_kg_co2e":
            avoided_emissions - emissions,
        "conditional_benefit_footprint_ratio":
            avoided_emissions / emissions if emissions else None,
        "break_even_avoided_emissions_kg_co2e": emissions,
        "conservation_impact_verified": False,
        "net_climate_benefit_verified": False,
        "estimate_status": "illustrative_comparison"
    }


def self_test():
    r = estimate_footprint()

    assert math.isclose(r["rov_battery_energy_kwh"], .16)
    assert math.isclose(r["ai_computing_energy_kwh"], .035)
    assert math.isclose(r["total_training_energy_kwh"], .4)
    assert math.isclose(r["allocated_training_energy_kwh"], .004)

    assert math.isclose(
        r["total_allocated_energy_kwh"],
        .16 / .85 + .035 + .004
    )

    assert math.isclose(
        r["total_allocated_emissions_kg_co2e"],
        r["total_allocated_energy_kwh"] * .8
    )

    perfect = estimate_footprint({
        **DEFAULT, "charging_efficiency": 1
    })

    assert perfect["charging_loss_kwh"] == 0

    zero = estimate_footprint({
        **DEFAULT, "grid_kg_co2e_kwh": 0
    })

    assert zero["total_allocated_emissions_kg_co2e"] == 0

    comparison = compare_benefits(r, 0)
    assert comparison["conditional_difference_kg_co2e"] <= 0

    for efficiency in [0, -1, 1.1]:
        try:
            estimate_footprint({
                **DEFAULT,
                "charging_efficiency": efficiency
            })
        except ValueError:
            continue

        raise AssertionError("Invalid efficiency accepted")

    print("Energy calculation: PASS")
    print("Charging efficiency: PASS")
    print("Training allocation: PASS")
    print("Carbon conversion: PASS")
    print("Conditional comparison: PASS")
    print("Invalid input rejection: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mission-hours", type=float, default=1)
    parser.add_argument("--processing-hours", type=float, default=1)
    parser.add_argument("--grid-factor", type=float, default=.8)
    args = parser.parse_args()

    print("=" * 65)
    print("OCEAN-NET — ENVIRONMENTAL FOOTPRINT ENGINE")
    print("=" * 65)

    self_test()

    p = {
        **DEFAULT,
        "mission_hours": args.mission_hours,
        "processing_hours": args.processing_hours,
        "grid_kg_co2e_kwh": args.grid_factor
    }

    result = estimate_footprint(p)

    stock = estimate_carbon(100, 50)
    scenario = conservation(stock, .30, .50, .50)

    comparison = compare_benefits(
        result,
        scenario["potential_avoided_emissions_kg_co2e"]
    )

    output = ROOT / "runs" / (
        "footprint_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(parents=True)

    rows = []

    for hours in [.5, 1, 2, 4, 8]:
        for grid in [.2, .4, .6, .8, 1.0]:
            r = estimate_footprint({
                **p,
                "mission_hours": hours,
                "processing_hours": hours,
                "grid_kg_co2e_kwh": grid
            })

            rows.append({
                "mission_hours": hours,
                "grid_factor": grid,
                "energy_kwh": r["total_allocated_energy_kwh"],
                "emissions_kg_co2e":
                    r["total_allocated_emissions_kg_co2e"]
            })

    sensitivity = pd.DataFrame(rows)

    sensitivity.to_csv(
        output / "footprint_sensitivity.csv", index=False
    )

    pd.DataFrame([
        {
            "parameter": key,
            "value": value,
            "source": "Illustrative engineering assumption",
            "verified": False
        }
        for key, value in p.items()
    ]).to_csv(
        output / "footprint_parameters.csv", index=False
    )

    components = {
        "Propulsion": result["propulsion_kwh"],
        "Camera": result["camera_kwh"],
        "Lighting": result["lighting_kwh"],
        "Electronics": result["electronics_kwh"],
        "Charging loss": result["charging_loss_kwh"],
        "AI computing": result["ai_computing_energy_kwh"],
        "Allocated training":
            result["allocated_training_energy_kwh"]
    }

    pd.DataFrame([
        {"component": key, "energy_kwh": value}
        for key, value in components.items()
    ]).to_csv(
        output / "energy_breakdown.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(list(components), list(components.values()))
    ax.set_xlabel("Energy (kWh)")
    ax.set_title("Illustrative OCEAN-NET energy footprint")
    fig.tight_layout()
    fig.savefig(output / "energy_breakdown.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    for grid, group in sensitivity.groupby("grid_factor"):
        ax.plot(
            group["mission_hours"],
            group["emissions_kg_co2e"],
            marker="o",
            label=f"{grid:g} kg CO2e/kWh"
        )

    ax.set_xlabel("Mission duration (hours)")
    ax.set_ylabel("Allocated emissions (kg CO2e)")
    ax.set_title("Operational footprint sensitivity")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "footprint_sensitivity.png", dpi=180)
    plt.close(fig)

    (output / "footprint_estimate.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    (output / "conditional_benefits.json").write_text(
        json.dumps(comparison, indent=2, allow_nan=False)
    )

    receipt = {
        "completed": True,
        "mathematical_validation": "PASS",
        "sensitivity_scenarios": len(rows),
        "hardware_power_measured": False,
        "electricity_factor_verified": False,
        "training_energy_measured": False,
        "embodied_emissions_included": False,
        "transport_emissions_included": False,
        "conservation_intervention_emissions_included": False,
        "full_lifecycle_assessment": False,
        "net_climate_benefit_verified": False
    }

    (output / "footprint_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n--- ENERGY AND EMISSIONS ---")

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key:42s}: {value:.6f}")

    print("\n--- CONDITIONAL BENEFIT COMPARISON ---")
    print(json.dumps(comparison, indent=2))

    print("\n" + "=" * 65)
    print("ENVIRONMENTAL FOOTPRINT ENGINE COMPLETED")
    print("Energy calculation: PASS")
    print("Carbon footprint calculation: PASS")
    print("Training energy allocation: PASS")
    print("Sensitivity scenarios:", len(rows))
    print("Estimate status: ILLUSTRATIVE SCENARIO")
    print("Measured hardware power: NO")
    print("Verified net climate benefit: NO")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
