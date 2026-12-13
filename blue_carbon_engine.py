from pathlib import Path
from datetime import datetime
import argparse
import json
import math

import pandas as pd

ROOT = Path(__file__).resolve().parent

CO2_FACTOR = 44 / 12

# Illustrative parameters for software testing only.
# Replace with documented site-specific or literature values.
DEFAULT_PARAMETERS = {
    "aboveground_biomass_kg_m2": 0.15,
    "belowground_biomass_kg_m2": 0.35,
    "aboveground_carbon_fraction": 0.35,
    "belowground_carbon_fraction": 0.35,
    "sediment_depth_m": 0.30,
    "sediment_dry_bulk_density_kg_m3": 1000.0,
    "sediment_organic_carbon_fraction": 0.01,
    "annual_sequestration_kg_c_m2": 0.08
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(area, coverage, parameters):
    require(
        math.isfinite(area) and area > 0,
        "Survey area must be positive"
    )

    require(
        math.isfinite(coverage) and 0 <= coverage <= 100,
        "Coverage must be between 0 and 100"
    )

    for key in DEFAULT_PARAMETERS:
        require(key in parameters, f"Missing parameter: {key}")

        value = parameters[key]

        require(
            isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0,
            f"Invalid parameter: {key}"
        )

        if "fraction" in key:
            require(value <= 1, f"Invalid fraction: {key}")


def estimate_carbon(
    survey_area_m2,
    coverage_percent,
    parameters=None
):
    p = dict(
        DEFAULT_PARAMETERS if parameters is None else parameters
    )

    validate(survey_area_m2, coverage_percent, p)

    habitat_area = survey_area_m2 * coverage_percent / 100

    aboveground = (
        habitat_area
        * p["aboveground_biomass_kg_m2"]
        * p["aboveground_carbon_fraction"]
    )

    belowground = (
        habitat_area
        * p["belowground_biomass_kg_m2"]
        * p["belowground_carbon_fraction"]
    )

    sediment = (
        habitat_area
        * p["sediment_depth_m"]
        * p["sediment_dry_bulk_density_kg_m3"]
        * p["sediment_organic_carbon_fraction"]
    )

    biomass = aboveground + belowground
    total = biomass + sediment

    annual = (
        habitat_area
        * p["annual_sequestration_kg_c_m2"]
    )

    return {
        "survey_area_m2": survey_area_m2,
        "coverage_percent": coverage_percent,
        "estimated_seagrass_area_m2": habitat_area,

        "aboveground_carbon_kg_c": aboveground,
        "belowground_carbon_kg_c": belowground,
        "biomass_carbon_kg_c": biomass,
        "sediment_carbon_kg_c": sediment,

        "total_carbon_kg_c": total,
        "total_carbon_t_c": total / 1000,

        "stock_co2_equivalent_kg": total * CO2_FACTOR,
        "stock_co2_equivalent_t": total * CO2_FACTOR / 1000,

        "annual_sequestration_kg_c": annual,
        "annual_sequestration_t_c": annual / 1000,

        "annual_sequestration_kg_co2e": annual * CO2_FACTOR,
        "annual_sequestration_t_co2e": annual * CO2_FACTOR / 1000,

        "biomass_share_percent":
            biomass / total * 100 if total else None,

        "sediment_share_percent":
            sediment / total * 100 if total else None,

        "carbon_density_kg_c_m2":
            total / habitat_area if habitat_area else None,

        "parameters": p,

        "estimate_status": "illustrative_scenario",
        "parameter_sources_verified": False,
        "physical_calibration_verified": False,
        "field_accuracy_verified": False,
        "uncertainty_quantified": False,
        "verified_carbon_credits": False
    }


def estimate_from_observation(observation):
    # Prevent uncalibrated AI coverage from becoming
    # a claimed real-world carbon measurement.

    return {
        "coverage_percent":
            observation.get("seagrass_coverage_percent"),

        "carbon_stock_kg_c": None,
        "annual_sequestration_kg_c": None,
        "carbon_ready": False,

        "status": "CALIBRATION_REQUIRED",

        "reason": (
            "Image coverage alone cannot establish physical "
            "habitat area or verified carbon stock."
        )
    }


def self_test():
    zero = estimate_carbon(100, 0)
    half = estimate_carbon(100, 50)
    full = estimate_carbon(100, 100)
    double = estimate_carbon(200, 50)

    assert zero["total_carbon_kg_c"] == 0
    assert zero["annual_sequestration_kg_c"] == 0

    assert half["estimated_seagrass_area_m2"] == 50

    assert math.isclose(
        full["total_carbon_kg_c"],
        2 * half["total_carbon_kg_c"]
    )

    assert math.isclose(
        double["total_carbon_kg_c"],
        full["total_carbon_kg_c"]
    )

    assert math.isclose(
        half["total_carbon_kg_c"],
        half["aboveground_carbon_kg_c"]
        + half["belowground_carbon_kg_c"]
        + half["sediment_carbon_kg_c"]
    )

    assert math.isclose(
        half["stock_co2_equivalent_kg"],
        half["total_carbon_kg_c"] * 44 / 12
    )

    assert math.isclose(
        half["total_carbon_kg_c"], 158.75
    )

    assert math.isclose(
        half["annual_sequestration_kg_c"], 4.0
    )

    for area, coverage in [
        (-1, 50), (0, 50), (100, -1), (100, 101)
    ]:
        try:
            estimate_carbon(area, coverage)
        except ValueError:
            continue

        raise AssertionError("Invalid input accepted")

    blocked = estimate_from_observation({
        "seagrass_coverage_percent": 35.78
    })

    assert blocked["carbon_stock_kg_c"] is None
    assert blocked["carbon_ready"] is False

    print("Mathematical validation: PASS")
    print("Zero coverage test: PASS")
    print("Area scaling test: PASS")
    print("Carbon pool consistency: PASS")
    print("CO2 conversion test: PASS")
    print("Invalid input rejection: PASS")
    print("Uncalibrated observation protection: PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--area", type=float, default=100
    )

    parser.add_argument(
        "--coverage", type=float, default=50
    )

    args = parser.parse_args()

    print("=" * 65)
    print("OCEAN-NET — BLUE CARBON ESTIMATION ENGINE")
    print("=" * 65)

    self_test()

    output = ROOT / "runs" / (
        "blue_carbon_" + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(parents=True)

    result = estimate_carbon(
        args.area, args.coverage
    )

    scenarios = []

    for coverage in [0, 10, 25, 50, 75, 100]:
        r = estimate_carbon(args.area, coverage)

        scenarios.append({
            k: v for k, v in r.items()
            if k != "parameters"
        })

    pd.DataFrame(scenarios).to_csv(
        output / "coverage_scenarios.csv",
        index=False
    )

    (output / "carbon_estimate.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    parameter_rows = [
        {
            "parameter": key,
            "value": value,
            "source": "Illustrative software test value",
            "verified": False
        }
        for key, value in DEFAULT_PARAMETERS.items()
    ]

    pd.DataFrame(parameter_rows).to_csv(
        output / "carbon_parameters.csv",
        index=False
    )

    integrations = sorted(
        (ROOT / "runs").glob("habitat_integration_*")
    )

    blocked_rows = []

    if integrations:
        latest = integrations[-1]

        for path in sorted(
            latest.glob("observation_*.json")
        ):
            observation = json.loads(
                path.read_text()
            )["metrics"]

            blocked_rows.append({
                "image": observation.get("image"),
                **estimate_from_observation(observation)
            })

    pd.DataFrame(blocked_rows).to_csv(
        output / "field_calibration_status.csv",
        index=False
    )

    print("\n--- CARBON ESTIMATION ---")

    for key, value in result.items():
        if isinstance(value, float):
            print(f"{key:42s}: {value:.6f}")

    print("\n--- COVERAGE SCENARIOS ---")

    print(pd.DataFrame(scenarios)[[
        "coverage_percent",
        "estimated_seagrass_area_m2",
        "total_carbon_kg_c",
        "stock_co2_equivalent_kg",
        "annual_sequestration_kg_c"
    ]].to_string(index=False))

    receipt = {
        "completed": True,
        "mathematical_validation": "PASS",
        "carbon_pools": 3,
        "scenario_count": len(scenarios),
        "uncalibrated_observations_blocked":
            len(blocked_rows),
        "parameters_verified": False,
        "physical_calibration_verified": False,
        "real_field_carbon_estimated": False,
        "monte_carlo_completed": False
    }

    (output / "carbon_receipt.json").write_text(
        json.dumps(receipt, indent=2)
    )

    print("\n" + "=" * 65)
    print("BLUE CARBON ENGINE COMPLETED")
    print("Mathematical validation: PASS")
    print("Carbon pools: 3")
    print("Carbon stock calculation: ENABLED")
    print("Annual sequestration calculation: ENABLED")
    print("Estimate status: ILLUSTRATIVE SCENARIO")
    print("Physical calibration: NOT VERIFIED")
    print("Output:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
