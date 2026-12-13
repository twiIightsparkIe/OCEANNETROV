from pathlib import Path
import json
import math

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from mission_control import (
    render_mission_control,
    render_mission_history,
    render_zone_table,
    load_engine,
    mission,
    summarize,
    stop_mission,
    mission_pdf,
    export_panel
)

from blue_carbon_engine import estimate_carbon

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"

st.set_page_config(
    page_title="OCEAN-NET",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #071521;
}
[data-testid="stSidebar"] {
    background-color: #0B2030;
}
[data-testid="stMetric"] {
    background-color: #102737;
    border: 1px solid #23495B;
    border-radius: 12px;
    padding: 16px;
}
h1, h2, h3 {
    color: #D9F7FF;
}
</style>
""", unsafe_allow_html=True)


def latest_run(prefix):
    paths = sorted(
        [p for p in RUNS.glob(prefix + "*")
         if p.is_dir()],
        reverse=True
    )
    return paths[0] if paths else None


def show_csv(path):
    try:
        df = pd.read_csv(path)
        st.caption(path.name)
        st.dataframe(df, use_container_width=True)
        return df
    except Exception as exc:
        st.warning(str(exc))
        return None


def show_evidence(directory):
    if directory is None or not directory.exists():
        st.info("Evidence directory unavailable.")
        return

    st.caption(str(directory.relative_to(ROOT)))

    for file in sorted(directory.glob("*.csv")):
        if any(x in file.name for x in [
            "summary", "metrics", "comparison",
            "sensitivity", "convergence", "ablation",
            "stability", "scenario", "pareto", "bootstrap"
        ]) and "per_image" not in file.name:
            with st.expander(file.name):
                show_csv(file)

    for file in sorted(directory.glob("*.png")):
        with st.expander(file.name):
            st.image(str(file))

    for file in sorted(directory.glob("*.json")):
        if any(x in file.name for x in [
            "summary", "receipt", "config",
            "protocol", "comparison"
        ]):
            with st.expander(file.name):
                try:
                    st.json(json.loads(file.read_text()))
                except Exception as exc:
                    st.warning(str(exc))


def metrics(data, keys):
    cols = st.columns(min(3, len(keys)))

    for i, (key, label, unit) in enumerate(keys):
        value = data.get(key)

        display = (
            "Unavailable" if value is None
            else f"{value:,.3f} {unit}"
        )

        cols[i % len(cols)].metric(label, display)


def scenario_inputs(prefix):
    a, b = st.columns(2)

    area = a.number_input(
        "Survey area (m²)",
        min_value=0.001,
        value=100.0,
        key=prefix + "_area"
    )

    coverage = b.slider(
        "Seagrass coverage (%)",
        0.0, 100.0, 50.0,
        key=prefix + "_coverage"
    )

    return area, coverage



def carbon_warning():
    st.warning(
        "Illustrative modelling only. "
        "Physical area calibration, representative coverage, "
        "ecological coefficients and field carbon stock "
        "have not been independently verified."
    )


def overview():
    st.title("OCEAN-NET")
    st.subheader("Marine Intelligence Command Center")

    st.markdown(
        "AI-powered underwater habitat monitoring, "
        "blue carbon modelling and environmental analytics."
    )

    cols = st.columns(4)
    cols[0].metric("Coral classes", 7)
    cols[1].metric("Carbon pools", 3)
    cols[2].metric("Monte Carlo simulations", "10,000")
    cols[3].metric("Mission input modes", 2)

    st.subheader("System architecture")

    st.code("""
USB Camera OR Uploaded Video
             |
             v
      Habitat AI Engine
       /            \
Coral Detection   Seagrass Segmentation
       \            /
        Habitat Analytics
                |
         Survey Zone Model
                |
         Blue Carbon Engine
                |
   Conservation / Uncertainty / Footprint
                |
       Dashboard and Reports
    """, language="text")

    st.info(
        "Arduino Mega operates independently through "
        "its existing control protocol. OCEAN-NET "
        "does not send robot control commands."
    )

    st.subheader("Model evaluation")

    a, b = st.columns(2)

    a.metric(
        "External coral micro F1",
        "42.06%"
    )
    a.caption(
        "226 images, 251 annotated objects. "
        "External diagnostic evaluation."
    )

    b.metric(
        "External seagrass coverage MAE",
        "24.70 pp"
    )
    b.caption(
        "1,204 images. Substantial external-domain error."
    )

    st.warning(
        "Research validation status: experimental prototype. "
        "Independent field accuracy and carbon estimates "
        "are not yet verified."
    )


def image_analyzer():
    st.title("Image Analyzer")

    mode = st.selectbox(
        "AI inference mode",
        ["accurate", "fast"]
    )

    uploaded = st.file_uploader(
        "Upload underwater image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded is None:
        return

    frame = cv2.imdecode(
        np.frombuffer(uploaded.getbuffer(), np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        st.error("Invalid image.")
        return

    st.image(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        caption="Original image",
        width=600
    )

    import hashlib
    image_signature = (
        hashlib.sha256(uploaded.getbuffer()).hexdigest(),
        str(mode)
    )
    if st.session_state.get("image_signature") != image_signature:
        st.session_state.pop("image_analysis", None)
        st.session_state["image_signature"] = image_signature
    
    if st.button("Analyze image", type="primary"):
        try:
            with st.spinner("Running habitat AI..."):
                engine = load_engine(mode)
                result, predictions, mask = engine.analyze(frame)

                from habitat_engine import visualize

                preview = visualize(
                    frame, result, predictions, mask
                )

                st.session_state.image_analysis = (
                    result, predictions, mask, preview
                )
        except Exception as exc:
            st.exception(exc)

    if "image_analysis" in st.session_state:
        result, predictions, mask, preview = (
            st.session_state.image_analysis
        )

        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            caption="AI habitat analysis"
        )

        metrics(result, [
            ("coral_detection_count", "Coral detections", ""),
            ("seagrass_coverage_percent", "Coverage", "%"),
            ("combined_analysis_ms", "Latency", "ms"),
            ("detected_morphology_richness", "Richness", ""),
            ("morphology_shannon_index", "Shannon index", "")
        ])

        st.image(
            mask.astype(np.uint8) * 255,
            caption="Predicted seagrass mask",
            width=350
        )

        st.json(result)

        if predictions:
            st.dataframe(pd.DataFrame(predictions))

        ok, encoded = cv2.imencode(".jpg", preview)

        if ok:
            st.download_button(
                "Download analyzed image",
                encoded.tobytes(),
                "ocean_net_analysis.jpg",
                "image/jpeg"
            )

        st.download_button(
            "Download analysis JSON",
            json.dumps(result, indent=2, default=str),
            "image_analysis.json",
            "application/json"
        )


def coral_intelligence():
    st.title("Coral Intelligence")

    st.caption(
        "Morphology detection, not verified species "
        "identification or unique colony counting."
    )

    st.subheader("Current mission")

    summary = summarize(mission())
    counts = summary.get("coral_class_counts", {})

    if counts:
        df = pd.DataFrame({
            "Morphology": list(counts),
            "Observations": list(counts.values())
        })

        st.plotly_chart(
            px.bar(
                df, x="Morphology", y="Observations",
                color="Morphology",
                template="plotly_dark"
            )
        )
    else:
        st.info("No mission observations yet.")

    st.subheader("Locked coral model")
    show_evidence(RUNS / "coral_v3_locked")

    st.subheader("External coral evaluation")
    show_evidence(
        RUNS / "external_coral_v3_evaluation"
    )


def seagrass_intelligence():
    st.title("Seagrass Intelligence")

    rows = mission()["rows"]

    if rows:
        df = pd.DataFrame(rows)

        st.plotly_chart(
            px.line(
                df,
                x="timestamp_seconds",
                y="coverage_percent",
                title="Mission coverage timeline",
                template="plotly_dark"
            )
        )

        st.dataframe(df)

    st.subheader("Locked segmentation model")
    show_evidence(RUNS / "seagrass_v4_locked")

    st.subheader("External evaluation")
    show_evidence(
        RUNS / "external_seagrass_evaluation_full"
    )

    st.warning(
        "Predicted pixel coverage is not automatically "
        "equivalent to calibrated seabed area. "
        "False-positive seagrass masks remain possible."
    )



def ecological_inputs(prefix):
    from blue_carbon_engine import DEFAULT_PARAMETERS

    parameters = {}

    with st.expander("Adjust ecological parameters"):
        st.caption(
            "Illustrative ecological coefficients. "
            "Fractions range from 0 to 1."
        )

        cols = st.columns(2)

        for i, (name, value) in enumerate(
            DEFAULT_PARAMETERS.items()
        ):
            options = {}

            if "fraction" in name:
                options["max_value"] = 1.0

            parameters[name] = cols[i % 2].number_input(
                name.replace("_", " ").title(),
                min_value=0.0,
                value=float(value),
                format="%.5f",
                key=prefix + "_" + name,
                **options
            )

    return parameters


def environmental_export(name, result):
    st.session_state.setdefault(
        "research_scenarios", {}
    )[name] = result

    st.download_button(
        "Download scenario JSON",
        json.dumps(result, indent=2, default=str),
        name + ".json",
        "application/json",
        key=name + "_export",
        on_click="ignore"
    )


def blue_carbon():
    st.title("Blue Carbon Intelligence")
    carbon_warning()

    area, coverage = scenario_inputs("blue")
    parameters = ecological_inputs("blue")

    r = estimate_carbon(
        area, coverage, parameters
    )

    a, b, c = st.columns(3)

    a.metric(
        "Estimated habitat area",
        f"{r['estimated_seagrass_area_m2']:.3f} m²"
    )

    b.metric(
        "Total carbon stock",
        f"{r['total_carbon_kg_c']:.3f} kg C"
    )

    c.metric(
        "Stock CO2 equivalent",
        f"{r['stock_co2_equivalent_kg']:.3f} kg"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Annual sequestration",
        f"{r['annual_sequestration_kg_co2e']:.3f} kg CO2e/yr"
    )

    b.metric(
        "Carbon density",
        f"{r['carbon_density_kg_c_m2']:.3f} kg C/m²"
        if r["carbon_density_kg_c_m2"] is not None
        else "Unavailable"
    )

    c.metric(
        "Sediment carbon share",
        f"{r['sediment_share_percent']:.2f}%"
        if r["sediment_share_percent"] is not None
        else "Unavailable"
    )

    pools = pd.DataFrame({
        "Carbon pool": [
            "Aboveground biomass",
            "Belowground biomass",
            "Sediment"
        ],
        "Carbon stock (kg C)": [
            r["aboveground_carbon_kg_c"],
            r["belowground_carbon_kg_c"],
            r["sediment_carbon_kg_c"]
        ]
    })

    if r["total_carbon_kg_c"] > 0:
        st.plotly_chart(px.pie(
            pools,
            names="Carbon pool",
            values="Carbon stock (kg C)",
            hole=.5,
            template="plotly_dark"
        ))

    st.dataframe(pools)

    sensitivity = pd.DataFrame([
        {
            "Coverage (%)": float(c),
            "Carbon stock (kg C)": estimate_carbon(
                area, float(c), parameters
            )["total_carbon_kg_c"]
        }
        for c in np.linspace(0, 100, 21)
    ])

    st.plotly_chart(px.line(
        sensitivity,
        x="Coverage (%)",
        y="Carbon stock (kg C)",
        template="plotly_dark",
        title="Coverage sensitivity"
    ))

    with st.expander("Detailed carbon accounting"):
        st.json(r)

    environmental_export("blue_carbon_scenario", r)

    st.subheader("Original research evidence")
    show_evidence(latest_run("blue_carbon_20"))



def conservation():
    from carbon_scenarios import (
        degradation,
        conservation as calculate_conservation
    )

    st.title("Conservation Intelligence")
    carbon_warning()

    area, coverage = scenario_inputs("conservation")
    parameters = ecological_inputs("conservation")

    stock = estimate_carbon(
        area, coverage, parameters
    )

    loss = st.slider(
        "Business-as-usual habitat loss (%)",
        0, 100, 30
    ) / 100

    release = st.slider(
        "Affected carbon release (%)",
        0, 100, 50
    ) / 100

    effect = st.slider(
        "Assumed conservation effectiveness (%)",
        0, 100, 50
    ) / 100

    d = degradation(stock, loss, release)

    c = calculate_conservation(
        stock, loss, effect, release
    )

    a, b, k = st.columns(3)

    a.metric(
        "Habitat loss",
        f"{d['lost_habitat_m2']:.3f} m²"
    )

    b.metric(
        "Carbon at risk",
        f"{d['carbon_stock_at_risk_kg_c']:.3f} kg C"
    )

    k.metric(
        "Potential emissions",
        f"{d['potential_emissions_kg_co2e']:.3f} kg CO2e"
    )

    a, b, k = st.columns(3)

    a.metric(
        "Potential protected habitat",
        f"{c['avoided_habitat_loss_m2']:.3f} m²"
    )

    b.metric(
        "Potential protected carbon",
        f"{c['carbon_stock_protected_kg_c']:.3f} kg C"
    )

    k.metric(
        "Potential avoided emissions",
        f"{c['potential_avoided_emissions_kg_co2e']:.3f} kg CO2e"
    )

    st.metric(
        "Preserved annual sequestration",
        f"{c['preserved_annual_sequestration_kg_co2e']:.3f} kg CO2e/yr"
    )

    comparison = pd.DataFrame({
        "Scenario": [
            "Business as usual",
            "Conservation"
        ],
        "Potential emissions (kg CO2e)": [
            c["bau_potential_emissions_kg_co2e"],
            c["conservation_potential_emissions_kg_co2e"]
        ]
    })

    st.plotly_chart(px.bar(
        comparison,
        x="Scenario",
        y="Potential emissions (kg CO2e)",
        color="Scenario",
        template="plotly_dark"
    ))

    sensitivity = pd.DataFrame([
        calculate_conservation(
            stock, loss, float(e), release
        )
        for e in np.linspace(0, 1, 21)
    ])

    st.plotly_chart(px.line(
        sensitivity,
        x="conservation_effectiveness_percent",
        y="potential_avoided_emissions_kg_co2e",
        template="plotly_dark",
        title="Conservation effectiveness sensitivity"
    ))

    result = {
        "baseline": stock,
        "degradation": d,
        "conservation": c,
        "causal_impact_verified": False
    }

    with st.expander("Detailed scenario accounting"):
        st.json(result)

    environmental_export(
        "conservation_scenario", result
    )

    st.warning(
        "Conditional scenarios, not measured "
        "conservation impact."
    )

    st.subheader("Original research evidence")
    show_evidence(latest_run("carbon_scenarios_20"))



def uncertainty():
    from uncertainty_engine import RANGES, simulate
    from uncertainty_engine import summarize as mc_summary

    st.title("Monte Carlo Uncertainty")
    carbon_warning()

    st.caption(
        "13 independent triangular distributions "
        "and 16 environmental output metrics."
    )

    with st.form("monte_carlo_full"):
        ranges = {}

        for name, values in RANGES.items():
            st.markdown(
                "**" + name.replace("_", " ").title() + "**"
            )

            cols = st.columns(3)
            options = {}

            if name == "coverage_percent":
                options["max_value"] = 100.0

            if "fraction" in name or name == "conservation_effectiveness":
                options["max_value"] = 1.0

            ranges[name] = tuple(
                cols[i].number_input(
                    label,
                    min_value=0.0,
                    value=float(value),
                    format="%.5f",
                    key=f"mc_{name}_{i}",
                    **options
                )
                for i, (label, value) in enumerate(
                    zip(
                        ["Minimum", "Most likely", "Maximum"],
                        values
                    )
                )
            )

        n = st.selectbox(
            "Simulation count",
            [1000, 5000, 10000, 20000],
            index=2
        )

        seed = int(st.number_input(
            "Random seed", min_value=0, value=42
        ))

        run = st.form_submit_button(
            "Run Monte Carlo simulation",
            type="primary"
        )

    if run:
        st.session_state.pop("mc_full", None)

        try:
            with st.spinner("Running uncertainty analysis..."):
                x, y = simulate(n, seed, ranges)

                st.session_state.mc_full = {
                    "x": x,
                    "y": y,
                    "summary": mc_summary(y),
                    "ranges": ranges,
                    "seed": seed,
                    "n": n
                }

        except ValueError as exc:
            st.error(str(exc))
            return

    result = st.session_state.get("mc_full")

    if result:
        x = result["x"]
        y = result["y"]
        summary = result["summary"]

        st.success(
            f"{len(y):,} simulations completed"
            " | 13 inputs | 16 outputs"
        )

        st.caption(
            "Results correspond to the last submitted simulation."
        )

        metric = st.selectbox(
            "Environmental output",
            list(y.columns),
            index=list(y.columns).index(
                "total_carbon_kg_c"
            )
        )

        v = y[metric]

        a, b, c = st.columns(3)

        a.metric("Mean", f"{v.mean():,.4f}")
        b.metric("2.5th percentile", f"{v.quantile(.025):,.4f}")
        c.metric("97.5th percentile", f"{v.quantile(.975):,.4f}")

        st.plotly_chart(px.histogram(
            y, x=metric, nbins=60,
            template="plotly_dark",
            title="Monte Carlo distribution"
        ))

        corr = x.apply(
            lambda col: col.corr(v, method="spearman")
            if col.nunique() > 1 and v.nunique() > 1
            else np.nan
        ).dropna()

        sensitivity = pd.DataFrame({
            "Parameter": corr.index,
            "Spearman rho": corr.values
        })

        if not sensitivity.empty:
            sensitivity["Magnitude"] = (
                sensitivity["Spearman rho"].abs()
            )

            sensitivity = sensitivity.sort_values(
                "Magnitude"
            )

            st.plotly_chart(px.bar(
                sensitivity,
                x="Spearman rho",
                y="Parameter",
                orientation="h",
                template="plotly_dark",
                title="Parameter sensitivity"
            ))

        sizes = sorted(set(
            [min(k, len(v))
             for k in [100, 500, 1000, 5000, 10000]]
            + [len(v)]
        ))

        convergence = pd.DataFrame([
            {
                "Simulations": k,
                "Mean": v.iloc[:k].mean()
            }
            for k in sizes
        ])

        st.plotly_chart(px.line(
            convergence,
            x="Simulations",
            y="Mean",
            markers=True,
            template="plotly_dark",
            title="Numerical convergence"
        ))

        st.subheader("All 16 environmental outputs")
        st.dataframe(summary)

        samples = pd.concat([x, y], axis=1)

        for label, df, filename in [
            ("All simulations", samples, "monte_carlo_full.csv"),
            ("Summary", summary, "uncertainty_summary.csv"),
            ("Sensitivity", sensitivity, "sensitivity.csv"),
            ("Convergence", convergence, "convergence.csv")
        ]:
            st.download_button(
                "Download " + label,
                df.to_csv(index=False),
                filename,
                "text/csv",
                key="mc_export_" + filename,
                on_click="ignore"
            )

        metadata = {
            "ranges": result["ranges"],
            "seed": result["seed"],
            "simulation_count": result["n"],
            "selected_metric": metric,
            "field_uncertainty_verified": False
        }

        st.download_button(
            "Download simulation configuration",
            json.dumps(metadata, indent=2),
            "monte_carlo_config.json",
            "application/json",
            on_click="ignore"
        )

    st.warning(
        "Conditional simulation intervals, "
        "not empirical field confidence intervals."
    )

    st.subheader("Original research evidence")
    show_evidence(latest_run("uncertainty_20"))



def footprint():
    from footprint_engine import (
        estimate_footprint,
        compare_benefits
    )

    st.title("Environmental Footprint")

    st.caption(
        "Operational energy and allocated AI training "
        "emissions under explicit accounting assumptions."
    )

    mode = st.radio(
        "Energy accounting mode",
        [
            "Topside power supply",
            "Battery charging",
            "Recorded wall energy"
        ]
    )

    a, b = st.columns(2)

    duration = a.number_input(
        "Mission duration (hours)",
        min_value=0.0, value=1.0
    )

    processing = b.number_input(
        "AI processing duration (hours)",
        min_value=0.0, value=1.0
    )

    computer = st.number_input(
        "Assumed computer power (W)",
        min_value=0.0, value=35.0
    )

    factor = st.number_input(
        "Electricity emission factor (kg CO2e/kWh)",
        min_value=0.0, value=.8
    )

    with st.expander("AI training energy allocation"):
        training_hours = st.number_input(
            "Training hours",
            min_value=0.0, value=10.0
        )

        training_power = st.number_input(
            "Average training power (W)",
            min_value=0.0, value=40.0
        )

        allocated_missions = st.number_input(
            "Number of allocated missions",
            min_value=1, value=100
        )

    parameters = {
        "mission_hours": duration,
        "computer_w": computer,
        "processing_hours": processing,
        "grid_kg_co2e_kwh": factor,
        "training_hours": training_hours,
        "training_power_w": training_power,
        "allocated_missions": allocated_missions
    }

    if mode == "Recorded wall energy":
        wall = st.number_input(
            "Recorded ROV electricity (kWh)",
            min_value=0.0, value=0.0
        )

        st.caption(
            "Exclude computer electricity already "
            "counted separately below."
        )

        parameters.update({
            "propulsion_w": 0.0,
            "camera_w": 0.0,
            "lighting_w": 0.0,
            "electronics_w": 0.0,
            "charging_efficiency": 1.0
        })

        base = estimate_footprint(parameters)

        component_energy = None
        input_energy = wall
        losses = None

    else:
        with st.expander(
            "Nominal component power assumptions",
            expanded=True
        ):
            propulsion = st.number_input(
                "Average propulsion consumption (W)",
                min_value=0.0, value=72.0
            )

            controller = st.number_input(
                "Controller consumption (W)",
                min_value=0.0, value=2.5
            )

            sensors = st.number_input(
                "Sensor consumption (W)",
                min_value=0.0, value=2.5
            )

            camera = st.number_input(
                "Camera consumption (W)",
                min_value=0.0, value=2.5
            )

            lighting = st.number_input(
                "Lighting consumption (W)",
                min_value=0.0, value=6.0
            )

            efficiency = st.slider(
                "Assumed supply efficiency (%)"
                if mode == "Topside power supply"
                else "Assumed charging efficiency (%)",
                1, 100, 85
            ) / 100

        parameters.update({
            "propulsion_w": propulsion,
            "camera_w": camera,
            "lighting_w": lighting,
            "electronics_w": controller + sensors,
            "charging_efficiency": efficiency
        })

        base = estimate_footprint(parameters)

        component_energy = base["rov_battery_energy_kwh"]
        input_energy = base["rov_charging_energy_kwh"]
        losses = input_energy - component_energy

    computing = base["ai_computing_energy_kwh"]
    training = base["allocated_training_energy_kwh"]

    operational = input_energy + computing
    total = operational + training
    emissions = total * factor

    result = {
        "power_accounting_mode": mode,
        "component_energy_kwh": component_energy,
        "rov_input_energy_kwh": input_energy,
        "conversion_losses_kwh": losses,
        "ai_computing_energy_kwh": computing,
        "allocated_training_energy_kwh": training,
        "operational_energy_kwh": operational,
        "total_allocated_energy_kwh": total,
        "operational_emissions_kg_co2e":
            operational * factor,
        "total_allocated_emissions_kg_co2e":
            emissions,
        "parameters": parameters,
        "hardware_power_verified": False,
        "grid_factor_verified": False,
        "full_lifecycle_assessment": False
    }

    a, b, c = st.columns(3)

    a.metric(
        "ROV electricity",
        f"{input_energy:.4f} kWh"
    )

    b.metric(
        "Total allocated electricity",
        f"{total:.4f} kWh"
    )

    c.metric(
        "Estimated emissions",
        f"{emissions:.4f} kg CO2e"
    )

    df = pd.DataFrame({
        "Component": [
            "ROV electricity",
            "AI computing",
            "Allocated training"
        ],
        "Energy (kWh)": [
            input_energy,
            computing,
            training
        ]
    })

    st.plotly_chart(px.bar(
        df,
        x="Component",
        y="Energy (kWh)",
        color="Component",
        template="plotly_dark"
    ))

    st.subheader("Conditional environmental comparison")

    avoided = st.number_input(
        "Hypothetical avoided emissions (kg CO2e)",
        min_value=0.0,
        value=43.65625
    )

    difference = avoided - emissions

    result.update({
        "hypothetical_avoided_emissions_kg_co2e":
            avoided,
        "conditional_difference_kg_co2e":
            difference,
        "conditional_ratio":
            avoided / emissions if emissions > 0 else None,
        "net_climate_benefit_verified": False
    })

    a, b = st.columns(2)

    a.metric(
        "Conditional arithmetic difference",
        f"{difference:.4f} kg CO2e"
    )

    b.metric(
        "Conditional benefit-to-footprint ratio",
        f"{avoided / emissions:.2f}"
        if emissions > 0 else "Unavailable"
    )

    st.warning(
        "Nominal estimates are not measured consumption. "
        "The comparison does not establish net climate "
        "benefit without aligned time horizons and "
        "system boundaries."
    )

    with st.expander("Detailed energy accounting"):
        st.json(result)

    environmental_export("footprint_scenario", result)

    st.download_button(
        "Download energy breakdown",
        df.to_csv(index=False),
        "energy_breakdown.csv",
        "text/csv",
        on_click="ignore"
    )

    st.subheader("Original footprint research evidence")
    show_evidence(latest_run("footprint_20"))



def evaluation():
    st.title("Model Evaluation and Ablation")

    directories = {
        "Coral locked model":
            RUNS / "coral_v3_locked",
        "Seagrass locked model":
            RUNS / "seagrass_v4_locked",
        "External coral":
            RUNS / "external_coral_v3_evaluation",
        "External seagrass":
            RUNS / "external_seagrass_evaluation_full",
        "Coral ablation":
            latest_run("coral_v3_ablation_20"),
        "Habitat integration":
            latest_run("habitat_integration_20")
    }

    name = st.selectbox(
        "Evaluation experiment",
        list(directories)
    )

    show_evidence(directories[name])

    st.warning(
        "External diagnostic evaluation is not "
        "independent blind field validation."
    )


def reports():
    st.title("Research Reports")

    m = mission()

    if m["output"] and m["status"] not in [
        "running", "paused"
    ]:
        export_panel(
            summarize(m), m["output"], "reports"
        )
    else:
        st.info(
            "Previous mission reports are available "
            "in Mission History."
        )

    st.subheader("Interactive research scenarios")

    scenarios = dict(st.session_state.get(
        "research_scenarios", {}
    ))

    mc = st.session_state.get("mc_full")

    if mc:
        scenarios["uncertainty"] = {
            "simulation_count": mc["n"],
            "seed": mc["seed"],
            "ranges": mc["ranges"],
            "summary": json.loads(
                mc["summary"].to_json(orient="records")
            ),
            "field_uncertainty_verified": False
        }

    if scenarios:
        st.write("Available scenarios:")

        for name in scenarios:
            st.write(name.replace("_", " ").title())

        st.download_button(
            "Download combined research scenarios",
            json.dumps(
                scenarios,
                indent=2,
                default=str
            ),
            "ocean_net_research_scenarios.json",
            "application/json",
            on_click="ignore"
        )

    else:
        st.info(
            "Open the environmental analysis pages "
            "and run simulations to populate this export."
        )

    st.subheader("Research evidence")

    for name, prefix in [
        ("Habitat integration", "habitat_integration_20"),
        ("Blue carbon", "blue_carbon_20"),
        ("Conservation", "carbon_scenarios_20"),
        ("Uncertainty", "uncertainty_20"),
        ("Environmental footprint", "footprint_20")
    ]:
        with st.expander(name):
            show_evidence(latest_run(prefix))



# SIDEBAR

st.sidebar.title("🌊 OCEAN-NET")
st.sidebar.caption("Marine Intelligence Platform")

pages = [
    "Overview",
    "Mission Control",
    "Image Analyzer",
    "Coral Intelligence",
    "Seagrass Intelligence",
    "Survey Zones",
    "Blue Carbon Intelligence",
    "Conservation",
    "Uncertainty",
    "Environmental Footprint",
    "Model Evaluation",
    "Mission History",
    "Research Reports"
]

active = mission()["status"] in ["running", "paused"]

if active:
    st.session_state["navigation"] = "Mission Control"

page = st.sidebar.radio(
    "Navigation",
    pages,
    key="navigation",
    disabled=active
)

if active:
    st.sidebar.info(
        "Stop the active mission to change pages."
    )

st.sidebar.divider()
st.sidebar.caption("ROV control: Independent")
st.sidebar.caption("AI inference: Local")
st.sidebar.caption("Carbon estimates: Experimental")

handlers = {
    "Overview": overview,
    "Mission Control": render_mission_control,
    "Image Analyzer": image_analyzer,
    "Coral Intelligence": coral_intelligence,
    "Seagrass Intelligence": seagrass_intelligence,
    "Survey Zones": render_zone_table,
    "Blue Carbon Intelligence": blue_carbon,
    "Conservation": conservation,
    "Uncertainty": uncertainty,
    "Environmental Footprint": footprint,
    "Model Evaluation": evaluation,
    "Mission History": render_mission_history,
    "Research Reports": reports
}

try:
    handlers[page]()
except Exception as exc:
    st.exception(exc)

st.divider()
st.caption(
    "OCEAN-NET | AI-driven marine habitat monitoring "
    "and conditional blue carbon modelling"
)
