import ast
import shutil
from pathlib import Path
from datetime import datetime

p = Path("dashboard.py")
s = p.read_text()

def replace_function(source, name, replacement):
    node = next(
        n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    )

    lines = source.splitlines(keepends=True)

    return (
        "".join(lines[:node.lineno - 1])
        + replacement.strip() + "\n\n"
        + "".join(lines[node.end_lineno:])
    )

# ==================================================
# ENVIRONMENTAL FOOTPRINT
# ==================================================

s = replace_function(s, "footprint", '''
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
''')

# ==================================================
# IMAGE ANALYZER STALE RESULT PROTECTION
# ==================================================

tree = ast.parse(s)

image_node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "image_analyzer"
)

upload_name = None
mode_name = None
button_node = None

for n in ast.walk(image_node):
    if isinstance(n, ast.Assign):
        if isinstance(n.value, ast.Call):
            func = n.value.func

            if isinstance(func, ast.Attribute):
                target = n.targets[0]

                if isinstance(target, ast.Name):
                    if func.attr == "file_uploader":
                        upload_name = target.id

                    if func.attr in [
                        "selectbox", "radio"
                    ]:
                        mode_name = target.id

    if isinstance(n, ast.If):
        if isinstance(n.test, ast.Call):
            func = n.test.func

            if (
                isinstance(func, ast.Attribute)
                and func.attr == "button"
            ):
                button_node = n

assert upload_name, "Image uploader not found"
assert mode_name, "Image mode selector not found"
assert button_node, "Analyze button not found"

lines = s.splitlines(keepends=True)

indent = " " * button_node.col_offset

guard = [
    "import hashlib",
    "image_signature = (",
    f"    hashlib.sha256({upload_name}.getbuffer()).hexdigest(),",
    f"    str({mode_name})",
    ")",
    'if st.session_state.get("image_signature") != image_signature:',
    '    st.session_state.pop("image_analysis", None)',
    '    st.session_state["image_signature"] = image_signature',
    ""
]

lines.insert(
    button_node.lineno - 1,
    "".join(indent + line + "\n" for line in guard)
)

s = "".join(lines)

# ==================================================
# RESEARCH REPORTS
# ==================================================

s = replace_function(s, "reports", '''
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
''')

# ==================================================
# FINAL POLISH
# ==================================================

s = s.replace(
    "The system is an experimental research prototype.",
    "Research validation status: experimental prototype."
)

# ==================================================
# INSTALL
# ==================================================

compile(s, str(p), "exec")

backup = Path(
    "dashboard_before_final_ui_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".py"
)

shutil.copy2(p, backup)
p.write_text(s)

print("=" * 60)
print("OCEAN-NET FINAL INTERFACE REFINEMENT")
print("=" * 60)
print("Backup: PASS")
print("Syntax validation: PASS")
print("Topside energy accounting: INSTALLED")
print("Battery accounting: PRESERVED")
print("Recorded wall energy: INSTALLED")
print("Original footprint engine: INTEGRATED")
print("Image result safeguards: INSTALLED")
print("Combined research exports: INSTALLED")
print("Historical research evidence: PRESERVED")
print("AI models: UNCHANGED")
print("FINAL UI REFINEMENT COMPLETE")
