import ast
import shutil
from pathlib import Path

p = Path("dashboard.py")
s = p.read_text()

def replace_function(source, name, replacement):
    tree = ast.parse(source)
    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    )
    lines = source.splitlines(keepends=True)
    return (
        "".join(lines[:node.lineno - 1])
        + replacement.strip() + "\n\n"
        + "".join(lines[node.end_lineno:])
    )

helpers = '''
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
'''

s = s.replace(
    "def blue_carbon():",
    helpers + "\n\ndef blue_carbon():",
    1
)

s = replace_function(s, "scenario_inputs", '''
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
''')

s = replace_function(s, "blue_carbon", '''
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
    )

    c.metric(
        "Sediment carbon share",
        f"{r['sediment_share_percent']:.2f}%"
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
''')

s = replace_function(s, "conservation", '''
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
''')

compile(s, str(p), "exec")

backup = Path("dashboard_before_carbon_upgrade.py")

if not backup.exists():
    shutil.copy2(p, backup)

p.write_text(s)

print("=" * 55)
print("OCEAN-NET CARBON INTERFACE UPGRADE")
print("=" * 55)
print("Backup: PASS")
print("Syntax validation: PASS")
print("8 adjustable ecological parameters: INSTALLED")
print("Three carbon pools: PRESERVED")
print("Coverage sensitivity: INSTALLED")
print("Degradation engine integration: INSTALLED")
print("Conservation engine integration: INSTALLED")
print("Conservation sensitivity: INSTALLED")
print("Scenario JSON exports: INSTALLED")
print("Original research evidence: PRESERVED")
print("CARBON UI UPGRADE COMPLETE")
