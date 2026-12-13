import ast
import shutil
from pathlib import Path

p = Path("dashboard.py")
source = p.read_text()

replacement = '''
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
'''

tree = ast.parse(source)

node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "uncertainty"
)

lines = source.splitlines(keepends=True)

updated = (
    "".join(lines[:node.lineno - 1])
    + replacement.strip() + "\n\n"
    + "".join(lines[node.end_lineno:])
)

compile(updated, str(p), "exec")

backup = Path("dashboard_before_uncertainty_upgrade.py")

if not backup.exists():
    shutil.copy2(p, backup)

p.write_text(updated)

print("=" * 55)
print("OCEAN-NET UNCERTAINTY DASHBOARD UPGRADE")
print("=" * 55)
print("Backup: PASS")
print("Syntax validation: PASS")
print("13 interactive parameters: INSTALLED")
print("16 environmental outputs: INSTALLED")
print("Distribution analysis: INSTALLED")
print("Sensitivity analysis: INSTALLED")
print("Convergence analysis: INSTALLED")
print("CSV and JSON exports: INSTALLED")
print("Original research evidence: PRESERVED")
print("UNCERTAINTY UI UPGRADE COMPLETE")
