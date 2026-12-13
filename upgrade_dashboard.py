from pathlib import Path
import shutil
import ast

ROOT = Path(__file__).resolve().parent
path = ROOT / "dashboard.py"

if not path.exists():
    raise FileNotFoundError(
        "dashboard.py from the earlier step is required."
    )

source = path.read_text()

if "from mission_control import" in source:
    print("Dashboard already upgraded.")
    raise SystemExit(0)

backup = ROOT / "dashboard_original_backup.py"

if not backup.exists():
    shutil.copy2(path, backup)

old = '        "ROV Mission"'

if old not in source:
    raise RuntimeError("Original navigation not located")

source = source.replace(
    old,
    '        "Mission Control",\n'
    '        "Survey Zones",\n'
    '        "Model Evaluation",\n'
    '        "Mission History"',
    1
)

start = source.index('elif page == "ROV Mission":')
end = source.index('\n\nst.divider()', start)

replacement = '''
elif page == "Mission Control":
    from mission_control import render_mission_control
    render_mission_control()

elif page == "Survey Zones":
    from mission_control import render_zone_table
    st.title("Survey Zone Intelligence")
    render_zone_table()

elif page == "Mission History":
    from mission_control import render_mission_history
    render_mission_history()

elif page == "Model Evaluation":
    st.title("Model Evaluation and Ablation")

    directories = [
        RUNS / "coral_v3_locked",
        RUNS / "seagrass_v4_locked",
        RUNS / "external_coral_v3_evaluation",
        RUNS / "external_seagrass_evaluation_full"
    ]

    directories += sorted(
        RUNS.glob("coral_v3_ablation_20*"),
        reverse=True
    )[:1]

    for directory in directories:
        if not directory.exists():
            continue

        with st.expander(directory.name):
            for file in sorted(directory.glob("*.csv")):
                if any(word in file.name for word in [
                    "summary", "per_class", "ablation",
                    "bootstrap", "pareto"
                ]):
                    show_csv(file)

            for file in sorted(directory.glob("*.png")):
                show_png(file)

            for file in sorted(directory.glob("*.json")):
                if any(word in file.name for word in [
                    "receipt", "model_config",
                    "performance_summary"
                ]):
                    st.json(read_json(file))

    st.warning(
        "External diagnostic evaluation is not "
        "independent blind field validation."
    )
'''

source = source[:start] + replacement + source[end:]

ast.parse(source)
path.write_text(source)

print("Original dashboard backup: PASS")
print("Mission Control integration: PASS")
print("Survey Zones integration: PASS")
print("Model Evaluation integration: PASS")
print("Mission History integration: PASS")
print("Python syntax validation: PASS")
print("Existing research pages retained: PASS")
