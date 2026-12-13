import ast
import shutil
from pathlib import Path

path = Path("mission_control.py")
source = path.read_text()
tree = ast.parse(source)

target = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "export_panel"
)

replacement = '''
def export_panel(summary, output, key):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    st.subheader("Mission Export Center")

    pdf_path = output / "mission_report.pdf"

    pdf_data = mission_pdf(summary)

    if hasattr(pdf_data, "getvalue"):
        pdf_data = pdf_data.getvalue()

    if not pdf_data.startswith(b"%PDF"):
        st.error("Invalid PDF report.")
        return

    pdf_path.write_bytes(pdf_data)

    json_path = output / "mission_summary.json"

    json_data = json.dumps(
        clean_json(summary),
        indent=2
    ).encode("utf-8")

    files = [
        (
            "Mission PDF Report",
            pdf_path,
            "application/pdf",
            pdf_data
        ),
        (
            "Mission JSON",
            json_path,
            "application/json",
            json_data
        )
    ]

    for filename in [
        "mission_observations.csv",
        "survey_zones.csv",
        "survey_zones.json"
    ]:
        file_path = output / filename

        if file_path.exists():
            mime = (
                "text/csv"
                if filename.endswith(".csv")
                else "application/json"
            )

            files.append((
                filename,
                file_path,
                mime,
                file_path.read_bytes()
            ))

    video = output / "annotated_video.mp4"

    if video.exists():
        if video.stat().st_size < 100 * 1024 * 1024:
            files.append((
                "Annotated Video",
                video,
                "video/mp4",
                video.read_bytes()
            ))
        else:
            st.info(
                "Large annotated video available "
                "in the local mission folder."
            )

    st.success("Mission report generated successfully.")

    for index, (label, file_path, mime, data) in enumerate(files):
        left, right = st.columns([3, 2])

        with left:
            st.markdown("**" + label + "**")
            st.caption(
                f"{len(data) / 1024:,.2f} KB"
            )

        with right:
            st.download_button(
                label="Download",
                data=data,
                file_name=file_path.name,
                mime=mime,
                key=f"{key}_{output.name}_export_{index}",
                on_click="ignore",
                use_container_width=True
            )

    with st.expander("Local export files"):
        st.caption(
            "All finalized mission files are "
            "available in this folder."
        )

        st.code(str(output.resolve()))

        for file_path in sorted(output.iterdir()):
            if file_path.is_file():
                st.write(
                    file_path.name,
                    f"{file_path.stat().st_size / 1024:,.2f} KB"
                )

        st.caption(
            "If browser downloads are blocked, "
            "open this folder using Finder."
        )
'''.strip()

lines = source.splitlines(keepends=True)

updated = (
    "".join(lines[:target.lineno - 1])
    + replacement
    + "\n"
    + "".join(lines[target.end_lineno:])
)

ast.parse(updated)
compile(updated, str(path), "exec")

backup = Path("mission_control_before_export_fix.py")

if not backup.exists():
    shutil.copy2(path, backup)

path.write_text(updated)

print("=" * 60)
print("OCEAN-NET EXPORT SYSTEM PATCH")
print("=" * 60)
print("Backup: PASS")
print("Syntax validation: PASS")
print("PDF persistence: IMPLEMENTED")
print("Download rerun prevention: IMPLEMENTED")
print("Mission-specific widget keys: IMPLEMENTED")
print("CSV / JSON / MP4 preservation: IMPLEMENTED")
print("Local export fallback: IMPLEMENTED")
print("=" * 60)
print("EXPORT PATCH INSTALLED")
