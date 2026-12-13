from pathlib import Path
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape
import hashlib
import json
import math
import time
import shutil

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

from blue_carbon_engine import estimate_carbon

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
UPLOADS = ROOT / "mission_uploads"

CLASSES = [
    "branching", "encrusting", "foliose",
    "massive", "mushroom", "submassive", "tabulate"
]


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, data):
    path.write_text(json.dumps(
        clean_json(data), indent=2, allow_nan=False
    ))


def fmt(value, unit="", digits=2):
    if value is None:
        return "Unavailable"
    return f"{value:,.{digits}f} {unit}".strip()


@st.cache_resource
def load_engine(mode):
    from habitat_engine import HabitatEngine
    return HabitatEngine(mode)


def new_mission():
    return {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        "status": "idle",
        "rows": [],
        "zones": {},
        "source": None,
        "output": None,
        "error": None,
        "frame_index": 0,
        "last_sample": 0.0,
        "last_result": None
    }


def mission():
    if "ocn_mission" not in st.session_state:
        st.session_state.ocn_mission = new_mission()
    return st.session_state.ocn_mission


def zone_statistics(zones):
    totals = {
        "survey_area_m2": 0.0,
        "habitat_area_m2": 0.0,
        "aboveground_carbon_kg_c": 0.0,
        "belowground_carbon_kg_c": 0.0,
        "sediment_carbon_kg_c": 0.0,
        "total_carbon_kg_c": 0.0,
        "stock_co2_equivalent_kg": 0.0,
        "annual_sequestration_kg_co2e": 0.0
    }

    records = []
    included = 0

    for name, z in zones.items():
        coverage = (
            z["coverage_sum"] / z["samples"]
            if z["samples"] else None
        )

        record = {
            "zone_id": name,
            "area_m2": z["area_m2"],
            "samples": z["samples"],
            "mean_coverage_percent": coverage,
            "operator_confirmed_nonoverlap":
                z["confirmed_nonoverlap"],
            "included": False
        }

        if (
            coverage is not None
            and z["area_m2"] > 0
            and z["confirmed_nonoverlap"]
        ):
            r = estimate_carbon(z["area_m2"], coverage)

            totals["survey_area_m2"] += z["area_m2"]
            totals["habitat_area_m2"] += (
                r["estimated_seagrass_area_m2"]
            )

            for key in [
                "aboveground_carbon_kg_c",
                "belowground_carbon_kg_c",
                "sediment_carbon_kg_c",
                "total_carbon_kg_c",
                "stock_co2_equivalent_kg",
                "annual_sequestration_kg_co2e"
            ]:
                totals[key] += r[key]
                record[key] = r[key]

            record["included"] = True
            included += 1

        records.append(record)

    if not included:
        totals = {key: None for key in totals}

    totals.update({
        "included_zones": included,
        "estimate_status": (
            "illustrative_zone_scenario"
            if included else "unavailable"
        ),
        "physical_calibration_verified": False,
        "spatial_overlap_verified": False,
        "field_carbon_verified": False,
        "aggregation_policy":
            "equal_weight_frame_coverage_per_operator_zone"
    })

    return totals, records


def update_zone(m, name, area, confirmed, coverage):
    name = name.strip().upper()

    if not name:
        return

    if name not in m["zones"]:
        m["zones"][name] = {
            "area_m2": float(area),
            "confirmed_nonoverlap": bool(confirmed),
            "coverage_sum": 0.0,
            "samples": 0
        }

    z = m["zones"][name]
    z["area_m2"] = float(area)
    z["confirmed_nonoverlap"] = bool(confirmed)
    z["coverage_sum"] += float(coverage)
    z["samples"] += 1


def summarize(m):
    rows = m["rows"]
    totals, records = zone_statistics(m["zones"])

    result = {
        "mission_id": m["id"],
        "source": m["source"],
        "status": m["status"],
        "analyzed_frames": len(rows),
        "error": m["error"],
        "unique_coral_colonies_verified": False,
        "field_accuracy_verified": False,
        "robot_control_enabled": False,
        "carbon": totals,
        "zones": records
    }

    if rows:
        df = pd.DataFrame(rows)

        result.update({
            "mean_predicted_coverage_percent":
                float(df.coverage_percent.mean()),
            "median_predicted_coverage_percent":
                float(df.coverage_percent.median()),
            "total_coral_detection_observations":
                int(df.coral_count.sum()),
            "mean_latency_ms":
                float(df.latency_ms.mean()),
            "p95_latency_ms":
                float(df.latency_ms.quantile(.95)),
            "estimated_inference_fps":
                float(1000 / df.latency_ms.mean())
                if df.latency_ms.mean() > 0 else None,
            "coral_class_counts": {
                name: int(df["coral_" + name].sum())
                for name in CLASSES
            }
        })

    return result


def save_mission(m):
    if not m["output"]:
        return

    output = Path(m["output"])
    output.mkdir(parents=True, exist_ok=True)

    summary = summarize(m)

    pd.DataFrame(m["rows"]).to_csv(
        output / "mission_observations.csv", index=False
    )

    pd.DataFrame(summary["zones"]).to_csv(
        output / "survey_zones.csv", index=False
    )

    save_json(output / "mission_summary.json", summary)
    save_json(output / "survey_zones.json", m["zones"])


def release_devices():
    cap = st.session_state.pop("ocn_capture", None)
    writer = st.session_state.pop("ocn_writer", None)

    if cap is not None:
        cap.release()

    if writer is not None:
        writer.release()


def stop_mission(status="stopped"):
    m = mission()
    release_devices()
    m["status"] = status
    save_mission(m)


def start_mission(source, label, mode, interval):
    release_devices()

    m = new_mission()
    output = RUNS / ("rov_mission_" + m["id"])
    output.mkdir(parents=True, exist_ok=True)

    m.update({
        "source": label,
        "output": str(output),
        "mode": mode,
        "interval": float(interval),
        "live": isinstance(source, int),
        "started_at": time.monotonic()
    })

    st.session_state.ocn_mission = m
    st.session_state.pop("ocn_preview", None)

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        cap.release()
        m["status"] = "error"
        m["error"] = "Cannot open selected video source"
        save_mission(m)
        return

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps_valid = math.isfinite(fps) and fps > 0

    m["source_fps"] = fps if fps_valid else 30.0
    m["source_fps_verified"] = fps_valid
    m["frame_count"] = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    )
    m["status"] = "running"

    st.session_state.ocn_capture = cap
    save_mission(m)


def process_frame(zone_name, area, confirmed):
    m = mission()

    if m["status"] != "running":
        return

    cap = st.session_state.get("ocn_capture")

    if cap is None:
        m["error"] = "Capture unavailable"
        stop_mission("error")
        return

    try:
        if m["live"]:
            if (
                time.monotonic() - m["last_sample"]
                < m["interval"]
            ):
                return
        else:
            stride = max(
                1, round(m["source_fps"] * m["interval"])
            )

            if m["frame_index"] > 0:
                for _ in range(stride - 1):
                    if not cap.grab():
                        stop_mission("completed")
                        return
                    m["frame_index"] += 1

        ok, frame = cap.read()

        if not ok:
            stop_mission(
                "disconnected" if m["live"] else "completed"
            )
            return

        frame_id = m["frame_index"]
        m["frame_index"] += 1
        m["last_sample"] = time.monotonic()

        timestamp = (
            time.monotonic() - m["started_at"]
            if m["live"]
            else frame_id / m["source_fps"]
        )

        engine = load_engine(m["mode"])

        r, predictions, mask = engine.analyze(frame)

        from habitat_engine import visualize

        preview = visualize(frame, r, predictions, mask)

        coverage = float(r["seagrass_coverage_percent"])

        update_zone(
            m, zone_name, area, confirmed, coverage
        )

        row = {
            "frame": frame_id,
            "timestamp_seconds": timestamp,
            "zone_id": zone_name.strip().upper(),
            "coverage_percent": coverage,
            "coral_count": int(r["coral_detection_count"]),
            "latency_ms": float(r["combined_analysis_ms"]),
            "morphology_richness":
                r.get("detected_morphology_richness"),
            "morphology_shannon_index":
                r.get("morphology_shannon_index"),
            "roi_policy": r.get("roi_policy"),
            "carbon_field_verified": False
        }

        for name in CLASSES:
            row["coral_" + name] = int(
                r["coral_class_counts"].get(name, 0)
            )

        for key, value in r.get("image_quality", {}).items():
            if isinstance(value, (int, float, bool)):
                row["quality_" + key] = value

        m["rows"].append(clean_json(row))
        m["last_result"] = clean_json(r)

        st.session_state.ocn_preview = preview

        writer = st.session_state.get("ocn_writer")

        if writer is None:
            h, w = preview.shape[:2]
            w -= w % 2
            h -= h % 2

            writer = cv2.VideoWriter(
                str(Path(m["output"]) / "annotated_video.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                max(.1, 1 / m["interval"]),
                (w, h)
            )

            if not writer.isOpened():
                writer.release()
                raise RuntimeError("Video export unavailable")

            st.session_state.ocn_writer = writer
            m["output_size"] = (w, h)

        writer.write(cv2.resize(
            preview, m["output_size"]
        ))

        if len(m["rows"]) % 10 == 0:
            save_mission(m)

    except Exception as exc:
        m["error"] = str(exc)
        stop_mission("error")


def mission_pdf(summary):
    buffer = BytesIO()
    styles = getSampleStyleSheet()

    story = [
        Paragraph("OCEAN-NET", styles["Title"]),
        Paragraph(
            "Marine Habitat Mission Report",
            styles["Heading2"]
        ),
        Paragraph(
            "Experimental AI observations and illustrative "
            "carbon scenarios. Physical calibration, field "
            "accuracy and spatial independence are unverified.",
            styles["BodyText"]
        ),
        Spacer(1, 15)
    ]

    sections = {
        "Mission statistics": {
            k: v for k, v in summary.items()
            if not isinstance(v, (dict, list))
        },
        "Carbon intelligence": summary.get("carbon", {}),
        "Coral morphology":
            summary.get("coral_class_counts", {})
    }

    for zone in summary.get("zones", []):
        sections["Survey zone " + zone["zone_id"]] = zone

    for name, data in sections.items():
        story.append(Paragraph(
            escape(name), styles["Heading2"]
        ))

        rows = [["Indicator", "Value"]]

        for key, value in data.items():
            if isinstance(value, float):
                value = f"{value:,.4f}"

            rows.append([
                Paragraph(
                    escape(key.replace("_", " ")),
                    styles["BodyText"]
                ),
                Paragraph(
                    escape(str(value)),
                    styles["BodyText"]
                )
            ])

        table = Table(
            rows, colWidths=[285, 190], repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#12384a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.whitesmoke, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey)
        ]))

        story.extend([table, Spacer(1, 12)])

    SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=45, rightMargin=45
    ).build(story)

    return buffer.getvalue()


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


def render_zone_table():
    m = mission()
    totals, records = zone_statistics(m["zones"])

    if records:
        st.dataframe(
            pd.DataFrame(records),
            use_container_width=True
        )

    st.json(totals)


def render_statistics(m):
    summary = summarize(m)
    carbon = summary["carbon"]
    last = m["last_result"] or {}

    cols = st.columns(4)

    cols[0].metric(
        "Current coral detections",
        last.get("coral_detection_count", 0)
    )
    cols[1].metric(
        "Predicted seagrass",
        fmt(last.get("seagrass_coverage_percent"), "%")
    )
    cols[2].metric(
        "Analysis latency",
        fmt(last.get("combined_analysis_ms"), "ms")
    )
    cols[3].metric(
        "Estimated inference FPS",
        fmt(summary.get("estimated_inference_fps"))
    )

    st.subheader("Carbon Intelligence")

    cols = st.columns(3)

    cols[0].metric(
        "Assumed survey area",
        fmt(carbon["survey_area_m2"], "m²")
    )
    cols[1].metric(
        "Estimated habitat area",
        fmt(carbon["habitat_area_m2"], "m²")
    )
    cols[2].metric(
        "Illustrative carbon stock",
        fmt(carbon["total_carbon_kg_c"], "kg C")
    )

    cols = st.columns(2)

    cols[0].metric(
        "Stock CO2 equivalent",
        fmt(carbon["stock_co2_equivalent_kg"], "kg")
    )
    cols[1].metric(
        "Annual sequestration scenario",
        fmt(carbon["annual_sequestration_kg_co2e"],
            "kg CO2e/year")
    )

    if carbon["included_zones"]:
        pools = pd.DataFrame({
            "pool": ["Aboveground", "Belowground", "Sediment"],
            "carbon_kg_c": [
                carbon["aboveground_carbon_kg_c"],
                carbon["belowground_carbon_kg_c"],
                carbon["sediment_carbon_kg_c"]
            ]
        })

        st.plotly_chart(
            px.bar(
                pools, x="pool", y="carbon_kg_c",
                title="Estimated carbon pools",
                template="plotly_dark"
            ),
            use_container_width=True,
            key="ocn_pools"
        )

    st.caption(
        "Scenario estimates only. Zone area, representative "
        "coverage and non-overlap are operator assumptions."
    )

    if m["rows"]:
        df = pd.DataFrame(m["rows"])

        st.plotly_chart(
            px.line(
                df.tail(300),
                x="timestamp_seconds",
                y="coverage_percent",
                title="Seagrass coverage timeline",
                template="plotly_dark"
            ),
            use_container_width=True,
            key="ocn_coverage"
        )

        counts = summary["coral_class_counts"]

        st.plotly_chart(
            px.bar(
                x=list(counts),
                y=list(counts.values()),
                labels={
                    "x": "Morphology",
                    "y": "Detection observations"
                },
                title="Coral morphology composition",
                template="plotly_dark"
            ),
            use_container_width=True,
            key="ocn_coral"
        )

        with st.expander("Image quality and morphology metrics"):
            st.json(last)

        with st.expander("Recent observations"):
            st.dataframe(
                df.tail(100), use_container_width=True
            )

        with st.expander("Survey zones"):
            render_zone_table()


def render_mission_control():
    st.title("OCEAN-NET Mission Control")

    st.caption(
        "USB camera monitoring and recorded video analysis. "
        "Arduino and robot control remain independent."
    )

    m = mission()
    active = m["status"] in ["running", "paused"]

    c1, c2, c3 = st.columns(3)

    source_type = c1.selectbox(
        "Mission input",
        ["Upload video", "Live USB camera"],
        disabled=active
    )

    mode = c2.selectbox(
        "AI mode", ["accurate", "fast"],
        disabled=active
    )

    interval = c3.selectbox(
        "Sampling interval (seconds)",
        [.5, 1.0, 2.0, 5.0],
        index=1, disabled=active
    )

    source = None
    label = None

    if source_type == "Upload video":
        uploaded = st.file_uploader(
            "Upload ROV footage",
            type=["mp4", "mov", "avi", "webm", "mkv"],
            disabled=active
        )

        if uploaded is not None and not active:
            UPLOADS.mkdir(exist_ok=True)

            digest = hashlib.sha256(
                uploaded.getbuffer()
            ).hexdigest()

            path = UPLOADS / (
                digest[:20] + Path(uploaded.name).suffix.lower()
            )

            if not path.exists():
                uploaded.seek(0)

                with path.open("wb") as target:
                    shutil.copyfileobj(uploaded, target)

            source = str(path)
            label = uploaded.name

    else:
        source = int(st.number_input(
            "USB camera index",
            min_value=0, max_value=10,
            value=0, disabled=active
        ))

        label = "USB camera " + str(source)

        st.caption(
            "Camera index 0 may be the MacBook webcam. "
            "External camera indexes depend on macOS."
        )

    a, b, c, d = st.columns(4)

    if a.button(
        "Start monitoring",
        disabled=active or source is None,
        type="primary"
    ):
        start_mission(source, label, mode, interval)
        st.rerun()

    if b.button(
        "Pause", disabled=m["status"] != "running"
    ):
        m["status"] = "paused"
        save_mission(m)
        st.rerun()

    if c.button(
        "Resume", disabled=m["status"] != "paused"
    ):
        m["status"] = "running"
        st.rerun()

    if d.button("Stop", disabled=not active):
        stop_mission()
        st.rerun()

    st.write("Mission status:", m["status"].upper())

    if m["error"]:
        st.error(m["error"])

    st.subheader("Survey zone configuration")

    carbon_mode = st.radio(
        "Area mode",
        ["Uncalibrated — coverage only",
         "Operator-defined survey zone"],
        horizontal=True
    )

    zone_name = ""
    area = 0.0
    confirmed = False

    if carbon_mode == "Operator-defined survey zone":
        c1, c2 = st.columns(2)

        zone_name = c1.text_input(
            "Zone ID", value="ZONE-A"
        ).strip().upper()

        existing = m["zones"].get(zone_name, {})

        area = c2.number_input(
            "Assumed zone area (m²)",
            min_value=0.0,
            value=float(existing.get("area_m2", 0.0)),
            key="area_" + zone_name
        )

        confirmed = st.checkbox(
            "I confirm this zone is separate from other zones "
            "and the sampled frames represent this area.",
            value=existing.get(
                "confirmed_nonoverlap", False
            ),
            key="confirm_" + zone_name
        )

        st.warning(
            "Area and non-overlap are supplied by the operator, "
            "not measured by OCEAN-NET."
        )

    @st.fragment(run_every=.5 if active else None)
    def live_panel():
        current = mission()

        if current["status"] == "running":
            process_frame(zone_name, area, confirmed)

        preview = st.session_state.get("ocn_preview")

        if preview is not None:
            st.image(
                cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                caption="Latest analyzed frame",
                use_container_width=True
            )
        else:
            st.info("Waiting for video frames")

        if (
            not current.get("live", True)
            and current.get("frame_count", 0) > 0
        ):
            st.progress(min(
                1.0,
                current["frame_index"] / current["frame_count"]
            ))

        st.caption(
            f"Analyzed frames: {len(current['rows'])} | "
            f"Status: {current['status']}"
        )

        render_statistics(current)

        if active and current["status"] not in [
            "running", "paused"
        ]:
            st.rerun()

    live_panel()

    if m["output"] and not active:
        st.subheader("Mission export")
        export_panel(
            summarize(m), m["output"], "current_mission"
        )


def render_mission_history():
    st.title("Mission History")

    paths = sorted(
        RUNS.glob("rov_mission_*"),
        reverse=True
    )

    paths = [
        p for p in paths
        if (p / "mission_summary.json").exists()
    ]

    if not paths:
        st.info("No saved missions yet.")
        return

    name = st.selectbox(
        "Saved mission", [p.name for p in paths]
    )

    output = RUNS / name

    summary = json.loads(
        (output / "mission_summary.json").read_text()
    )

    st.json(summary)

    csv = output / "mission_observations.csv"

    if csv.exists() and csv.stat().st_size > 2:
        df = pd.read_csv(csv)
        st.dataframe(df, use_container_width=True)

        if not df.empty:
            st.plotly_chart(
                px.line(
                    df,
                    x="timestamp_seconds",
                    y="coverage_percent",
                    template="plotly_dark"
                ),
                use_container_width=True
            )

    export_panel(summary, output, "history")


def self_test():
    zones = {}

    totals, _ = zone_statistics(zones)
    assert totals["total_carbon_kg_c"] is None

    m = new_mission()

    update_zone(m, "A", 100, True, 50)
    update_zone(m, "A", 100, True, 50)

    totals, _ = zone_statistics(m["zones"])

    assert totals["included_zones"] == 1
    assert math.isclose(totals["survey_area_m2"], 100)
    assert math.isclose(totals["total_carbon_kg_c"], 158.75)

    update_zone(m, "B", 100, False, 50)

    totals, _ = zone_statistics(m["zones"])
    assert totals["included_zones"] == 1

    update_zone(m, "B", 100, True, 50)

    totals, _ = zone_statistics(m["zones"])
    assert totals["included_zones"] == 2
    assert math.isclose(totals["total_carbon_kg_c"], 317.5)

    print("Uncalibrated carbon protection: PASS")
    print("Repeated zone ID protection: PASS")
    print("Unconfirmed zone exclusion: PASS")
    print("Multiple zone aggregation: PASS")

    pdf = mission_pdf(summarize(m))
    assert pdf.startswith(b"%PDF")
    print("PDF generation: PASS")

    print("Camera and video runtime: NOT YET TESTED")


if __name__ == "__main__":
    self_test()
