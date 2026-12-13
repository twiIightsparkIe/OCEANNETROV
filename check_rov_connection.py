from pathlib import Path
import platform
import json
import subprocess

import cv2
import torch
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parent

print("=" * 65)
print("OCEAN-NET — ROV CONNECTION DIAGNOSTICS")
print("=" * 65)

print("\n--- COMPUTER ---")
print("Operating system:", platform.system())
print("Architecture:", platform.machine())
print("MPS available:", torch.backends.mps.is_available())
print("OpenCV:", cv2.__version__)

print("\n--- SERIAL DEVICES ---")

ports = []

for port in list_ports.comports():
    item = {
        "device": port.device,
        "description": port.description,
        "manufacturer": port.manufacturer,
        "vid": port.vid,
        "pid": port.pid
    }

    ports.append(item)
    print(json.dumps(item, indent=2))

if not ports:
    print("No serial devices detected.")

print("\n--- CAMERA DEVICE INVENTORY ---")

camera_inventory = None

if platform.system() == "Darwin":
    try:
        result = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=30
        )

        if result.returncode == 0:
            camera_inventory = json.loads(result.stdout)
            print(json.dumps(camera_inventory, indent=2))
        else:
            print("Camera inventory unavailable.")

    except Exception as error:
        print("Camera inventory error:", str(error))

receipt = {
    "platform": platform.system(),
    "architecture": platform.machine(),
    "mps_available": torch.backends.mps.is_available(),
    "serial_devices": ports,
    "camera_inventory": camera_inventory,
    "serial_connection_opened": False,
    "serial_commands_sent": False,
    "robot_control_enabled": False,
    "camera_stream_verified": False,
    "telemetry_protocol_verified": False,
    "physical_calibration_verified": False
}

output = ROOT / "runs" / "rov_connection_diagnostics"
output.mkdir(parents=True, exist_ok=True)

(output / "connection_receipt.json").write_text(
    json.dumps(receipt, indent=2)
)

print("\n" + "=" * 65)
print("ROV CONNECTION DIAGNOSTICS COMPLETED")
print("Serial devices detected:", len(ports))
print("Serial commands sent: NO")
print("Robot control enabled: NO")
print("Output:", output)
print("=" * 65)
