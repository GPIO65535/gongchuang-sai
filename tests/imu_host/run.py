"""Compile IMU diagnostics and real UART IRQ entry points against a host HAL."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


tests = Path(__file__).resolve().parent
root = tests.parents[1]
header = (root / "BSP" / "IMU.h").read_text(encoding="utf-8-sig")
required = ("IMU_Diagnostics_t", "IMU_GetDiagnostics", "IMU_RecordUartIrq")
missing = [name for name in required if name not in header]
if missing:
    print("FAIL: missing IMU diagnostics interface: " + ", ".join(missing))
    raise SystemExit(1)

with TemporaryDirectory(prefix="gc-imu-") as directory:
    executable = Path(directory) / "test_imu.exe"
    subprocess.run([
        "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I", str(tests), "-I", str(root / "BSP"),
        str(root / "BSP" / "IMU.c"),
        str(root / "BSP" / "Stage1Vision.c"),
        str(root / "Core" / "Src" / "stm32h7xx_it.c"),
        str(tests / "test_imu.c"), "-lm", "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
