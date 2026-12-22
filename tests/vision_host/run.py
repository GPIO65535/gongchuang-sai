"""Compile Stage1Vision, IMU, and real UART4/5 IRQ entry points against a host HAL."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


tests = Path(__file__).resolve().parent
imu_stubs = tests.parent / "imu_host"
root = tests.parents[1]

with TemporaryDirectory(prefix="gc-vision-") as directory:
    executable = Path(directory) / "test_vision.exe"
    subprocess.run([
        "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I", str(imu_stubs), "-I", str(root / "BSP"),
        str(root / "BSP" / "Stage1Vision.c"),
        str(root / "BSP" / "IMU.c"),
        str(root / "Core" / "Src" / "stm32h7xx_it.c"),
        str(tests / "test_vision.c"), "-lm", "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
