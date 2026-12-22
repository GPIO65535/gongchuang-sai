"""Compile and run first-stage navigation with a simulated board."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


tests = Path(__file__).resolve().parent
bsp = tests.parents[1] / "BSP"
with TemporaryDirectory(prefix="gc-stage1-") as directory:
    executable = Path(directory) / "test_stage1.exe"
    subprocess.run([
        "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I", str(tests), "-I", str(bsp),
        str(bsp / "Stage1Nav.c"), str(bsp / "Stage1Motion.c"),
        str(bsp / "Stage1Log.c"), str(tests / "test_stage1.c"),
        "-lm", "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
