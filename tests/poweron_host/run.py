"""Exercise the actual power-on calibration block, without MCU hardware."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
source = (root / "Core/Src/main.c").read_text(encoding="utf-8")
startup = source.split("/* USER CODE BEGIN 2 */", 1)[1].split("/* USER CODE END 2 */", 1)[0]
poll = source.split("/* USER CODE BEGIN 3 */", 1)[1].split("/* USER CODE END 3 */", 1)[0]
poll = poll.rsplit("}", 1)[0]
with tempfile.TemporaryDirectory(prefix="gc-poweron-") as directory:
    work = Path(directory)
    (work / "startup.inc").write_text(startup, encoding="utf-8")
    (work / "poll.inc").write_text(poll, encoding="utf-8")
    executable = work / "test_poweron.exe"
    subprocess.run([
        "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I" + str(work), str(Path(__file__).with_name("test_poweron.c")),
        "-o", str(executable),
    ], check=True)
    subprocess.run([str(executable)], check=True)
