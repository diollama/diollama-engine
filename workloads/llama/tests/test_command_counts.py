"""The two engines must agree by instruction kind, not just by total."""

import subprocess
import sys
from pathlib import Path


def test_compare_command_counts(tmp_path: Path):
    tool = Path(__file__).resolve().parents[3] / "tools/compare_command_counts.py"
    gem5, ff = tmp_path / "npu_commands.json", tmp_path / "ff_commands.json"
    command = [sys.executable, str(tool), str(gem5), str(ff)]
    gem5.write_text('{"0":3,"127":2}')
    ff.write_text('{"127":2,"0":3,"1":0}')
    subprocess.run(command, check=True)

    ff.write_text('{"0":2,"127":3}')
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1
    assert result.stdout.splitlines() == ["funct7=0 gem5=3 fast-forward=2", "funct7=127 gem5=2 fast-forward=3"]

    ff.write_text('{"128":1}')
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert "invalid funct7" in result.stderr
