import os
import subprocess
import sys
from pathlib import Path

import skyroute

LEGACY = Path(__file__).resolve().parents[1] / "legacy"


def test_package_imports():
    assert skyroute.__version__


def test_legacy_script_still_runs(tmp_path):
    work = tmp_path / "legacy"
    work.mkdir()
    env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path / "mpl")}
    result = subprocess.run(
        [sys.executable, str(LEGACY / "main2.py")],
        cwd=work, env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "Hybrid Approach Best Distance" in result.stdout
    assert (work / "Visual2" / "algorithm_comparison.png").exists()
