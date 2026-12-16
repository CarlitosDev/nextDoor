import subprocess
import sys
from pathlib import Path


def test_campaign_coverage_uses_separate_paths():
    benchmark = Path(__file__).resolve().parents[1] / "benchmarks" / "inventory_control.py"
    result = subprocess.run(
        [
            sys.executable,
            str(benchmark),
            "--paths",
            "20",
            "--calibration-paths",
            "4",
            "--alpha",
            "0.1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "90.0% simultaneous demand band" in result.stdout
    assert "Whole-campaign coverage: 100.00%" in result.stdout
    assert "inf" in result.stdout
    assert "Exact planning" in result.stdout
