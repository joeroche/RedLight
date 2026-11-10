#!/usr/bin/env python3
"""Run the preserved upstream organized-cloud/TF verifier."""
import runpy
from pathlib import Path

from ament_index_python.packages import get_package_share_directory

if __name__ == "__main__":
    script = Path(get_package_share_directory("mlai_lidar")) / "tools/upstream_verify_lidar.py"
    runpy.run_path(str(script), run_name="__main__")
