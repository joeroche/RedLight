"""Compare the actual native library with the Python/SciPy regression oracle."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.support.obstacle_reference import DetectorConfig, detect_obstacles

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(os.environ.get(
    "IGVC_OBSTACLE_CORE_PROBE", ROOT / "build/igvc_blender_course/obstacle_core_probe"
))
pytestmark = pytest.mark.skipif(not PROBE.is_file(), reason="Build the native package with testing on")


def check(points, config=DetectorConfig()):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    request = (
        f"{config.max_distance_m} {config.min_distance_m} {config.height_axis} "
        f"{config.min_height_m} {config.dbscan_eps_m} {config.dbscan_min_samples} {len(points)}\n"
        + "\n".join(" ".join(map(repr, map(float, p))) for p in points) + "\n"
    )
    result = subprocess.run([str(PROBE)], input=request, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    actual = np.array([list(map(float, line.split())) for line in lines[1:]]).reshape(int(lines[0]), 4)
    expected, labels = detect_obstacles(points, config)
    np.testing.assert_array_equal(actual[:, :3], expected)
    np.testing.assert_array_equal(actual[:, 3].astype(np.int32), labels)


def test_boundaries_invalid_returns_and_empty():
    check([])
    check([[2, 0, -0.3], [2, 0, -0.2], [8, 0, 0], [0, 0, 8.1],
           [8.01, 0, 0], [0.1, 0, 0], [np.nan, 0, 0], [np.inf, 0, 0]])
    check([[np.nextafter(8.0, 0), 0, 0], [np.nextafter(8.0, np.inf), 0, 0]])


def test_core_border_noise_duplicates_and_three_dimensions():
    config = DetectorConfig(min_distance_m=0.0, min_height_m=-5, dbscan_eps_m=1.01,
                            dbscan_min_samples=4)
    check([[x, 0, 0] for x in [-1, -1.1, -1.2, -1.3, 0, 1, 1.1, 1.2, 1.3]], config)
    check([[1, 1, 1]] * 9 + [[4, 4, 4]], config)
    check([[1, 1, 0], [1, 1, 1]], DetectorConfig(dbscan_min_samples=1))
    check([[1, 0, 0], [2, 0, 0]], DetectorConfig(dbscan_eps_m=1.0, dbscan_min_samples=2))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_height_axis(axis):
    check([[2, -0.3, 1], [2, 0.1, -1], [-2, 1, 1]],
          DetectorConfig(height_axis=axis, min_height_m=0.0))


@pytest.mark.parametrize("seed", range(12))
def test_randomized_density_and_input_order(seed):
    rng = np.random.default_rng(seed)
    points = np.vstack([rng.normal([2, 0, 0], 0.15, (90, 3)),
                        rng.normal([3.5, 1, 0.2], 0.2, (75, 3)),
                        rng.uniform([-10, -10, -1], [10, 10, 2], (100, 3))])
    rng.shuffle(points)
    check(points, DetectorConfig(dbscan_eps_m=0.2 + seed * 0.03, dbscan_min_samples=3 + seed % 5))


def test_dense_cluster_and_minimum_exceeds_point_count():
    points = np.random.default_rng(65).normal([2, 0, 0], 0.04, (1500, 3))
    check(points)
    check(points[:3], DetectorConfig(dbscan_min_samples=10))
