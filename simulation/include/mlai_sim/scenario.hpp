#pragma once

#include <string>
#include <vector>

#include "mlai_sim/behavior.hpp"

namespace mlai::sim
{
struct RobotConfig { std::string model; double radius_m{0.45}; };
struct Scenario
{
  double duration_s{30};
  Bounds bounds;
  MotionConfig motion;
  RobotConfig robot;
  std::vector<PedestrianConfig> pedestrians;
};

// Goal-based schema v2. Scene collisions supply obstacles, not authored paths.
Scenario LoadScenario(const std::string &path);
}  // namespace mlai::sim
