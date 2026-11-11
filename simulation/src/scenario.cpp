#include "mlai_sim/scenario.hpp"

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <yaml-cpp/yaml.h>

namespace mlai::sim
{
namespace
{
void Keys(const YAML::Node &node, const std::set<std::string> &allowed)
{
  if (!node.IsMap()) throw std::invalid_argument("Expected a YAML mapping");
  std::set<std::string> seen;
  for (const auto &item : node)
  {
    const auto key = item.first.as<std::string>();
    if (!allowed.count(key) || !seen.insert(key).second)
      throw std::invalid_argument("Unknown or duplicate YAML key: " + key);
  }
}

Vec2 XY(const YAML::Node &node)
{
  if (!node.IsSequence() || node.size() != 2)
    throw std::invalid_argument("XY position must have exactly two values");
  return {node[0].as<double>(), node[1].as<double>()};
}

double Number(const YAML::Node &node, const std::string &key, double fallback)
{
  // yaml-cpp's as<T>(fallback) also hides conversion errors. Only missing
  // optional values should receive defaults; malformed supplied values fail.
  return node[key] ? node[key].as<double>() : fallback;
}
}

Scenario LoadScenario(const std::string &path)
{
  const auto root = YAML::LoadFile(path);
  Keys(root, {"schema_version", "frame", "duration_s", "bounds", "pedestrians", "motion", "robot"});
  if (root["schema_version"].as<int>() != 2 || root["frame"].as<std::string>() != "world")
    throw std::invalid_argument("Require schema_version: 2 and frame: world");
  Scenario scene;
  scene.duration_s = root["duration_s"].as<double>();
  if (!std::isfinite(scene.duration_s) || scene.duration_s <= 0 || scene.duration_s > 3600)
    throw std::invalid_argument("duration_s must be in (0, 3600]");
  const auto bounds = root["bounds"];
  if (!bounds.IsSequence() || bounds.size() != 4)
    throw std::invalid_argument("bounds must be [min_x, max_x, min_y, max_y]");
  scene.bounds = {bounds[0].as<double>(), bounds[1].as<double>(),
                  bounds[2].as<double>(), bounds[3].as<double>()};
  Validate(scene.bounds);
  if (root["motion"])
  {
    const auto m = root["motion"];
    Keys(m, {"horizon_s", "acceleration_mps2", "clearance_m"});
    scene.motion.horizon_s = Number(m, "horizon_s", 2);
    scene.motion.acceleration_mps2 = Number(m, "acceleration_mps2", 2);
    scene.motion.clearance_m = Number(m, "clearance_m", 0.15);
  }
  if (root["robot"])
  {
    Keys(root["robot"], {"model", "radius_m"});
    scene.robot.model = root["robot"]["model"].as<std::string>();
    scene.robot.radius_m = Number(root["robot"], "radius_m", 0.45);
    if (scene.robot.model.empty() || !std::isfinite(scene.robot.radius_m) ||
        scene.robot.radius_m <= 0 || scene.robot.radius_m > 5)
      throw std::invalid_argument("Invalid robot model/radius");
  }
  const auto agents = root["pedestrians"];
  if (!agents.IsSequence() || agents.size() < 1 || agents.size() > 64)
    throw std::invalid_argument("Require between 1 and 64 pedestrians");
  std::set<std::string> ids;
  for (const auto &node : agents)
  {
    Keys(node, {"id", "start", "heading_rad", "speed_mps", "radius_m", "height_m",
                "goal"});
    PedestrianConfig c;
    c.id = node["id"].as<std::string>();
    if (!ids.insert(c.id).second) throw std::invalid_argument("Duplicate pedestrian ID: " + c.id);
    c.start = XY(node["start"]);
    c.goal = XY(node["goal"]);
    c.heading_rad = Number(node, "heading_rad", 0);
    c.speed_mps = Number(node, "speed_mps", 1.2);
    c.radius_m = Number(node, "radius_m", 0.3);
    c.height_m = Number(node, "height_m", 1.7);
    scene.pedestrians.push_back(std::move(c));
  }
  // The core owns consistent validation, canonical ID ordering, and initial
  // separation checks. Reject a robot name that aliases a pedestrian.
  Crowd validated(scene.pedestrians, scene.bounds, scene.motion);
  scene.pedestrians = validated.Configs();
  for (const auto &c : scene.pedestrians)
    if (c.id == scene.robot.model) throw std::invalid_argument("Robot aliases pedestrian");
  return scene;
}
}  // namespace mlai::sim
