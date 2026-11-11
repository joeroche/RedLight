#pragma once
#include <string>
#include <vector>

namespace mlai::sim
{
struct Vec2 { double x{0}, y{0}; };
struct Bounds { double min_x, max_x, min_y, max_y; };
// Privileged simulator config; goals are never neural observation features.
struct PedestrianConfig
{
  std::string id;
  Vec2 start, goal;
  double heading_rad{0}, speed_mps{1.2}, radius_m{0.3}, height_m{1.7};
};
struct MotionConfig
{
  double horizon_s{2}, acceleration_mps2{2}, clearance_m{0.15};
};
enum class Phase { Walking, Blocked, Arrived };
struct PedestrianState
{
  Vec2 position, velocity;
  double heading_rad{0};
  Phase phase{Phase::Walking};
};
// Current simulator state; does not expose a future trajectory to the controller.
struct MovingBody { Vec2 position, velocity; double radius_m; };

// Deterministic predictive steering from a shared snapshot, with simultaneous
// commits. A heuristic environment controller, not ORCA or a learned model.
class Crowd
{
public:
  Crowd(std::vector<PedestrianConfig> configs, Bounds bounds,
      MotionConfig motion = {}, std::vector<Bounds> obstacles = {});
  void Reset();
  void Step(double dt_s, const std::vector<MovingBody> &external = {});
  void Stop();
  const std::vector<PedestrianState> &States() const { return states_; }
  const std::vector<PedestrianConfig> &Configs() const { return configs_; }
private:
  Vec2 ChooseVelocity(std::size_t index, double dt,
      const std::vector<MovingBody> &external) const;
  std::vector<PedestrianConfig> configs_;
  std::vector<PedestrianState> states_;
  Bounds bounds_;
  MotionConfig motion_;
  std::vector<Bounds> obstacles_;
};
void Validate(const PedestrianConfig &config);
void Validate(Bounds bounds);
bool Inside(Vec2 point, double radius, Bounds bounds);
bool Intersects(Vec2 start, Vec2 end, Bounds obstacle, double radius);
double SweptDistance(Vec2 relative_start, Vec2 relative_end);
}  // namespace mlai::sim
