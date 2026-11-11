#include "mlai_sim/behavior.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <regex>
#include <stdexcept>
#include <utility>

namespace mlai::sim
{
namespace
{
Vec2 Add(Vec2 a, Vec2 b) { return {a.x+b.x, a.y+b.y}; }
Vec2 Sub(Vec2 a, Vec2 b) { return {a.x-b.x, a.y-b.y}; }
Vec2 Mul(Vec2 a, double b) { return {a.x*b, a.y*b}; }
double Dot(Vec2 a, Vec2 b) { return a.x*b.x + a.y*b.y; }
double Norm(Vec2 a) { return std::hypot(a.x, a.y); }
bool Finite(Vec2 p) { return std::isfinite(p.x) && std::isfinite(p.y); }
Vec2 Accelerate(Vec2 current, Vec2 target, double limit)
{
  const auto delta = Sub(target, current);
  const auto length = Norm(delta);
  return length <= limit ? target : Add(current, Mul(delta, limit/length));
}
Vec2 Target(const PedestrianConfig &c, Vec2 position, double angle, double fraction,
    double acceleration)
{
  const auto direction = Sub(c.goal, position);
  const auto distance = Norm(direction);
  if (distance < 0.04) return {};
  const double speed = fraction * std::min(c.speed_mps,
      std::sqrt(2*acceleration*std::max(0., distance-0.04)));
  return {speed*(direction.x*std::cos(angle)-direction.y*std::sin(angle))/distance,
          speed*(direction.x*std::sin(angle)+direction.y*std::cos(angle))/distance};
}
}
void Validate(const PedestrianConfig &c)
{
  if (!std::regex_match(c.id, std::regex("[A-Za-z][A-Za-z0-9_]{0,63}")) ||
      !Finite(c.start) || !Finite(c.goal) || !std::isfinite(c.heading_rad) ||
      !std::isfinite(c.speed_mps) || c.speed_mps <= 0 || c.speed_mps > 5 ||
      !std::isfinite(c.radius_m) || c.radius_m <= 0 || c.radius_m > 2 ||
      !std::isfinite(c.height_m) || c.height_m <= 0 || c.height_m > 3)
    throw std::invalid_argument("Invalid pedestrian config: " + c.id);
}
void Validate(Bounds b)
{
  if (!std::isfinite(b.min_x) || !std::isfinite(b.max_x) ||
      !std::isfinite(b.min_y) || !std::isfinite(b.max_y) ||
      b.min_x >= b.max_x || b.min_y >= b.max_y)
    throw std::invalid_argument("Invalid rectangle");
}
bool Inside(Vec2 p, double r, Bounds b)
{
  return p.x-r >= b.min_x && p.x+r <= b.max_x &&
         p.y-r >= b.min_y && p.y+r <= b.max_y;
}
bool Intersects(Vec2 start, Vec2 end, Bounds b, double r)
{
  // Conservative segment intersection with a radius-expanded rectangle.
  double first = 0, last = 1;
  for (const auto &axis : {std::array<double, 4>{start.x, end.x-start.x, b.min_x-r, b.max_x+r},
                          std::array<double, 4>{start.y, end.y-start.y, b.min_y-r, b.max_y+r}})
  {
    if (std::abs(axis[1]) < 1e-12)
    {
      if (axis[0] < axis[2] || axis[0] > axis[3]) return false;
      continue;
    }
    double a = (axis[2]-axis[0])/axis[1], z = (axis[3]-axis[0])/axis[1];
    if (a > z) std::swap(a, z);
    first = std::max(first, a);
    last = std::min(last, z);
    if (first > last) return false;
  }
  return true;
}
double SweptDistance(Vec2 start, Vec2 end)
{
  const auto delta = Sub(end, start);
  const double squared = Dot(delta, delta);
  const double t = squared > 1e-20 ? std::clamp(-Dot(start, delta)/squared, 0.0, 1.0) : 0;
  return Norm(Add(start, Mul(delta, t)));
}
Crowd::Crowd(std::vector<PedestrianConfig> configs, Bounds bounds,
    MotionConfig motion, std::vector<Bounds> obstacles)
  : configs_(std::move(configs)), bounds_(bounds), motion_(motion), obstacles_(std::move(obstacles))
{
  Validate(bounds_);
  if (configs_.empty() || configs_.size() > 64 || !std::isfinite(motion.horizon_s) ||
      motion.horizon_s < 0.5 || motion.horizon_s > 5 ||
      !std::isfinite(motion.acceleration_mps2) || motion.acceleration_mps2 <= 0 ||
      motion.acceleration_mps2 > 10 || !std::isfinite(motion.clearance_m) ||
      motion.clearance_m < 0 || motion.clearance_m > 1)
    throw std::invalid_argument("Invalid crowd/motion configuration");
  std::sort(configs_.begin(), configs_.end(), [](const auto &a, const auto &b) { return a.id < b.id; });
  for (const auto &obstacle : obstacles_) Validate(obstacle);
  for (std::size_t i = 0; i < configs_.size(); ++i)
  {
    const auto &c = configs_[i];
    Validate(c);
    if (!Inside(c.start, c.radius_m, bounds_) || !Inside(c.goal, c.radius_m, bounds_))
      throw std::invalid_argument("Start/goal outside footprint bounds: " + c.id);
    for (const auto &obstacle : obstacles_)
      if (Intersects(c.start, c.start, obstacle, c.radius_m) ||
          Intersects(c.goal, c.goal, obstacle, c.radius_m))
        throw std::invalid_argument("Start/goal intersects static obstacle: " + c.id);
    for (std::size_t j = 0; j < i; ++j)
      if (c.id == configs_[j].id || Norm(Sub(c.start, configs_[j].start)) < c.radius_m+configs_[j].radius_m)
        throw std::invalid_argument("Duplicate ID or overlapping starts: " + c.id);
  }
  Reset();
}
void Crowd::Reset()
{
  states_.clear();
  for (const auto &c : configs_)
    states_.push_back({c.start, {}, c.heading_rad,
        Norm(Sub(c.start, c.goal)) < 0.06 ? Phase::Arrived : Phase::Walking});
}
Vec2 Crowd::ChooseVelocity(std::size_t index, double dt,
    const std::vector<MovingBody> &external) const
{
  const auto &c = configs_[index];
  const auto &state = states_[index];
  const auto goal_velocity = Target(c, state.position, 0, 1, motion_.acceleration_mps2);
  auto preferred = goal_velocity;
  const auto steer = [&](const MovingBody &other)
  {
    const auto toward = Sub(other.position, state.position);
    const auto distance = Norm(toward);
    if (distance < 1e-9) return;
    const double separation = c.radius_m+other.radius_m+motion_.clearance_m;
    const auto relative_velocity = Sub(goal_velocity, other.velocity);
    const double approach = Dot(toward, relative_velocity);
    const double t = std::clamp(approach/std::max(1e-12, Dot(relative_velocity, relative_velocity)),
        0., motion_.horizon_s);
    const double predicted = Norm(Sub(toward, Mul(relative_velocity, t)));
    if (approach > 0 && predicted < separation+0.25)
      preferred = Add(preferred, Mul({toward.y/distance, -toward.x/distance}, c.speed_mps));
    const double repulsion = std::max(0., (separation+0.8-distance)/0.8);
    preferred = Sub(preferred, Mul(toward, 1.5*c.speed_mps*repulsion/distance));
  };
  for (std::size_t j = 0; j < states_.size(); ++j)
    if (j != index) steer({states_[j].position, states_[j].velocity, configs_[j].radius_m});
  for (const auto &body : external) steer(body);
  for (const auto &box : obstacles_)
    if (Intersects(state.position, c.goal, box, c.radius_m+motion_.clearance_m))
      steer({{(box.min_x+box.max_x)/2, (box.min_y+box.max_y)/2}, {},
          std::hypot(box.max_x-box.min_x, box.max_y-box.min_y)/2});
  if (Norm(preferred) > c.speed_mps) preferred = Mul(preferred, c.speed_mps/Norm(preferred));
  Vec2 best{};
  double best_cost = std::numeric_limits<double>::infinity();
  // Right-first order resolves symmetric passing choices without random draws.
  for (const double angle : {0., -0.26, 0.26, -0.52, 0.52, -0.79, 0.79,
                             -1.05, 1.05, -1.57, 1.57, -2.1, 2.1, 3.141592653589793})
    for (const double fraction : {1., 0.5, 0.})
    {
      Vec2 position = state.position, velocity = state.velocity;
      const auto requested = Target(c, position, angle, fraction, motion_.acceleration_mps2);
      double cost = Norm(Sub(requested, preferred));
      const double prediction_dt = motion_.horizon_s/12;
      for (int k = 0; k < 12; ++k)
      {
        const auto previous = position;
        velocity = Norm(Sub(position, c.goal)) < 0.06 ? Vec2{} :
            Accelerate(velocity, requested, motion_.acceleration_mps2*prediction_dt);
        position = Add(position, Mul(velocity, prediction_dt));
        if (SweptDistance(Sub(previous, c.goal), Sub(position, c.goal)) < 0.06)
        {
          position = c.goal;
          velocity = {};
        }
        if (!Inside(position, c.radius_m, bounds_)) cost += 1000;
        for (const auto &obstacle : obstacles_)
          if (Intersects(previous, position, obstacle, c.radius_m+motion_.clearance_m)) cost += 1000;
        const auto interaction = [&](const MovingBody &other)
        {
          const auto other_before = Add(other.position, Mul(other.velocity, k*prediction_dt));
          const auto other_after = Add(other.position, Mul(other.velocity, (k+1)*prediction_dt));
          const double gap = SweptDistance(Sub(previous, other_before), Sub(position, other_after)) -
              c.radius_m-other.radius_m;
          if (gap < motion_.clearance_m) cost += 1000 + 100*(motion_.clearance_m-gap);
          cost += 0.08*std::pow(std::max(0., 1.-gap), 2)*prediction_dt;
        };
        for (std::size_t j = 0; j < states_.size(); ++j)
          if (j != index) interaction({states_[j].position, states_[j].velocity, configs_[j].radius_m});
        for (const auto &other : external) interaction(other);
      }
      cost += Norm(Sub(c.goal, position));
      if (cost < best_cost-1e-9)
      {
        best_cost = cost;
        best = Accelerate(state.velocity, requested, motion_.acceleration_mps2*dt);
      }
    }
  return best;
}
void Crowd::Step(double dt, const std::vector<MovingBody> &external)
{
  if (!std::isfinite(dt) || dt < 0 || dt > 0.05+1e-12)
    throw std::invalid_argument("Crowd step must be in [0, 0.05] seconds");
  for (const auto &body : external)
    if (!Finite(body.position) || !Finite(body.velocity) || !std::isfinite(body.radius_m) || body.radius_m <= 0)
      throw std::invalid_argument("Invalid external body");
  if (dt == 0) return;
  auto next = states_;
  for (std::size_t i = 0; i < states_.size(); ++i)
  {
    const auto &c = configs_[i];
    if (Norm(Sub(states_[i].position, c.goal)) < 0.06 &&
        Norm(states_[i].velocity) <= motion_.acceleration_mps2*dt)
    {
      next[i].velocity = {};
      next[i].phase = Phase::Arrived;
      continue;
    }
    next[i].velocity = ChooseVelocity(i, dt, external);
    next[i].position = Add(states_[i].position, Mul(next[i].velocity, dt));
    next[i].phase = Norm(next[i].velocity) > 0.01 ? Phase::Walking : Phase::Blocked;
  }
  const auto freeze = [&](std::size_t i)
  {
    const bool moving = Norm(Sub(next[i].position, states_[i].position)) > 0;
    next[i].position = states_[i].position;
    next[i].velocity = {};
    if (next[i].phase != Phase::Arrived) next[i].phase = Phase::Blocked;
    return moving;
  };
  // Emergency stops override acceleration bounds. An uncontrolled external robot
  // can still drive into a stopped pedestrian; this is not a safety guarantee.
  for (std::size_t pass = 0; pass <= states_.size(); ++pass)
  {
    bool changed = false;
    for (std::size_t i = 0; i < states_.size(); ++i)
    {
      if (!Inside(next[i].position, configs_[i].radius_m, bounds_)) changed |= freeze(i);
      for (const auto &obstacle : obstacles_)
        if (Intersects(states_[i].position, next[i].position, obstacle, configs_[i].radius_m))
          changed |= freeze(i);
      for (const auto &body : external)
        if (SweptDistance(Sub(states_[i].position, body.position),
            Sub(next[i].position, Add(body.position, Mul(body.velocity, dt)))) <
            configs_[i].radius_m+body.radius_m) changed |= freeze(i);
      for (std::size_t j = 0; j < i; ++j)
        if (SweptDistance(Sub(states_[i].position, states_[j].position),
            Sub(next[i].position, next[j].position)) < configs_[i].radius_m+configs_[j].radius_m)
        { changed |= freeze(i); changed |= freeze(j); }
    }
    if (!changed) break;
  }
  for (auto &state : next)
    if (Norm(state.velocity) > 1e-8) state.heading_rad = std::atan2(state.velocity.y, state.velocity.x);
  states_ = std::move(next);
}
void Crowd::Stop()
{
  for (auto &state : states_) state.velocity = {};
}
}  // namespace mlai::sim
