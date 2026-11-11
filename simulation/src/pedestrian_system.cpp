#include "mlai_sim/behavior.hpp"
#include "mlai_sim/scenario.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <gz/common/Console.hh>
#include <gz/common/SystemPaths.hh>
#include <gz/msgs/Utility.hh>
#include <gz/msgs/pose_v.pb.h>
#include <gz/plugin/Register.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/SdfEntityCreator.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/Collision.hh>
#include <gz/sim/components/Geometry.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/ParentEntity.hh>
#include <sdf/Box.hh>
#include <sdf/Cylinder.hh>
#include <sdf/Plane.hh>
#include <sdf/Sphere.hh>
#include <gz/transport/Node.hh>
#include <sdf/Root.hh>

namespace mlai::sim
{
class PedestrianSystem final : public gz::sim::System,
    public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate,
    public gz::sim::ISystemPostUpdate, public gz::sim::ISystemReset
{
public:
  void Configure(const gz::sim::Entity &world,
      const std::shared_ptr<const sdf::Element> &sdf,
      gz::sim::EntityComponentManager &ecm, gz::sim::EventManager &events) override
  {
    if (!gz::sim::World(world).Valid(ecm) || !sdf->HasElement("scenario"))
      throw std::runtime_error("PedestrianSystem requires a world and <scenario> YAML path");
    const auto requested = sdf->Get<std::string>("scenario");
    gz::common::SystemPaths paths;
    paths.SetFilePathEnv("GZ_SIM_RESOURCE_PATH");
    const auto path = paths.FindFile(requested, false, false);
    try
    {
      if (path.empty())
        throw std::runtime_error("Cannot find " + requested +
            "; set GZ_SIM_RESOURCE_PATH to the simulation/scenes directory");
      scenario_ = LoadScenario(path);
      // Validate every name before creating any entities.
      for (const auto &config : scenario_.pedestrians)
        if (gz::sim::World(world).ModelByName(ecm, config.id) != gz::sim::kNullEntity)
          throw std::runtime_error("Model name already exists: " + config.id);
      world_ = world;
      // World plugins configure before Gazebo finishes creating scene models.
      // Spawn pedestrians now so full reset retains them in the initial ECM;
      // resolve scene obstacles and the optional robot at the first update.
      crowd_ = std::make_unique<Crowd>(scenario_.pedestrians, scenario_.bounds, scenario_.motion);
      gz::sim::SdfEntityCreator creator(ecm, events);
      for (const auto &config : scenario_.pedestrians)
      {
        sdf::Root root;
        const auto errors = root.LoadSdfString(CylinderSdf(config));
        if (!errors.empty() || !root.Model())
          throw std::runtime_error("Could not construct pedestrian cylinder: " + config.id);
        const auto entity = creator.CreateEntities(root.Model());
        creator.SetParent(entity, world);
        entities_.push_back(entity);

      }
      const auto name = gz::sim::World(world).Name(ecm).value();
      const auto topic = "/world/" + name + "/mlai/ground_truth/pedestrians";
      publisher_ = node_.Advertise<gz::msgs::Pose_V>(topic);
      gzmsg << "[MLAI pedestrians] Loaded " << crowd_->Configs().size() << " cylinders from "
            << path << "; motion duration " << scenario_.duration_s
            << " simulation seconds. Privileged poses: " << topic << '\n';
    }
    catch (const std::exception &error)
    {
      gzerr << "[MLAI pedestrians] " << path << ": " << error.what() << '\n';
      throw;
    }
  }

  void PreUpdate(const gz::sim::UpdateInfo &info,
      gz::sim::EntityComponentManager &ecm) override
  {
    if (!initialized_)
    {
      for (const auto &config : scenario_.pedestrians)
      {
        int matches = 0;
        ecm.Each<gz::sim::components::Model, gz::sim::components::Name,
                 gz::sim::components::ParentEntity>([&](const auto, const auto *,
                     const auto *name, const auto *parent)
          { if (parent->Data() == world_ && name->Data() == config.id) ++matches; return true; });
        if (matches != 1) throw std::runtime_error("Pedestrian model name collision: " + config.id);
      }
      if (!scenario_.robot.model.empty() &&
          gz::sim::World(world_).ModelByName(ecm, scenario_.robot.model) == gz::sim::kNullEntity)
        throw std::runtime_error("Configured robot model is absent: " + scenario_.robot.model);
      crowd_ = std::make_unique<Crowd>(scenario_.pedestrians, scenario_.bounds,
          scenario_.motion, ReadObstacles(ecm));
      initialized_ = true;
    }
    if (info.paused) return;
    const double dt = std::chrono::duration<double>(info.dt).count();
    if (dt <= 0) return;
    const double advance = std::min(dt, std::max(0.0, scenario_.duration_s - elapsed_s_));
    std::vector<MovingBody> external;
    if (!scenario_.robot.model.empty())
    {
      const auto robot = gz::sim::World(world_).ModelByName(ecm, scenario_.robot.model);
      if (robot == gz::sim::kNullEntity)
        throw std::runtime_error("Configured robot disappeared; refusing to ignore it");
      const auto pose = gz::sim::worldPose(robot, ecm);
      Vec2 position{pose.Pos().X(), pose.Pos().Y()};
      Vec2 velocity{};
      if (robot_history_)
        velocity = {(position.x-robot_position_.x)/dt, (position.y-robot_position_.y)/dt};
      robot_position_ = position;
      robot_history_ = true;
      external.push_back({position, velocity, scenario_.robot.radius_m});
    }
    double remaining = advance;
    while (remaining > 1e-12)
    {
      const double step = std::min(0.05, remaining);
      crowd_->Step(step, external);
      for (auto &body : external)
      {
        body.position.x += body.velocity.x*step;
        body.position.y += body.velocity.y*step;
      }
      remaining -= step;
    }
    if (advance == 0) crowd_->Stop();
    elapsed_s_ = std::min(scenario_.duration_s, elapsed_s_ + advance);
    Apply(ecm);
  }

  void PostUpdate(const gz::sim::UpdateInfo &info,
      const gz::sim::EntityComponentManager &ecm) override
  {
    // At most 10 Hz, in simulation time, with actual applied Gazebo poses.
    const double now = std::chrono::duration<double>(info.simTime).count();
    if (info.paused || now + 1e-9 < next_publish_s_) return;
    next_publish_s_ = now + 0.1;
    gz::msgs::Pose_V message;
    gz::msgs::Set(message.mutable_header()->mutable_stamp(), info.simTime);
    auto *frame = message.mutable_header()->add_data();
    frame->set_key("frame_id");
    frame->add_value("world");
    auto *source = message.mutable_header()->add_data();
    source->set_key("source");
    source->add_value("privileged_simulator_ground_truth");
    for (std::size_t i = 0; i < entities_.size(); ++i)
    {
      auto *pose = message.add_pose();
      gz::msgs::Set(pose, gz::sim::worldPose(entities_[i], ecm));
      pose->set_name(crowd_->Configs()[i].id);
    }
    publisher_.Publish(message);
  }

  void Reset(const gz::sim::UpdateInfo &,
      gz::sim::EntityComponentManager &ecm) override
  {
    elapsed_s_ = 0;
    next_publish_s_ = 0;
    robot_history_ = false;
    crowd_->Reset();
    Apply(ecm);
  }

private:
  std::vector<Bounds> ReadObstacles(const gz::sim::EntityComponentManager &ecm) const
  {
    std::vector<Bounds> obstacles;
    double max_height = 0;
    for (const auto &c : scenario_.pedestrians) max_height = std::max(max_height, c.height_m);
    ecm.Each<gz::sim::components::Collision, gz::sim::components::Geometry>(
        [&](const auto entity, const auto *, const auto *geometry)
        {
          auto owner = entity;
          auto model = gz::sim::kNullEntity;
          while (owner != world_ && owner != gz::sim::kNullEntity)
          {
            if (ecm.Component<gz::sim::components::Model>(owner)) model = owner;
            const auto *parent = ecm.Component<gz::sim::components::ParentEntity>(owner);
            owner = parent ? parent->Data() : gz::sim::kNullEntity;
          }
          if (model == gz::sim::kNullEntity ||
              !gz::sim::Model(model).Static(ecm)) return true;
          if (std::find(entities_.begin(), entities_.end(), model) != entities_.end()) return true;
          if (!scenario_.robot.model.empty() &&
              gz::sim::Model(model).Name(ecm) == scenario_.robot.model) return true;
          const auto pose = gz::sim::worldPose(entity, ecm);
          const auto &shape = geometry->Data();
          gz::math::Vector3d half;
          if (shape.Type() == sdf::GeometryType::BOX) half = shape.BoxShape()->Size()/2;
          else if (shape.Type() == sdf::GeometryType::CYLINDER)
            half.Set(shape.CylinderShape()->Radius(), shape.CylinderShape()->Radius(),
                shape.CylinderShape()->Length()/2);
          else if (shape.Type() == sdf::GeometryType::SPHERE)
            half.Set(shape.SphereShape()->Radius(), shape.SphereShape()->Radius(), shape.SphereShape()->Radius());
          else if (shape.Type() == sdf::GeometryType::PLANE &&
              std::abs(shape.PlaneShape()->Normal().Z()) > 1-1e-6 &&
              std::abs(pose.Pos().Z()) < 0.02 &&
              std::abs(pose.Rot().Roll()) < 1e-6 && std::abs(pose.Rot().Pitch()) < 1e-6)
            return true;
          else throw std::runtime_error("Reactive motion supports static box/cylinder/sphere collisions only");
          gz::math::Vector3d minimum(1e30, 1e30, 1e30), maximum(-1e30, -1e30, -1e30);
          for (int x : {-1, 1}) for (int y : {-1, 1}) for (int z : {-1, 1})
          {
            const auto point = pose.Pos()+pose.Rot().RotateVector(
                gz::math::Vector3d(x*half.X(), y*half.Y(), z*half.Z()));
            minimum.Min(point);
            maximum.Max(point);
          }
          // Ground at z=0 and objects wholly above all pedestrians are excluded.
          if (maximum.Z() <= 0.02 || minimum.Z() >= max_height) return true;
          obstacles.push_back({minimum.X(), maximum.X(), minimum.Y(), maximum.Y()});
          return true;
        });
    return obstacles;
  }

  static std::string CylinderSdf(const PedestrianConfig &c)
  {
    // Kinematic motion: static bodies are repositioned by the plugin. Their
    // geometry is not a contact-dynamics model of a walking human.
    std::ostringstream xml;
    xml.precision(17);
    xml << "<sdf version='1.10'><model name='" << c.id << "'>"
        << "<static>true</static><pose>" << c.start.x << ' ' << c.start.y
        << " 0 0 0 " << c.heading_rad << "</pose><link name='body'><pose>0 0 "
        << c.height_m / 2 << " 0 0 0</pose>";
    const std::string geometry = "<geometry><cylinder><radius>" +
        std::to_string(c.radius_m) + "</radius><length>" + std::to_string(c.height_m) +
        "</length></cylinder></geometry>";
    xml << "<collision name='footprint'>" << geometry << "</collision>"
        << "<visual name='cylinder'>" << geometry
        << "<material><ambient>0.15 0.55 0.85 1</ambient>"
        << "<diffuse>0.15 0.55 0.85 1</diffuse></material></visual>"
        << "</link></model></sdf>";
    return xml.str();
  }

  void Apply(gz::sim::EntityComponentManager &ecm)
  {
    for (std::size_t i = 0; i < entities_.size(); ++i)
    {
      const auto &state = crowd_->States()[i];
      gz::sim::Model(entities_[i]).SetWorldPoseCmd(ecm,
          {state.position.x, state.position.y, 0, 0, 0, state.heading_rad});
    }
  }

  Scenario scenario_;
  std::unique_ptr<Crowd> crowd_;
  gz::sim::Entity world_{gz::sim::kNullEntity};
  Vec2 robot_position_;
  bool robot_history_{false};
  bool initialized_{false};
  std::vector<gz::sim::Entity> entities_;
  double elapsed_s_{0};
  double next_publish_s_{0};
  gz::transport::Node node_;
  gz::transport::Node::Publisher publisher_;
};
}  // namespace mlai::sim

GZ_ADD_PLUGIN(mlai::sim::PedestrianSystem, gz::sim::System,
    mlai::sim::PedestrianSystem::ISystemConfigure,
    mlai::sim::PedestrianSystem::ISystemPreUpdate,
    mlai::sim::PedestrianSystem::ISystemPostUpdate,
    mlai::sim::PedestrianSystem::ISystemReset)
