#include "mlai_sim/behavior.hpp"
#include "mlai_sim/scenario.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/world_control.pb.h>
#include <gz/sim/Model.hh>
#include <gz/sim/Server.hh>
#include <gz/sim/ServerConfig.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/World.hh>
#include <gz/sim/components/Collision.hh>
#include <gz/sim/components/Geometry.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/World.hh>
#include <gz/transport/Node.hh>
#include <sdf/Geometry.hh>
using namespace mlai::sim;
void Check(bool ok,const std::string &message){if(!ok)throw std::runtime_error(message);}
void Near(double a,double b){Check(std::abs(a-b)<1e-7,"Reset/freeze pose mismatch");}
class Observer final: public gz::sim::System, public gz::sim::ISystemPostUpdate
{
public:
  Scenario scenario;
  std::map<std::string,gz::math::Pose3d> poses, previous;
  std::string world;
  double time_s{0}, minimum_gap{1e30};
  int cylinders{0};
  explicit Observer(Scenario config):scenario(std::move(config)){}
  void PostUpdate(const gz::sim::UpdateInfo &info,const gz::sim::EntityComponentManager &ecm) override
  {
    const auto now=std::chrono::duration<double>(info.simTime).count();
    if(now<time_s)previous.clear();
    time_s=now;
    poses.clear();
    ecm.Each<gz::sim::components::Model,gz::sim::components::Name>(
        [&](const auto entity,const auto *,const auto *name)
        {poses[name->Data()]=gz::sim::worldPose(entity,ecm);return true;});
    ecm.Each<gz::sim::components::World,gz::sim::components::Name>(
        [&](const auto,const auto *,const auto *name){world=name->Data();return true;});
    cylinders=0;
    ecm.Each<gz::sim::components::Collision,gz::sim::components::Geometry>(
        [&](const auto,const auto *,const auto *geometry)
        {if(geometry->Data().Type()==sdf::GeometryType::CYLINDER)++cylinders;return true;});
    for(std::size_t i=0;i<scenario.pedestrians.size();++i)
    {
      const auto &c=scenario.pedestrians[i];
      if(!poses.count(c.id))continue;
      const auto p=poses.at(c.id).Pos();
      Check(Inside({p.X(),p.Y()},c.radius_m,scenario.bounds),"Applied pose outside bounds");
      if (poses.count("blocker"))
      {
        const auto before = previous.count(c.id) ? previous.at(c.id).Pos() : p;
        Check(!Intersects({before.X(),before.Y()},{p.X(),p.Y()},
            {-0.4,0.4,-0.8,0.8},c.radius_m),"SDF obstacle was ignored or crossed");
      }
      for(std::size_t j=0;j<i;++j)
      {
        const auto &d=scenario.pedestrians[j];
        const auto q=poses.at(d.id).Pos();
        double gap=std::hypot(p.X()-q.X(),p.Y()-q.Y())-c.radius_m-d.radius_m;
        if(previous.count(c.id)&&previous.count(d.id))
        {
          const auto a=previous.at(c.id).Pos(), b=previous.at(d.id).Pos();
          gap=SweptDistance({a.X()-b.X(),a.Y()-b.Y()},{p.X()-q.X(),p.Y()-q.Y()})-c.radius_m-d.radius_m;
        }
        minimum_gap=std::min(minimum_gap,gap);
        Check(gap>=-1e-7,"Applied Gazebo pedestrians overlapped");
      }
      if(!scenario.robot.model.empty()&&poses.count(scenario.robot.model))
      {
        const auto q=poses.at(scenario.robot.model).Pos();
        Check(std::hypot(p.X()-q.X(),p.Y()-q.Y())>=c.radius_m+scenario.robot.radius_m-1e-7,
            "Robot fixture overlapped pedestrian");
      }
    }
    previous=poses;
  }
};
void Reset(gz::sim::Server &server,const std::string &world)
{
  gz::transport::Node node;
  gz::msgs::WorldControl request;request.mutable_reset()->set_all(true);
  gz::msgs::Boolean reply;bool result=false;
  Check(node.Request("/world/"+world+"/control",request,2000,reply,result)&&result&&reply.data(),"Reset service failed");
  for(int i=0;i<5;++i)Check(server.RunOnce(true),"Reset step failed");
}
void CheckScene(const std::string &path)
{
  const auto scenario=LoadScenario((std::filesystem::path(path).parent_path()/"pedestrians.yaml").string());
  gz::sim::ServerConfig config;Check(config.SetSdfFile(path),"Cannot load scene");
  gz::sim::Server server(config);server.SetUpdatePeriod(std::chrono::nanoseconds(1));
  auto observer=std::make_shared<Observer>(scenario);
  Check(server.AddSystem(observer).value_or(false),"Cannot attach observer");
  Check(server.RunOnce(true)&&server.RunOnce(true),"Paused initialization failed");
  Check(observer->cylinders==4,"Cylinders not created");
  for(const auto &p:scenario.pedestrians)
  {Near(observer->poses.at(p.id).Pos().X(),p.start.x);Near(observer->poses.at(p.id).Pos().Y(),p.start.y);}
  Check(server.Run(true,200,false),"Motion failed");
  const auto snapshot=observer->poses;
  Check(std::abs(snapshot.at("pedestrian_west").Pos().Y())>0.01,"No pedestrian interaction in Gazebo");
  for(int i=0;i<20;++i)Check(server.RunOnce(true),"Pause failed");
  for(const auto &p:scenario.pedestrians)
  {Near(observer->poses.at(p.id).Pos().X(),snapshot.at(p.id).Pos().X());Near(observer->poses.at(p.id).Pos().Y(),snapshot.at(p.id).Pos().Y());}
  Reset(server,observer->world);
  Check(server.Run(true,200,false),"Replay failed");
  for(const auto &p:scenario.pedestrians)
  {Near(observer->poses.at(p.id).Pos().X(),snapshot.at(p.id).Pos().X());Near(observer->poses.at(p.id).Pos().Y(),snapshot.at(p.id).Pos().Y());}
  Check(server.Run(true,3000,false),"Full episode failed");
  for(const auto &p:scenario.pedestrians)
  {
    const auto actual=observer->poses.at(p.id).Pos();
    Check(std::hypot(actual.X()-p.goal.x,actual.Y()-p.goal.y)<0.07,"Gazebo goal not reached: "+p.id);
  }
  std::cout<<observer->world<<": reactive paths, swept separation, pause/reset/replay and arrival passed\n";
}
class RobotDriver final:public gz::sim::System,public gz::sim::ISystemPreUpdate
{
  void PreUpdate(const gz::sim::UpdateInfo &info,gz::sim::EntityComponentManager &ecm)override
  {
    if(info.paused)return;
    const auto robot=ecm.EntityByComponents(gz::sim::components::Model(),gz::sim::components::Name("robot_proxy"));
    const auto t=std::chrono::duration<double>(info.simTime).count();
    gz::sim::Model(robot).SetWorldPoseCmd(ecm,{0,-2+t,0,0,0,0});
  }
};
void CheckFixtures(const std::string &path,const std::filesystem::path &scratch)
{
  std::ifstream input(path);std::ostringstream buffer;buffer<<input.rdbuf();
  const auto original=buffer.str();
  for(bool robot:{false,true})
  {
    const auto yaml=scratch/(robot?"robot.yaml":"obstacle.yaml");
    {
      std::ofstream out(yaml);
      out<<"schema_version: 2\nframe: world\nduration_s: "<<(robot?2.5:30)
         <<"\nbounds: [-5.8, 5.8, -3.8, 3.8]\n";
      if(robot)out<<"robot: {model: robot_proxy, radius_m: 0.45}\n";
      out<<"pedestrians:\n  - {id: pedestrian_probe, start: [-3, 0], goal: [3, 0]}\n";
    }
    auto xml=original;
    const auto a=xml.find("<scenario>")+10,b=xml.find("</scenario>",a);
    xml.replace(a,b-a,yaml.string());
    const std::string model=robot?
        "<model name='robot_proxy'><static>true</static><pose>0 -2 0 0 0 0</pose><link name='body'>"
        "<pose>0 0 0.4 0 0 0</pose><collision name='body'><geometry><cylinder><radius>0.45</radius>"
        "<length>0.8</length></cylinder></geometry></collision></link></model>":
        "<model name='blocker'><static>true</static><pose>0 0 0.5 0 0 0</pose><link name='body'>"
        "<collision name='body'><geometry><box><size>0.8 1.6 1</size></box></geometry></collision></link></model>";
    xml.insert(xml.rfind("</world>"),model);
    const auto scenario=LoadScenario(yaml.string());
    gz::sim::ServerConfig config;config.SetSdfString(xml);
    gz::sim::Server server(config);server.SetUpdatePeriod(std::chrono::nanoseconds(1));
    if(robot)Check(server.AddSystem(std::make_shared<RobotDriver>()).value_or(false),"Cannot attach robot driver");
    auto observer=std::make_shared<Observer>(scenario);server.AddSystem(observer);
    Check(server.Run(true,robot?270:3200,false),"Fixture run failed");
    const auto final=observer->poses.at("pedestrian_probe").Pos();
    if(robot)
    {
      Check(final.X()<0.5,"Robot test did not stop before distant goal");
      Check(std::abs(final.Y())>0.05||final.X()<-0.5,"Robot did not affect motion");
      Check(server.Run(true,100,false),"Freeze run failed");
      Near(observer->poses.at("pedestrian_probe").Pos().X(),final.X());
      Near(observer->poses.at("pedestrian_probe").Pos().Y(),final.Y());
    }
    else Check(std::hypot(final.X()-3,final.Y())<0.07,"Did not route around SDF obstacle");
    std::cout<<(robot?"Moving robot response and mid-route duration freeze":"SDF collision geometry avoidance")<<" passed\n";
  }
}
int main(int argc,char **argv)
{
  try
  {
    Check(argc==2,"Expected SDF path");
    const auto partition="mlai-reactive-test-"+std::to_string(getpid());
    setenv("GZ_PARTITION",partition.c_str(),1);
    const auto scratch=std::filesystem::temp_directory_path()/partition;
    std::filesystem::create_directory(scratch);
    setenv("GZ_HOMEDIR",scratch.c_str(),1);
    CheckScene(argv[1]);CheckFixtures(argv[1],scratch);
  }
  catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 1;}
}
