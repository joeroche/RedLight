#include "mlai_sim/behavior.hpp"
#include "mlai_sim/scenario.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace mlai::sim;
void Check(bool condition, const std::string &message)
{
  if (!condition) throw std::runtime_error(message);
}
void Near(double a, double b) { Check(std::abs(a-b)<1e-9, "Replay differs"); }
template<class F> void Reject(F action)
{
  bool rejected = false;
  try { action(); } catch (const std::exception &) { rejected = true; }
  Check(rejected, "Invalid input accepted");
}
PedestrianConfig Agent(std::string name, Vec2 start, Vec2 goal)
{
  PedestrianConfig c;
  c.id = std::move(name); c.start = start; c.goal = goal;
  return c;
}
void Run(Crowd &crowd, int steps)
{
  for (int i=0; i<steps; ++i) crowd.Step(0.05);
}
void Arrived(const Crowd &crowd)
{
  for (std::size_t i=0; i<crowd.States().size(); ++i)
  {
    const auto &p = crowd.States()[i].position;
    const auto &g = crowd.Configs()[i].goal;
    Check(std::hypot(p.x-g.x,p.y-g.y)<0.07, "Did not reach goal: "+crowd.Configs()[i].id+
        " at "+std::to_string(p.x)+","+std::to_string(p.y));
  }
}
int main(int argc, char **argv)
{
  try
  {
    Check(argc==2,"Expected scene directory");
    const Bounds bounds{-6,6,-5,5};
    auto a = Agent("a",{-3,0},{3,0});
    Crowd alone({a},bounds);
    for (int k=0;k<300;++k)
    {
      const auto old=alone.States()[0].velocity;
      alone.Step(0.05);
      const auto v=alone.States()[0].velocity;
      Check(std::hypot(v.x,v.y)<=1.2+1e-9,"Speed bound exceeded");
      Check(std::hypot(v.x-old.x,v.y-old.y)<=0.1+1e-9,"Acceleration bound exceeded in free space");
    }
    Arrived(alone);
    std::cout << "Free-space bounds/arrival passed" << std::endl;
    const auto stopped=alone.States()[0].position;
    Run(alone,10); Near(alone.States()[0].position.x,stopped.x);
    alone.Reset(); Near(alone.States()[0].position.x,-3);
    const auto initial=alone.States(); alone.Step(0);
    Near(alone.States()[0].position.x,initial[0].position.x);
    Reject([&]{alone.Step(-1);});
    Reject([&]{alone.Step(1);});
    Reject([&]{alone.Step(std::numeric_limits<double>::quiet_NaN());});

    for (const auto &b : {Agent("b",{3,0},{-3,0}), Agent("b",{0,-3},{0,3}),
                         Agent("b",{0,0},{0,0})})
    {
      Crowd pair({a,b},bounds), reordered({b,a},bounds);
      double deviation=0;
      for (int k=0;k<500;++k)
      {
        const auto before=pair.States();
        pair.Step(0.05); reordered.Step(0.05);
        const auto &s=pair.States();
        Check(SweptDistance({before[0].position.x-before[1].position.x,
                             before[0].position.y-before[1].position.y},
                            {s[0].position.x-s[1].position.x,s[0].position.y-s[1].position.y})>=0.6-1e-8,
              "Swept pedestrian overlap");
        deviation=std::max(deviation,std::abs(s[0].position.y));
        for (std::size_t j=0;j<s.size();++j)
        {
          Near(s[j].position.x,reordered.States()[j].position.x);
          Near(s[j].position.y,reordered.States()[j].position.y);
        }
      }
      Check(deviation>0.1,"No reactive deviation around conflict");
      std::cout << "Encounter goal b=" << b.goal.x << "," << b.goal.y << std::endl;
      Arrived(pair);
      const auto first=pair.States(); pair.Reset(); Run(pair,500);
      for (std::size_t j=0;j<first.size();++j)
      { Near(first[j].position.x,pair.States()[j].position.x); Near(first[j].position.y,pair.States()[j].position.y); }
    }
    const Bounds obstacle{-0.4,0.4,-0.8,0.8};
    Crowd furnished({a},bounds,{}, {obstacle});
    for(int k=0;k<600;++k)
    {
      const auto before=furnished.States()[0].position;
      furnished.Step(0.05);
      Check(!Intersects(before,furnished.States()[0].position,obstacle,0.3),"Static obstacle crossed");
    }
    std::cout << "Static-obstacle sweep checks passed" << std::endl;
    Arrived(furnished);
    // Isolate velocity from proximity: identical position/history, one new
    // observed robot velocity changed at this decision point.
    Crowd toward_snapshot({a},bounds), away_snapshot({a},bounds);
    Run(toward_snapshot,25); Run(away_snapshot,25);
    toward_snapshot.Step(0.05,{{{0,0},{-0.8,0},0.45}});
    away_snapshot.Step(0.05,{{{0,0},{0.8,0},0.45}});
    const auto vt=toward_snapshot.States()[0].velocity, va=away_snapshot.States()[0].velocity;
    Check(std::hypot(vt.x-va.x,vt.y-va.y)>0.01,"Same-position velocity change had no effect");
    Crowd approaching({a},bounds), receding({a},bounds);
    for(int k=0;k<30;++k)
    {
      approaching.Step(0.05,{{{0-0.8*k*0.05,0},{-0.8,0},0.45}});
      receding.Step(0.05,{{{0+0.8*k*0.05,0},{0.8,0},0.45}});
    }
    const auto p=approaching.States()[0].position, q=receding.States()[0].position;
    Check(std::hypot(p.x-q.x,p.y-q.y)>0.1,"Neighbor velocity did not change response");
    Reject([&]{Crowd bad({a,a},bounds);});
    Reject([&]{Crowd bad({a,Agent("b",{-3,0},{0,0})},bounds);});
    Reject([&]{Crowd bad({Agent("a",{-3,0},{6,0})},bounds);});
    Reject([&]{Crowd bad({Agent("a",{0,0},{3,0})},bounds,{}, {obstacle});});
    for(const auto *name:{"crosswalk","room"})
    {
      const auto scene=LoadScenario((std::filesystem::path(argv[1])/name/"pedestrians.yaml").string());
      Crowd demo(scene.pedestrians,scene.bounds,scene.motion);
      Run(demo,600); Arrived(demo);
    }
    const auto scratch=std::filesystem::temp_directory_path()/
        ("mlai-reactive-"+std::to_string(std::filesystem::file_time_type::clock::now().time_since_epoch().count())+".yaml");
    const std::string prefix="schema_version: 2\nframe: world\nduration_s: 30\nbounds: [-5, 5, -5, 5]\npedestrians:\n";
    for(const auto &body:{
        "  - {id: p, start: [0, 0], goal: [1, 0], waypoints: []}\n",
        "  - {id: p, start: [0, 0], goal: [1, 0], behavior: follow_route}\n",
        "  - {id: p, start: [0, 0], goal: [1, 0], speed_mps: fast}\n",
        "  - {id: p, start: [0, 0]}\n",
        "  - {id: p, start: [.nan, 0], goal: [1, 0]}\n",
        "  - {id: p, start: [0, 0], goal: [4.9, 0]}\n",
        "  - {id: p, id: q, start: [0, 0], goal: [1, 0]}\n"})
    {
      {std::ofstream output(scratch); output<<prefix<<body;}
      Reject([&]{LoadScenario(scratch.string());});
    }
    std::filesystem::remove(scratch);
    std::cout<<"Goal arrival, pedestrian conflicts, obstacle avoidance, robot velocity response, "
             <<"replay/reset/order invariance, geometry and schema checks passed\n";
  }
  catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 1;}
}
