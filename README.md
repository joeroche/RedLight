# Crosswalk World Model

MLAI club research project: learn how pedestrians may move around a robot, predict several possible futures, and use those predictions to make better crossing decisions.

The goal is a **neural world model**, not another controller that learns basic steering from scratch. MPPI is the comparison planner and a possible consumer of the model's predictions. The research question is whether learned future predictions improve decisions over a geometric map and simple motion assumptions.

## Read the project outline

For code entry points, tests, build files, and documentation, see the [repository index](docs/REPOSITORY_INDEX.md).

1. [Project brief](docs/PROJECT_BRIEF.md): question, scope, hypotheses, and what success means.
2. [System architecture](docs/ARCHITECTURE.md): observations, memory, neural predictions, candidate actions, and the role of MPPI.
3. [Pedestrian scenarios](docs/SCENARIOS.md): crossing, hesitation, occlusion, groups, and interactions.
4. [Data and training](docs/DATA_AND_TRAINING.md): inputs, targets, hidden state, splits, and training stages.
5. [Evaluation](docs/EVALUATION.md): fair baselines, prediction metrics, navigation outcomes, uncertainty, and failure analysis.
6. [Roadmap](docs/ROADMAP.md): staged implementation with evidence gates.
7. [MLAI presentation and demo](docs/DEMO.md): what to show and how to explain the results.
8. [Current state](docs/STATUS.md): what exists now, what has not been built, and open decisions.
9. [Design decisions](docs/DECISIONS.md) and [references](docs/REFERENCES.md).
10. [LiDAR / DBSCAN integration](docs/LIDAR_INTEGRATION.md): imported source, build options, and the missing tracking-to-model interface.
11. [Gazebo pedestrian simulation](docs/PEDESTRIAN_SIMULATION.md): SDF/YAML crosswalk and room scenes, the C++ behavior library/plugin, cylinder motion, build/run commands, and limitations.

## Relationship to IGVC

This is an independent sister project to the IGVC navigation work. It includes a focused, attributed [LiDAR/DBSCAN component import](integrations/igvc_lidar/README.md) from ChineseChen123's point-cloud branch. It does not change the IGVC checkout, import its navigation/training stack, or launch a robot. The neural prediction scaffold remains independent of ROS; the optional detector integration has its own ROS2 build. The initial prediction experiments use a simplified crosswalk so the research question can be isolated.

## Small executable starting point

The repo also includes synthetic tracked-position histories, a constant-velocity baseline, and a small PyTorch network producing four probabilistic pedestrian trajectories. This is **an initial prediction scaffold**, not a completed action-conditioned world model or trained navigation system. It uses synthetic privileged tracks, not raw camera/LiDAR perception.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
crosswalk train --output runs/experiment-01
crosswalk evaluate --checkpoint runs/experiment-01/best.pt --output runs/evaluation-01
```

Training defaults to 20 epochs over 4,000 synthetic examples on CPU. Output directories must be new to preserve prior evidence. Running these commands is an experiment, not proof that the model outperforms the baseline. No substantial training job is included in the initial repository setup.

Generated data, checkpoints, and run outputs stay outside Git. No license is selected yet; references are citations, not permission to copy third-party code or figures.

## Gazebo pedestrian scenes

[simulation/](simulation/) contains a separate C++17/yaml-cpp behavior library and Gazebo Harmonic world plugin. Crosswalk and closed-room SDF scenes use the same controller with YAML pedestrian starts and goals. Cylinders react deterministically to other pedestrians, supported static scene obstacles, and an optional existing robot model. Robot control, full navigation evaluation, and neural integration remain future work. See the [build and run instructions](docs/PEDESTRIAN_SIMULATION.md).
