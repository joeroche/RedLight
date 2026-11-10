# Crosswalk World Model

MLAI club research project: learn how pedestrians may move around a robot, predict several possible futures, and use those predictions to make better crossing decisions.

The goal is a **neural world model**, not another controller that learns basic steering from scratch. MPPI is the comparison planner and a possible consumer of the model's predictions. The research question is whether learned future predictions improve decisions over a geometric map and simple motion assumptions.

## Read the project outline

1. [Project brief](docs/PROJECT_BRIEF.md): question, scope, hypotheses, and what success means.
2. [System architecture](docs/ARCHITECTURE.md): observations, memory, neural predictions, candidate actions, and the role of MPPI.
3. [Pedestrian scenarios](docs/SCENARIOS.md): crossing, hesitation, occlusion, groups, and interactions.
4. [Data and training](docs/DATA_AND_TRAINING.md): inputs, targets, hidden state, splits, and training stages.
5. [Evaluation](docs/EVALUATION.md): fair baselines, prediction metrics, navigation outcomes, uncertainty, and failure analysis.
6. [Roadmap](docs/ROADMAP.md): staged implementation with evidence gates.
7. [MLAI presentation and demo](docs/DEMO.md): what to show and how to explain the results.
8. [Current state](docs/STATUS.md): what exists now, what has not been built, and open decisions.
9. [Design decisions](docs/DECISIONS.md) and [references](docs/REFERENCES.md).

## Relationship to IGVC

This is an independent sister project to the IGVC navigation work. It does not import IGVC source, change the team checkout, launch a robot, or depend on a live ROS system. The initial experiments use a simplified crosswalk so the prediction question can be isolated. Integration with IGVC is a later decision after evidence exists.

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
