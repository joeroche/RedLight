# References and their role

- [Nav2 MPPI controller, Jazzy documentation](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/controller_plugins/mppi_controller/configuring_mppic/): predictive local control, sampled trajectories, and cost critics. Reference for the proposed planning baseline; not evidence of performance in this project.
- [NVIDIA nvblox documentation](https://nvidia-isaac.github.io/nvblox/public/index.html): geometric reconstruction and distance fields. Potential future spatial context, distinct from learned human-motion prediction.
- [Learning Sampling Distributions for Model Predictive Control](https://arxiv.org/abs/2212.02587): learned sampling as a separate control research direction. It motivated a comparison discussed during planning; it is not the central pedestrian-world-model implementation here.
- [Learning Sampling Distributions for Robot Motion Planning](https://stanfordasl.github.io/wp-content/papercite-data/pdf/Ichter.Harrison.Pavone.ICRA18.pdf): learned planning distributions, also distinct from predicting pedestrian responses.
- [Oklahoma IGVC 2024 design report](https://cdn.soonerrobotics.org/scr/docs/IGVC24_Design_Report.pdf): classical navigation context from the related IGVC discussion. No winning-team RL policy is imported or claimed.

No cited implementation has been copied into this repository. References do not imply an implementation license or validate this project's future accuracy claims. Before selecting a specific pedestrian forecasting or latent-world-model method, add the primary paper, implementation/license, data requirements, and reasons for the choice here.
