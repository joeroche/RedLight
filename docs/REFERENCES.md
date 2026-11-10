# References and their role

- [ChineseChen123/igvc-rl, point-cloud branch at `0ee0c35`](https://github.com/ChineseChen123/igvc-rl/tree/0ee0c35e6b14e3087043ec1e490a22f27ebe596c): source of the user-requested LiDAR/DBSCAN component import. File identities and original paths are recorded in [the manifest](../integrations/igvc_lidar/upstream-manifest.json); upstream license status remains unspecified.

- [Nav2 MPPI controller, Jazzy documentation](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/controller_plugins/mppi_controller/configuring_mppic/): predictive local control, sampled trajectories, and cost critics. Reference for the proposed planning baseline; not evidence of performance in this project.
- [NVIDIA nvblox documentation](https://nvidia-isaac.github.io/nvblox/public/index.html): geometric reconstruction and distance fields. Potential future spatial context, distinct from learned human-motion prediction.
- [Learning Sampling Distributions for Model Predictive Control](https://arxiv.org/abs/2212.02587): learned sampling as a separate control research direction. It motivated a comparison discussed during planning; it is not the central pedestrian-world-model implementation here.
- [Learning Sampling Distributions for Robot Motion Planning](https://stanfordasl.github.io/wp-content/papercite-data/pdf/Ichter.Harrison.Pavone.ICRA18.pdf): learned planning distributions, also distinct from predicting pedestrian responses.
- [Oklahoma IGVC 2024 design report](https://cdn.soonerrobotics.org/scr/docs/IGVC24_Design_Report.pdf): classical navigation context from the related IGVC discussion. No winning-team RL policy is imported or claimed.

The IGVC component listed above is imported with attribution; the other references are architectural/research context, with no implementation copied from them. Citations do not imply an implementation license or validate this project's future accuracy claims. Before selecting a specific pedestrian forecasting or latent-world-model method, add the primary paper, implementation/license, data requirements, and reasons for the choice here.
