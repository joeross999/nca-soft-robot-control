# Neural Cellular Automata for Soft Robotics Control

> Final Project for CSCI E-104, Spring 2026
>
> Joseph Ross

A single shared weight Neural Cellular Automata (NCA) model, trained via DAgger against pretrained models to control simulated voxel-based soft robots. Performance tested for generalization across body morphologies including zero shot evaluations on held out body types.

#### Project Submission
- Full Report PDF can be found under `reports/NCAForSoftRobotics_RossJoseph_Report.pdf`
- YouTube videos of presentation are found here:
  - [2:23 Short video](https://www.youtube.com/watch?v=TzsWR2xbC0k)
  - [16 Minute Report](https://www.youtube.com/watch?v=pn5NzqMILoM )

> AI disclosure: Cursor and claude code were used during development of the project code, all writeups and reports were written by hand.

### The Idea

Inspired by the work of Mordvintsev et al. in their 2020 paper ["Growing Neural Cellular Automata"](https://distill.pub/2020/growing-ca/) I wanted to experiment with the use of the NCA architecture for robotic control.  The main question is, can a small model with shared weights be used to control movements at many locations in a single robot independently without centralized control.

I've experimented with this process using DAgger based behaviour cloning to train an ai controller.  The ai was built to control the voxel-based soft-robot simulator [Evolution Gym](https://github.com/EvolutionGym/evogym) built by Bhatia et al.  This library shipped with expert controllers trained to perform well on a specific task for a specific robot.  My goal was to create a single NCA based controller that could perform a set task generalizing across robot body variations.

### Results

I measured and tracked reward as a fraction of the expert's potential score achieved by the model during simulation across 10 training and 10 held-out testing robot bodies.  I was able to create a model that generalized across seen bodies up to 87% of the expert's potential, but failed to achieve satisfactory performance in unseen bodies. 

| Model | Trainable parameters | 10 training bodies | 10 held-out bodies |
|---|---|---|---|
| Large NCA | 55,350 | 0.874 | 0.196 |
| Small NCA | 14,878 | 0.862 | 0.149 |

Training curves tracked in MLFlow seen below.
![Training curves for the large model](model_05_resources/model_metrics.png)

Episodes recorded at the end of training show performance across bodies in and out of the training sample.
[a training body](model_05_resources/recorded_trajectory_089634cf-b809-4856-be44-11d0ee2e05d5_epoch_24999.mp4)
*This body was seen during training*

[a held-out body](model_05_resources/recorded_trajectory_HOLDOUT_670fa52f-82b3-4c95-a9de-f5cde27d1bf8_epoch_24999.mp4)
*This body was not seen*

### How it works
- **Decentralized Control** Each voxel of the robot is controlled by a small shared weight model.  This is configured using 1x1 convolutions across the body grid.  Voxels talk through an untrainable message layer across several rounds, and maintain a leaky memory between steps.  
- **Training** Pretrained per-body expert models provided by the EvoGym library were used as behavior cloning targets.  Trajectory datasets were extended by the [DAgger approach](https://imitation.readthedocs.io/en/latest/algorithms/dagger.html).  This allows expert models to label states seen in training episodes providing expert targets for more novel states achieved when controlling via new model.  I combined this approach with expert takeover to capture recovery from nonoptimal positions into ideal state as part of the targets as well.
- **Auxiliary Target** Fearing the model wasn't learning to understand the robot's shape during training I added an auxiliary body shape target and incorporated that into the loss. Inspired by the paper by Jaderberg et al. on [auxiliary tasks in reinforcement learning](https://arxiv.org/abs/1611.05397).  Targets for the robot shape loss were encoded using a small variational autoencoder to compress the 5x5 body with voxel types into a 4 dimensional target.

> Some of the earlier notebooks used the evolutionary [CMA-ES approach](https://arxiv.org/abs/1604.00772) as a proof of concept

### Limits
- Training was fairly unstable between evaluations I fear due to the body sampling approach, and limited batch set during training simulations
- I failed to achieve generalization across unseen body types
- The large NCA model here requires far more compute during evaluation than a single expert model (see report)
- Performance is capped here by the performance of the expert model since no RL is performed past the behavior cloning.

### Replication

I've included the code to replicate the experiment along with a few model snapshots.  This requires python 3.10 due to limitations in evogym.  I've included a setup script `setup_and_evaluate.sh` that installs the requirements to a python virtual environment.

Full training can be run through the script `model_05_gradient_BC.py` which, on my MacBook pro took about 24 hours.  The setup script must be run prior to ensure expert trajectories exist which training relies on.