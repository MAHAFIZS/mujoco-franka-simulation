# MuJoCo Franka Panda Simulation Environment

This repository contains a custom MuJoCo simulation environment for the **Franka Emika Panda** robot,
designed as part of my M.Sc. thesis on intuitive robot control via EMG-based gesture recognition.

The environment mirrors the real lab setup, including:

- Franka Emika Panda robot (`panda.xml`)
- Table and interaction workspace (`world.xml`)
- Screw box and screwdriver tooling (within the scene)
- Camera view similar to the real experimental setup

A short demo video of the environment is included:
- `mujocoenvironment-ezgif.com-gif-to-mp4-converter.mp4`

## Files

- `world.xml` – Full MuJoCo scene (table, robot, box, etc.)
- `panda.xml` – Franka Emika Panda robot model
- `simulationenv.py` – Minimal Python script to load and run the scene in the MuJoCo viewer
- `mujocoenvironment-...mp4` – Screen recording of the simulation

## Requirements

- Python 3.10+ (tested with 3.x)
- [MuJoCo](https://mujoco.org/) Python bindings installed:
  ```bash
  pip install mujoco
