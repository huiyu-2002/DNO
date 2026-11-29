# Decoupled neural operator (DNO)

Review code for *Learning PDE evolution laws from few trajectories with a decoupled neural operator*, by Huiyu Yang, Zhongxin Yang, Yuntian Chen and Jianchun Wang.

## Run a DNO prediction

From the repository root, use Python 3.10 and install the dependencies. For GPU inference, install a CUDA-enabled build of PyTorch 2.5.1 compatible with your driver.

```bash
python -m pip install -r requirements.txt
python code/predict.py data/Traj1.npz
```

This writes `outputs/DNO_Traj1.gif`. Use `data/Training.npz`, `data/Traj2.npz` or `data/Traj3.npz` for the other trajectories. Each GIF contains the initial state and 90 autoregressive predictions by default.

Each input contains one physical `float32` field, `state[x, y, z, channel]`, on a 128 × 128 × 128 grid. The channels are density and the three Cartesian velocity components, in x, y, z order. The script normalizes the field, loads `weights/dno_rt.pt` and feeds each predicted state into the next step. The `times` array supplies the GIF timestamps.

## Density-interface evolution

The **Training** row shows how each model evolves the initial condition it saw during training. The three held-out rows, **Traj1**, **Traj2** and **Traj3**, represent the high, intermediate and low mean-wavenumber tiers of the initial perturbation spectrum, respectively. The first column shows the reference simulation for each row. All 24 panels advance together from step 0 to step 90 (*t* ≈ 45). The surface marks **ρ = 0.8**, and colour shows its physical height *z* on a shared 0.25–0.75 scale.

![Synchronized density interfaces for Training, Traj1, Traj2 and Traj3 across the reference simulation, DNO, FFNO, FactFormer, FNO and U-Net](gif/rt-comparison.gif)

The initial snapshots and reference animations are derived from the Rayleigh–Taylor instability dataset in *The Well* (Ohana et al., 2024), which credits Stefan Nixon, Romain Watteaux and Stuart B. Dalziel for this dataset. The snapshots retain the original field values and are repackaged as compressed NumPy arrays. [Dataset](https://huggingface.co/datasets/polymathic-ai/rayleigh_taylor_instability) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
