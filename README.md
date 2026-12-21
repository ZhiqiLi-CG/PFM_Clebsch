# Clebsch Gauge Fluid on Particle Flow Maps

Official code for **Clebsch Gauge Fluid on Particle Flow Maps** (ACM Transactions on Graphics, SIGGRAPH 2025)
by Zhiqi Li, Candong Lin, Duowen Chen, Xinyi Zhou, Shiying Xiong and Bo Zhu.

[Paper](https://shiyingxiong.github.io/proj/ClebschPFM/ClebschPFM.pdf) · [Project page](https://pearseven.github.io/PFMClebschProject/) · [Video](https://www.youtube.com/watch?v=U0iTO8tfRK0) · [DOI](https://doi.org/10.1145/3731194)

The solver advects the wave function (Clebsch variables) on particle flow maps, carries its gradient along
the flow map, and converts it to an incompressible velocity on a MAC grid. It is written in
[Taichi](https://www.taichi-lang.org/) and runs on one NVIDIA GPU.

## Install

```bash
git clone https://github.com/ZhiqiLi-CG/PFM_Clebsch.git
cd PFM_Clebsch
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Tested on Linux with Python 3.10, CUDA and the package versions pinned in `requirements.txt` (Taichi 1.7.1).
Everything the examples need is in the repository (the bunny mesh is `model/bunny.obj`).

## Quick start

```bash
python run.py leapfrog_32 --frames 20      # smallest example, 20 output frames, written to logs/leapfrog_32
```

## Examples

One command per example of the paper. The output goes to `logs/<example>`.

| paper | variant | grid | frames | GPU memory (GB) | command |
|---|---|---|---|---|---|
| Fig. 12, leapfrogging vortices | Clebsch PFM | 128x64x64 | 1200 | 24 | `python run.py leapfrog_64` |
|  | Clebsch PFM | 64x32x32 | 1200 | 22 | `python run.py leapfrog_32` |
|  | impulse-based PFM baseline | 128x64x64 | 1200 | 25 | `python run.py leapfrog_64_impulse_pfm` |
|  | Clebsch gauge baseline | 128x64x64 | 1200 | 15 | `python run.py leapfrog_64_clebsch_gauge` |
| Fig. 5, ablation | without the enhanced wave function-velocity conversion | 128x64x64 | 1200 | 24 | `python run.py leapfrog_64_without_conversion` |
| Fig. 4, four-vortex collision |  | 48x48x96 | 1200 | 22 | `python run.py four_vortex_48` |
|  |  | 64x64x128 | 1200 | 24 | `python run.py four_vortex_64` |
|  |  | 128x128x256 | 1200 | 62 | `python run.py four_vortex_128` |
| Fig. 6, eight-vortex collision |  | 48x48x48 | 1200 | 22 | `python run.py eight_vortex_48` |
|  |  | 64x64x64 | 1200 | 23 | `python run.py eight_vortex_64` |
|  |  | 128x128x128 | 1200 | 32 | `python run.py eight_vortex_128` |
| Fig. 9, oblique ring collision |  | 64x64x64 | 800 | 23 | `python run.py oblique_64` |
|  |  | 128x128x128 | 800 | 32 | `python run.py oblique_128` |
| Fig. 13, Hopf-linked vortex rings | Clebsch PFM | 48x96x48 | 1200 | 22 | `python run.py hopf_link_48` |
|  | Clebsch PFM | 64x128x64 | 1200 | 24 | `python run.py hopf_link_64` |
|  | Clebsch gauge baseline | 64x128x64 | 1200 | 15 | `python run.py hopf_link_64_clebsch_gauge` |
| Fig. 14, trefoil knot | Clebsch PFM | 48x48x48 | 1200 | 22 | `python run.py trefoil_48` |
|  | Clebsch PFM | 64x64x64 | 1200 | 23 | `python run.py trefoil_64` |
|  | Clebsch gauge baseline | 64x64x64 | 1200 | 14 | `python run.py trefoil_64_clebsch_gauge` |
| Fig. 15, four linked vortex rings | Clebsch PFM | 48x48x96 | 1200 | 22 | `python run.py four_link_48` |
|  | Clebsch PFM | 64x64x128 | 1200 | 24 | `python run.py four_link_64` |
| Fig. 8, Kelvin-Helmholtz instability |  | 128x64x64 | 1200 | 19 | `python run.py kh_64` |
|  |  | 256x128x128 | 1200 | 33 | `python run.py kh_128` |
| Fig. 10, smoke plume passing the bunny |  | 256x128x128 | 1200 | 32 | `python run.py bunny_128` |
| Fig. 11, smoke passing multiple obstacles |  | 128x64x64 | 1200 | 19 | `python run.py multi_obstacles_64` |
|  |  | 256x128x128 | 1200 | 33 | `python run.py multi_obstacles_128` |
| Fig. 3, moving paddle |  | 256x128x128 | 1200 | 32 | `python run.py moving_paddle_128` |

Options of `run.py`:

```bash
python run.py --list                             # names of all examples
python run.py four_vortex_64 --frames 100        # stop after 100 output frames
python run.py four_vortex_64 --out out/fv64      # choose the output directory
python run.py kh_64 --mem-gb 12                  # GPU memory pre-allocated by Taichi
python run.py kh_64 --save-state                 # also write the final fields to <out>/final_state.npz
```

"GPU memory" is the memory an example needs with the default settings; most of it is the pool Taichi
pre-allocates (`device_memory_GB` in the config, `--mem-gb` on the command line).

## Output

| path in the output directory | content |
|---|---|
| `vtks/field_NNN.vti` | vorticity magnitude and smoke density on the grid, one file per output frame |
| `vtks1/field_NNN.vtu` | tracer particles (examples that seed them) |
| `ckpts/smoke_numpy_N.npy` | RGBA smoke on the grid |
| `vort_2D/`, `smoke_2D/` | images of the middle slice |
| `config.py` | copy of the config |
| `final_state.npz` | velocity components `u_x`, `u_y`, `u_z`, `wave_grid` and `smoke` of the last frame (only with `--save-state`) |

The `.vti` / `.vtu` files open as a time series in [ParaView](https://www.paraview.org/) or Houdini. To read
a frame in Python:

```python
import vtk
from vtk.util import numpy_support

reader = vtk.vtkXMLImageDataReader()
reader.SetFileName("logs/leapfrog_32/vtks/field_020.vti")
reader.Update()
image = reader.GetOutput()
vorticity = numpy_support.vtk_to_numpy(image.GetPointData().GetArray("vorticity")).reshape(image.GetDimensions(), order="F")
print(vorticity.shape, vorticity.max())
```

## Parameters

All parameters of an example are in `configs/<example>.py`. `h` is hbar of the paper, and the blending
coefficient beta of the paper is `1 - fusion_ratio` (examples with solids). `reinit_every` /
`reinit_every_grad_m` are the flow-map lengths in steps, and `visualize_dt` is the time between output frames.
`small_dx_ratio` is the distance, in grid cells, between the two sample points of the wave function-velocity
conversion; `leapfrog_64_without_conversion` sets it to 1.

| example | `h` | `fusion_ratio` | `CFL` | `reinit_every` / `_grad_m` | `visualize_dt` |
|---|---|---|---|---|---|
| `leapfrog_64` | 0.25 |  | 0.5 | 24 / 8 | 0.1 |
| `leapfrog_32` | 1 |  | 0.25 | 48 / 16 | 0.025 |
| `leapfrog_64_impulse_pfm` | 0.25 |  | 0.5 | 24 / 8 | 0.1 |
| `leapfrog_64_clebsch_gauge` | 0.25 |  | 0.5 | 24 / 8 | 0.1 |
| `leapfrog_64_without_conversion` | 0.25 |  | 0.5 | 24 / 8 | 0.1 |
| `four_vortex_48` | 0.1 |  | 0.5 | 12 / 4 | 0.025 |
| `four_vortex_64` | 0.1 |  | 0.5 | 12 / 4 | 0.025 |
| `four_vortex_128` | 0.05 |  | 0.5 | 12 / 4 | 0.05 |
| `eight_vortex_48` | 0.1 |  | 0.25 | 24 / 8 | 0.025 |
| `eight_vortex_64` | 0.075 |  | 0.25 | 24 / 8 | 0.025 |
| `eight_vortex_128` | 0.05 |  | 0.5 | 12 / 4 | 0.05 |
| `oblique_64` | 0.5 |  | 0.5 | 12 / 4 | 0.025 |
| `oblique_128` | 0.5 |  | 0.5 | 12 / 4 | 0.025 |
| `hopf_link_48` | 0.5 |  | 0.125 | 48 / 8 | 0.005 |
| `hopf_link_64` | 0.5 |  | 0.125 | 48 / 8 | 0.005 |
| `hopf_link_64_clebsch_gauge` | 0.5 |  | 0.125 | 48 / 8 | 0.005 |
| `trefoil_48` | 0.75 |  | 0.125 | 48 / 8 | 0.0025 |
| `trefoil_64` | 0.5 |  | 0.125 | 48 / 8 | 0.0025 |
| `trefoil_64_clebsch_gauge` | 0.5 |  | 0.125 | 48 / 8 | 0.0025 |
| `four_link_48` | 0.75 |  | 0.125 | 48 / 8 | 0.005 |
| `four_link_64` | 0.5 |  | 0.125 | 48 / 8 | 0.005 |
| `kh_64` | 1.5 | 0.1 | 0.5 | 12 / 4 | 0.03 |
| `kh_128` | 0.75 | 0.05 | 0.5 | 12 / 4 | 0.03 |
| `bunny_128` | 1 | 0.005 | 0.5 | 24 / 8 | 0.15 |
| `multi_obstacles_64` | 1.5 | 0.2 | 0.5 | 12 / 4 | 0.075 |
| `multi_obstacles_128` | 0.75 | 0.02 | 0.5 | 12 / 4 | 0.075 |
| `moving_paddle_128` | 1 | 0.005 | 0.5 | 24 / 8 | 0.075 |

## Layout

```
run.py                   command line: selects a config and starts its solver
configs/<example>.py     all parameters of one example
model/bunny.obj          obstacle mesh of the bunny example
pfm_clebsch/
  clebsch_pfm.py         Clebsch PFM, examples without solids
  clebsch_pfm_solid.py   Clebsch PFM with inflow, static obstacles and the moving paddle
  clebsch_gauge.py       baseline: Clebsch gauge fluid on the grid
  impulse_pfm.py         baseline: impulse-based particle flow map
  params.py              loads the selected config
  init_conditions.py     initial wave functions (vortex rings, knots) and particle seeding
  solid_model.py         obstacles, inflow sources, moving boundary
  wave2vel.py            wave function <-> velocity
  p2g.py, g2p.py         particle-grid transfers
  advect.py              flow-map and particle advection (RK4)
  mgpcg*.py              multigrid-preconditioned CG pressure solvers
  levelset.py, mesh_interpolation.py   mesh to grid
  io_utils.py, particle_vtk.py         output
```

## Citation

```bibtex
@article{li2025clebsch,
  title   = {Clebsch Gauge Fluid on Particle Flow Maps},
  author  = {Li, Zhiqi and Lin, Candong and Chen, Duowen and Zhou, Xinyi and Xiong, Shiying and Zhu, Bo},
  journal = {ACM Transactions on Graphics},
  volume  = {44},
  number  = {4},
  year    = {2025},
  doi     = {10.1145/3731194}
}
```
