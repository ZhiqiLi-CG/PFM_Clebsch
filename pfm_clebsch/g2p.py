"""Grid-to-particle transfer of the wave function and its gradient."""
from .params import *
from .taichi_utils import *
from .taichi_utils2 import *
from .mgpcg import *
from .init_conditions import *
from .io_utils import *
import shutil
import time

@ti.kernel
def G2P_wave(wave: ti.template(), wave_grid: ti.template(), particles_pos: ti.template(), dx: float):
    for i in particles_pos:
        w = interp_2_wave(wave_grid, particles_pos[i], dx)
        wave[i] = w

@ti.kernel
def G2P_wave_grad(wave: ti.template(), wave_grid: ti.template(), particles_pos: ti.template(), wave_grad1: ti.template(), wave_grad2: ti.template(), wave_grad3: ti.template(), wave_grad4: ti.template(), dx: float):
    for i in particles_pos:
        (tem, wx) = interp_2_wave_grad(wave_grid, particles_pos[i], dx, axis=0)
        (tem, wy) = interp_2_wave_grad(wave_grid, particles_pos[i], dx, axis=1)
        (tem, wz) = interp_2_wave_grad(wave_grid, particles_pos[i], dx, axis=2)
        wave_grad1[i] = ti.Vector([wx[0], wy[0], wz[0]])
        wave_grad2[i] = ti.Vector([wx[1], wy[1], wz[1]])
        wave_grad3[i] = ti.Vector([wx[2], wy[2], wz[2]])
        wave_grad4[i] = ti.Vector([wx[3], wy[3], wz[3]])
