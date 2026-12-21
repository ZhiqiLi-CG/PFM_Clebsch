"""Wave function to velocity conversion (eq. 19 and the enhanced eq. 23)."""
from .params import *
from .taichi_utils import *
from .taichi_utils2 import *
from .mgpcg import *
from .init_conditions import *
from .io_utils import *
import shutil
import time

@ti.kernel
def wave2velocity2(wave_grid: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), dx: float):
    for (i, j, k) in u_x:
        (w, w_grad) = interp_2_wave_grad(wave_grid, ti.Vector([i, j + 0.5, k + 0.5]) * dx, dx, axis=0)
        u_x[i, j, k] = wave2vel(w_grad, w, h)
    for (i, j, k) in u_y:
        (w, w_grad) = interp_2_wave_grad(wave_grid, ti.Vector([i + 0.5, j, k + 0.5]) * dx, dx, axis=1)
        u_y[i, j, k] = wave2vel(w_grad, w, h)
    for (i, j, k) in u_z:
        (w, w_grad) = interp_2_wave_grad(wave_grid, ti.Vector([i + 0.5, j + 0.5, k]) * dx, dx, axis=2)
        u_z[i, j, k] = wave2vel(w_grad, w, h)

@ti.kernel
def wave2velocity3(wave_grid: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), dx: float):
    for (i, j, k) in u_x:
        w1 = sample(wave_grid, i, j, k)
        w2 = sample(wave_grid, i - 1, j, k)
        u_x[i, j, k] = h * arg(wave_mul(w2, w1)) / dx
    for (i, j, k) in u_y:
        w1 = sample(wave_grid, i, j, k)
        w2 = sample(wave_grid, i, j - 1, k)
        u_y[i, j, k] = h * arg(wave_mul(w2, w1)) / dx
    for (i, j, k) in u_z:
        w1 = sample(wave_grid, i, j, k)
        w2 = sample(wave_grid, i, j, k - 1)
        u_z[i, j, k] = h * arg(wave_mul(w2, w1)) / dx

@ti.kernel
def wave2velocity4(wave_x1: ti.template(), wave_x2: ti.template(), wave_y1: ti.template(), wave_y2: ti.template(), wave_z1: ti.template(), wave_z2: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), dx: float, sdx: float, max_speed: ti.template()):
    max_speed[None] = 0
    for (i, j, k) in u_x:
        u_x[i, j, k] = h * arg(wave_mul(wave_x2[i, j, k], wave_x1[i, j, k])) / sdx
        ti.atomic_max(max_speed[None], abs(u_x[i, j, k]))
    for (i, j, k) in u_y:
        u_y[i, j, k] = h * arg(wave_mul(wave_y2[i, j, k], wave_y1[i, j, k])) / sdx
        ti.atomic_max(max_speed[None], abs(u_y[i, j, k]))
    for (i, j, k) in u_z:
        u_z[i, j, k] = h * arg(wave_mul(wave_z2[i, j, k], wave_z1[i, j, k])) / sdx
        ti.atomic_max(max_speed[None], abs(u_z[i, j, k]))
    print('max value of speed is:', max_speed[None], 2 * 3.14 * h / sdx)
