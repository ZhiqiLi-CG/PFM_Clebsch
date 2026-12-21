"""Semi-Lagrangian velocity advection."""
from .params import *
from .taichi_utils import *
from .taichi_utils2 import *
from .mgpcg import *
from .init_conditions import *
from .io_utils import *
import shutil
import time

@ti.kernel
def advect_wave2(X: ti.template(), wave_grid: ti.template(), new_wave_grid: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), dt: float, dx: float):
    for (i, j, k) in X:
        (u, tem) = interp_u_MAC_grad(u_x, u_y, u_z, X[i, j, k], dx)
        new_x = X[i, j, k] - u * 0.5 * dt
        (u, tem) = interp_u_MAC_grad(u_x, u_y, u_z, new_x, dx)
        new_x = X[i, j, k] - u * dt
        new_wave_grid[i, j, k] = interp_2_wave(wave_grid, new_x, dx)

@ti.kernel
def advect_u(u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), u_x1: ti.template(), u_y1: ti.template(), u_z1: ti.template(), dx: float, dt: float):
    for I in ti.grouped(u_x1):
        p1 = ti.Vector([I[0], I[1] + 0.5, I[2] + 0.5]) * dx
        (v1, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p1, dx)
        p2 = p1 - v1 * dt * 0.5
        (v2, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p2, dx)
        p3 = p1 - v2 * dt * 0.5
        (v3, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p3, dx)
        p4 = p1 - v3 * dt
        (v4, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p4, dx)
        p = p1 - (v1 + 2 * v2 + 2 * v3 + v4) / 6.0 * dt
        (v5, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p, dx)
        u_x1[I] = v5[0]
    for I in ti.grouped(u_y1):
        p1 = ti.Vector([I[0] + 0.5, I[1], I[2] + 0.5]) * dx
        (v1, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p1, dx)
        p2 = p1 - v1 * dt * 0.5
        (v2, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p2, dx)
        p3 = p1 - v2 * dt * 0.5
        (v3, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p3, dx)
        p4 = p1 - v3 * dt
        (v4, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p4, dx)
        p = p1 - (v1 + 2 * v2 + 2 * v3 + v4) / 6.0 * dt
        (v5, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p, dx)
        u_y1[I] = v5[1]
    for I in ti.grouped(u_z1):
        p1 = ti.Vector([I[0] + 0.5, I[1] + 0.5, I[2]]) * dx
        (v1, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p1, dx)
        p2 = p1 - v1 * dt * 0.5
        (v2, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p2, dx)
        p3 = p1 - v2 * dt * 0.5
        (v3, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p3, dx)
        p4 = p1 - v3 * dt
        (v4, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p4, dx)
        p = p1 - (v1 + 2 * v2 + 2 * v3 + v4) / 6.0 * dt
        (v5, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, p, dx)
        u_z1[I] = v5[2]
