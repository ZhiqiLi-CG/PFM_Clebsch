"""Baseline: grid-based Clebsch gauge fluid (semi-Lagrangian advection of the wave function)."""
from .params import *
from .taichi_utils import *
from .mgpcg import *
from .init_conditions import *
from .io_utils import *
import shutil
import time
dx = domain_range / res_y
ti.init(arch=ti.cuda, device_memory_GB=device_memory_GB, debug=False)
particles_per_cell_axis = 2
dist_between_neighbor = dx / particles_per_cell_axis
one_sixth = 1.0 / 6
boundary_types = ti.Matrix([[2, 2], [2, 2], [2, 2]], ti.i32)
solver = MGPCG_3(boundary_types=boundary_types, N=[res_x, res_y, res_z], base_level=3)
X = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
X_x = ti.Vector.field(3, float, shape=(res_x + 1, res_y, res_z))
X_y = ti.Vector.field(3, float, shape=(res_x, res_y + 1, res_z))
X_z = ti.Vector.field(3, float, shape=(res_x, res_y, res_z + 1))
center_coords_func(X, dx)
x_coords_func(X_x, dx)
y_coords_func(X_y, dx)
z_coords_func(X_z, dx)
initial_particle_num = res_x * res_y * res_z * particles_per_cell
particle_num = initial_particle_num * total_particles_num_ratio
particles_pos = ti.Vector.field(3, float, shape=particle_num)
particles_init_imp = ti.Vector.field(3, float, shape=particle_num)
particles_init_imp_grad_m = ti.Vector.field(3, float, shape=particle_num)
particles_smoke = ti.Vector.field(4, float, shape=particle_num)
particles_init_grad_smoke = ti.Matrix.field(3, 4, float, shape=particle_num)
wave = ti.Vector.field(4, float, shape=particle_num)
wave_grid = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
new_wave_grid = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
phi_grid = ti.field(float, shape=(res_x, res_y, res_z))
T_x_init = ti.Vector.field(3, float, shape=particle_num)
T_y_init = ti.Vector.field(3, float, shape=particle_num)
T_z_init = ti.Vector.field(3, float, shape=particle_num)
T_x_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_y_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_z_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_x_init_smoke = ti.Vector.field(3, float, shape=particle_num)
T_y_init_smoke = ti.Vector.field(3, float, shape=particle_num)
T_z_init_smoke = ti.Vector.field(3, float, shape=particle_num)
T_x_grad_smoke = ti.Vector.field(3, float, shape=particle_num)
T_y_grad_smoke = ti.Vector.field(3, float, shape=particle_num)
T_z_grad_smoke = ti.Vector.field(3, float, shape=particle_num)
particles_smoke_pos = ti.Vector.field(3, float, shape=particle_num)
cell_max_particle_num = int(cell_max_particle_num_ratio * particles_per_cell)
cell_particle_num = ti.field(int, shape=(res_x, res_y, res_z))
cell_particles_id = ti.field(int, shape=(res_x, res_y, res_z, cell_max_particle_num))
u = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
w = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
p2g_weight = ti.field(float, shape=(res_x, res_y, res_z))
p2g_weight_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
p2g_weight_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
p2g_weight_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
init_C_x = ti.Vector.field(3, float, shape=particle_num)
init_C_y = ti.Vector.field(3, float, shape=particle_num)
init_C_z = ti.Vector.field(3, float, shape=particle_num)
max_speed = ti.field(float, shape=())
smoke = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
smoke_min = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
smoke_max = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
tmp_smoke = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
new_smoke_particle_num = 1000000
new_particles_smoke_pos = ti.Vector.field(3, float, shape=new_smoke_particle_num)
new_particles_smoke_type = ti.field(int, shape=new_smoke_particle_num)
new_new_particles_smoke_pos = ti.Vector.field(3, float, shape=new_smoke_particle_num)
new_new_particles_smoke_type = ti.field(int, shape=new_smoke_particle_num)
tem_num = ti.field(int, shape=())
grid_delta = ti.field(int, shape=())
new_actual_num = ti.field(int, shape=())
new_new_actual_num = ti.field(int, shape=())
max_w = ti.field(float, shape=())

@ti.kernel
def RK4_particles(psi: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    for i in psi:
        (u1, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi[i], dx)
        psi_x1 = psi[i] + 0.5 * dt * u1
        (u2, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x1, dx)
        psi_x2 = psi[i] + 0.5 * dt * u2
        (u3, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x2, dx)
        psi_x3 = psi[i] + 1.0 * dt * u3
        (u4, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x3, dx)
        psi[i] = psi[i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        if psi[i][0] < 0:
            psi[i][0] = 0.0
        if psi[i][1] < 0:
            psi[i][1] = 0.0
        if psi[i][2] < 0:
            psi[i][2] = 0.0
        if psi[i][0] > domain_range / res_y * res_x:
            psi[i][0] = domain_range / res_y * res_x
        if psi[i][1] > domain_range:
            psi[i][1] = domain_range
        if psi[i][2] > domain_range / res_y * res_z:
            psi[i][2] = domain_range / res_y * res_z

@ti.kernel
def calc_max_speed(u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
    max_speed[None] = 0.001
    for (i, j, k) in ti.ndrange(res_x, res_y, res_z):
        u = 0.5 * (u_x[i, j, k] + u_x[i + 1, j, k])
        v = 0.5 * (u_y[i, j, k] + u_y[i, j + 1, k])
        w = 0.5 * (u_z[i, j, k] + u_z[i, j, k + 1])
        speed = ti.sqrt(u ** 2 + v ** 2 + w ** 2)
        ti.atomic_max(max_speed[None], speed)

@ti.kernel
def reset_to_identity_grid(psi_x: ti.template(), psi_y: ti.template(), psi_z: ti.template(), T_x: ti.template(), T_y: ti.template(), T_z: ti.template()):
    for I in ti.grouped(psi_x):
        psi_x[I] = X_x[I]
    for I in ti.grouped(psi_y):
        psi_y[I] = X_y[I]
    for I in ti.grouped(psi_z):
        psi_z[I] = X_z[I]
    for I in ti.grouped(T_x):
        T_x[I] = ti.Vector.unit(3, 0)
    for I in ti.grouped(T_y):
        T_y[I] = ti.Vector.unit(3, 1)
    for I in ti.grouped(T_z):
        T_z[I] = ti.Vector.unit(3, 2)

@ti.kernel
def reset_T_to_identity(T_x: ti.template(), T_y: ti.template(), T_z: ti.template()):
    for I in ti.grouped(T_x):
        T_x[I] = ti.Vector.unit(3, 0)
    for I in ti.grouped(T_y):
        T_y[I] = ti.Vector.unit(3, 1)
    for I in ti.grouped(T_z):
        T_z[I] = ti.Vector.unit(3, 2)

@ti.kernel
def RK4_grid(psi_x: ti.template(), T_x: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    neg_dt = -1 * dt
    for I in ti.grouped(psi_x):
        (u1, grad_u_at_psi) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x[I], dx)
        dT_x_dt1 = grad_u_at_psi @ T_x[I]
        psi_x1 = psi_x[I] + 0.5 * neg_dt * u1
        T_x1 = T_x[I] + 0.5 * neg_dt * dT_x_dt1
        (u2, grad_u_at_psi) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x1, dx)
        dT_x_dt2 = grad_u_at_psi @ T_x1
        psi_x2 = psi_x[I] + 0.5 * neg_dt * u2
        T_x2 = T_x[I] + 0.5 * neg_dt * dT_x_dt2
        (u3, grad_u_at_psi) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x2, dx)
        dT_x_dt3 = grad_u_at_psi @ T_x2
        psi_x3 = psi_x[I] + 1.0 * neg_dt * u3
        T_x3 = T_x[I] + 1.0 * neg_dt * dT_x_dt3
        (u4, grad_u_at_psi) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x3, dx)
        dT_x_dt4 = grad_u_at_psi @ T_x3
        psi_x[I] = psi_x[I] + neg_dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x[I] = T_x[I] + neg_dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)

@ti.kernel
def RK4_T_forward(psi: ti.template(), T_x: ti.template(), T_y: ti.template(), T_z: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    for i in psi:
        (u1, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi[i], dx)
        dT_x_dt1 = grad_u_at_psi @ T_x[i]
        dT_y_dt1 = grad_u_at_psi @ T_y[i]
        dT_z_dt1 = grad_u_at_psi @ T_z[i]
        psi_x1 = psi[i] + 0.5 * dt * u1
        T_x1 = T_x[i] - 0.5 * dt * dT_x_dt1
        T_y1 = T_y[i] - 0.5 * dt * dT_y_dt1
        T_z1 = T_z[i] - 0.5 * dt * dT_z_dt1
        (u2, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x1, dx)
        dT_x_dt2 = grad_u_at_psi @ T_x1
        dT_y_dt2 = grad_u_at_psi @ T_y1
        dT_z_dt2 = grad_u_at_psi @ T_z1
        psi_x2 = psi[i] + 0.5 * dt * u2
        T_x2 = T_x[i] - 0.5 * dt * dT_x_dt2
        T_y2 = T_y[i] - 0.5 * dt * dT_y_dt2
        T_z2 = T_z[i] - 0.5 * dt * dT_z_dt2
        (u3, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x2, dx)
        dT_x_dt3 = grad_u_at_psi @ T_x2
        dT_y_dt3 = grad_u_at_psi @ T_y2
        dT_z_dt3 = grad_u_at_psi @ T_z2
        psi_x3 = psi[i] + 1.0 * dt * u3
        T_x3 = T_x[i] - 1.0 * dt * dT_x_dt3
        T_y3 = T_y[i] - 1.0 * dt * dT_y_dt3
        T_z3 = T_z[i] - 1.0 * dt * dT_z_dt3
        (u4, grad_u_at_psi) = interp_u_MAC_grad_transpose(u_x0, u_y0, u_z0, psi_x3, dx)
        dT_x_dt4 = grad_u_at_psi @ T_x3
        dT_y_dt4 = grad_u_at_psi @ T_y3
        dT_z_dt4 = grad_u_at_psi @ T_z3
        psi[i] = psi[i] + dt * 1.0 / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
        T_x[i] = T_x[i] - dt * 1.0 / 6 * (dT_x_dt1 + 2 * dT_x_dt2 + 2 * dT_x_dt3 + dT_x_dt4)
        T_y[i] = T_y[i] - dt * 1.0 / 6 * (dT_y_dt1 + 2 * dT_y_dt2 + 2 * dT_y_dt3 + dT_y_dt4)
        T_z[i] = T_z[i] - dt * 1.0 / 6 * (dT_z_dt1 + 2 * dT_z_dt2 + 2 * dT_z_dt3 + dT_z_dt4)

@ti.kernel
def advect_u(u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), u_x1: ti.template(), u_y1: ti.template(), u_z1: ti.template(), T_x: ti.template(), T_y: ti.template(), T_z: ti.template(), psi_x: ti.template(), psi_y: ti.template(), psi_z: ti.template(), dx: float):
    for I in ti.grouped(u_x1):
        (u_at_psi, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_x[I], dx)
        u_x1[I] = T_x[I].dot(u_at_psi)
    for I in ti.grouped(u_y1):
        (u_at_psi, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_y[I], dx)
        u_y1[I] = T_y[I].dot(u_at_psi)
    for I in ti.grouped(u_z1):
        (u_at_psi, _) = interp_u_MAC_grad(u_x0, u_y0, u_z0, psi_z[I], dx)
        u_z1[I] = T_z[I].dot(u_at_psi)

def stretch_T_and_advect_particles(particles_pos, T_x, T_y, T_z, u_x, u_y, u_z, dt):
    RK4_T_forward(particles_pos, T_x, T_y, T_z, u_x, u_y, u_z, dt)

@ti.kernel
def get_particles_id_in_every_cell(cell_particles_id: ti.template(), cell_particle_num: ti.template(), particles_pos: ti.template()):
    cell_particles_id.fill(-1)
    cell_particle_num.fill(0)
    for i in particles_pos:
        cell_id = int(particles_pos[i] / dx)
        particles_index_in_cell = ti.atomic_add(cell_particle_num[cell_id], 1)
        if particles_index_in_cell < cell_max_particle_num:
            cell_particles_id[cell_id[0], cell_id[1], cell_id[2], particles_index_in_cell] = i

@ti.kernel
def update_T(T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template()):
    for i in T_x_init:
        T_grad_m = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T = T_grad_m @ T_init
        T_x_init[i] = T[:, 0]
        T_y_init[i] = T[:, 1]
        T_z_init[i] = T[:, 2]

@ti.kernel
def project_wave(wave_grid: ti.template(), p: ti.template(), alpha: float):
    for I in ti.grouped(wave_grid):
        wave_grid[I] = wave_project(wave_grid[I], p[I] * alpha)

@ti.kernel
def G2P_wave(wave: ti.template(), wave_grid: ti.template(), particles_pos: ti.template()):
    for i in particles_pos:
        w = interp_2_wave(wave_grid, particles_pos[i], dx)
        wave[i] = w

@ti.kernel
def advect_wave2(X: ti.template(), wave_grid: ti.template(), new_wave_grid: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), dt: float):
    for (i, j, k) in X:
        (u, tem) = interp_u_MAC_grad(u_x, u_y, u_z, X[i, j, k], dx)
        new_x = X[i, j, k] - u * 0.5 * dt
        (u, tem) = interp_u_MAC_grad(u_x, u_y, u_z, new_x, dx)
        new_x = X[i, j, k] - u * dt
        new_wave_grid[i, j, k] = interp_2_wave(wave_grid, new_x, dx)

@ti.kernel
def normalize_wave(wave: ti.template()):
    for I in ti.grouped(wave):
        wave[I] = wave[I] / wave_norm(wave[I])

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
def P2G(particles_init_imp: ti.template(), particles_init_imp_grad_m: ti.template(), particles_pos: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), p2g_weight_z: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), cell_particles_id: ti.template(), cell_particle_num: ti.template()):
    u_x.fill(0.0)
    u_y.fill(0.0)
    u_z.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_init_imp:
        grad_T_init_x = ti.Matrix.zero(float, 3, 3)
        grad_T_init_y = ti.Matrix.zero(float, 3, 3)
        grad_T_init_z = ti.Matrix.zero(float, 3, 3)
        base_cell_id = int(particles_pos[i] / dx)
        for offset in ti.static(ti.grouped(ti.ndrange(*((-1, 3),) * dim))):
            neighbor_cell_id = base_cell_id + offset
            for k in ti.static(ti.ndrange(0, cell_particle_num[neighbor_cell_id])):
                neighbor_particle_id = cell_particles_id[neighbor_cell_id[0], neighbor_cell_id[1], neighbor_cell_id[2], k]
                neighbor_particle_pos = particles_pos[neighbor_particle_id]
                dist_x = neighbor_particle_pos[0] - particles_pos[i][0]
                dist_y = neighbor_particle_pos[1] - particles_pos[i][1]
                dist_z = neighbor_particle_pos[2] - particles_pos[i][2]
                dw_x = 1.0 / dx * dN_2(dist_x) * N_2(dist_y) * N_2(dist_z)
                dw_y = 1.0 / dx * N_2(dist_x) * dN_2(dist_y) * N_2(dist_z)
                dw_z = 1.0 / dx * N_2(dist_x) * N_2(dist_y) * dN_2(dist_z)
                dw = ti.Vector([dw_x, dw_y, dw_z])
                T_neighbor = ti.Matrix.cols([T_x_grad_m[neighbor_particle_id], T_y_grad_m[neighbor_particle_id], T_z_grad_m[neighbor_particle_id]])
                grad_T_init_x += dw.outer_product(T_neighbor[0, :])
                grad_T_init_y += dw.outer_product(T_neighbor[1, :])
                grad_T_init_z += dw.outer_product(T_neighbor[2, :])
        T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        init_C = ti.Matrix.rows([init_C_x[i], init_C_y[i], init_C_z[i]])
        T_init_C_T = T_grad_m_transpose @ (init_C @ T_grad_m)
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose @ T_init
        particles_imp = T_transpose @ particles_init_imp[i]
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0]) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_x[face_id] += weight
                delta = (grad_T_init_x @ particles_init_imp_grad_m[i] + T_init_C_T[0, :]).dot(dpos)
                if use_APIC:
                    u_x[face_id] += (particles_imp[0] + delta) * weight
                else:
                    u_x[face_id] += particles_imp[0] * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1]) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight_y[face_id] += weight
                delta = (grad_T_init_y @ particles_init_imp_grad_m[i] + T_init_C_T[1, :]).dot(dpos)
                if use_APIC:
                    u_y[face_id] += (particles_imp[1] + delta) * weight
                else:
                    u_y[face_id] += particles_imp[1] * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2])
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] - pos[2]]) * dx
                p2g_weight_z[face_id] += weight
                delta = (grad_T_init_z @ particles_init_imp_grad_m[i] + T_init_C_T[2, :]).dot(dpos)
                if use_APIC:
                    u_z[face_id] += (particles_imp[2] + delta) * weight
                else:
                    u_z[face_id] += particles_imp[2] * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            u_x[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            u_y[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            u_z[I] /= p2g_weight_z[I]

@ti.kernel
def P2G_smoke2(particles_smoke: ti.template(), particles_init_grad_smoke: ti.template(), particles_pos: ti.template(), smoke: ti.template(), smoke_min: ti.template(), smoke_max: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), p2g_weight: ti.template()):
    smoke.fill(0.0)
    smoke_min.fill(1000)
    smoke_max.fill(-1000)
    p2g_weight.fill(0.0)
    for i in particles_smoke:
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5)
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight[face_id] += weight
                delta = dpos @ (T_transpose @ particles_init_grad_smoke[i])
                ti.atomic_min(smoke_min[face_id], particles_smoke[i])
                ti.atomic_max(smoke_max[face_id], particles_smoke[i])
                if use_APIC_smoke:
                    smoke[face_id] += (particles_smoke[i] + delta) * weight
                else:
                    smoke[face_id] += particles_smoke[i] * weight
    for I in ti.grouped(p2g_weight):
        if p2g_weight[I] > 0:
            smoke[I] /= p2g_weight[I]
            smoke[I] = ti.math.clamp(smoke[I], smoke_min[I], smoke_max[I])

@ti.kernel
def P2G_smoke(particles_smoke: ti.template(), particles_init_grad_smoke: ti.template(), particles_pos: ti.template(), smoke: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), p2g_weight: ti.template()):
    smoke.fill(0.0)
    p2g_weight.fill(0.0)
    for i in particles_smoke:
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose @ T_init
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5)
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                p2g_weight[face_id] += weight
                delta = dpos @ (T_transpose @ particles_init_grad_smoke[i])
                if use_APIC_smoke:
                    smoke[face_id] += (particles_smoke[i] + delta) * weight
                else:
                    smoke[face_id] += particles_smoke[i] * weight
    for I in ti.grouped(p2g_weight):
        if p2g_weight[I] > 0:
            smoke[I] /= p2g_weight[I]

def main(from_frame=0):
    from_frame = max(0, from_frame)
    logsdir = out_dir
    os.makedirs(logsdir, exist_ok=True)
    if from_frame <= 0:
        remove_everything_in(logsdir)
    vtkdir = 'vtks'
    vtkdir = os.path.join(logsdir, vtkdir)
    os.makedirs(vtkdir, exist_ok=True)
    vtkdir1 = 'vtks1'
    vtkdir1 = os.path.join(logsdir, vtkdir1)
    os.makedirs(vtkdir1, exist_ok=True)
    vtkdir2 = 'vtks2'
    vtkdir2 = os.path.join(logsdir, vtkdir2)
    os.makedirs(vtkdir2, exist_ok=True)
    vtkdir3 = 'vtks3'
    vtkdir3 = os.path.join(logsdir, vtkdir3)
    os.makedirs(vtkdir3, exist_ok=True)
    vort2dir = 'vort_2D'
    vort2dir = os.path.join(logsdir, vort2dir)
    os.makedirs(vort2dir, exist_ok=True)
    smoke2dir = 'smoke_2D'
    smoke2dir = os.path.join(logsdir, smoke2dir)
    os.makedirs(smoke2dir, exist_ok=True)
    ckptdir = 'ckpts'
    ckptdir = os.path.join(logsdir, ckptdir)
    os.makedirs(ckptdir, exist_ok=True)
    levelsdir = 'levels'
    levelsdir = os.path.join(logsdir, levelsdir)
    os.makedirs(levelsdir, exist_ok=True)
    modeldir = 'model'
    modeldir = os.path.join(logsdir, modeldir)
    os.makedirs(modeldir, exist_ok=True)
    shutil.copyfile(config_path, os.path.join(logsdir, 'config.py'))
    if from_frame <= 0:
        if scene == 'leapfrog':
            init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
            init_vorts_leapfrog_Clebsch(X, wave_grid, smoke, tmp_smoke)
            normalize_wave(wave_grid)
            wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
        elif scene == 'hopf_link':
            init_vorts_two_link_knot(X, wave_grid)
            normalize_wave(wave_grid)
            wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
            get_central_vector(u_x, u_y, u_z, u)
            curl(u, w, dx)
            set_smoke_by_wave2(w, max_w, smoke)
            set_particle_smoke_by_wave(w, max_w, tem_num, grid_delta, new_actual_num, new_particles_smoke_pos, new_particles_smoke_type, new_smoke_particle_num, dx)
            delete_particle_smoke_by_wave(w, new_actual_num, new_particles_smoke_pos, new_particles_smoke_type, new_new_actual_num, new_new_particles_smoke_pos, new_new_particles_smoke_type, dx)
        elif scene == 'trefoil':
            init_vorts_new_trefoil_knot(X, wave_grid)
            normalize_wave(wave_grid)
            wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
            get_central_vector(u_x, u_y, u_z, u)
            curl(u, w, dx)
            set_smoke_by_wave2(w, max_w, smoke)
            set_particle_smoke_by_wave(w, max_w, tem_num, grid_delta, new_actual_num, new_particles_smoke_pos, new_particles_smoke_type, new_smoke_particle_num, dx)
            delete_particle_smoke_by_wave(w, new_actual_num, new_particles_smoke_pos, new_particles_smoke_type, new_new_actual_num, new_new_particles_smoke_pos, new_new_particles_smoke_type, dx)
    else:
        u_x.from_numpy(np.load(os.path.join(ckptdir, 'vel_x_numpy_' + str(from_frame) + '.npy')))
        u_y.from_numpy(np.load(os.path.join(ckptdir, 'vel_y_numpy_' + str(from_frame) + '.npy')))
        u_z.from_numpy(np.load(os.path.join(ckptdir, 'vel_z_numpy_' + str(from_frame) + '.npy')))
        smoke.from_numpy(np.load(os.path.join(ckptdir, 'smoke_numpy_' + str(from_frame) + '.npy')))
    get_central_vector(u_x, u_y, u_z, u)
    curl(u, w, dx)
    w_numpy = w.to_numpy()
    u_numpy = u.to_numpy()
    w_norm = np.linalg.norm(w_numpy, axis=-1)
    u_norm = np.linalg.norm(u_numpy, axis=-1)
    w_max = max(np.abs(w_norm.max()), np.abs(w_norm.min()))
    w_min = -1 * w_max
    write_field(w_norm[:, :, res_z // 2], vort2dir, from_frame, vmin=w_min, vmax=w_max)
    smoke_numpy = smoke.to_numpy()
    smoke_norm = smoke_numpy[..., -1]
    write_image(smoke_numpy[:, :, res_z // 2][..., :3], smoke2dir, from_frame)
    write_w_and_smoke(w_norm, smoke_norm, vtkdir, from_frame)
    np.save(os.path.join(ckptdir, 'smoke_numpy_' + str(from_frame)), smoke_numpy)
    if save_particle_pos_numpy:
        np.save(os.path.join(ckptdir, 'particles_pos_numpy_' + str(from_frame)), particles_pos.to_numpy())
    sub_t = 0.0
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0
    i = -1
    ik = 0
    frame_times = np.zeros(total_steps)
    while True:
        start_time = time.time()
        i += 1
        j = i % reinit_every
        jj = i % reinit_every_smoke
        i_next = i + 1
        j_next = i_next % reinit_every
        print('[Simulate] Running step: ', i, ' / substep: ', j)
        calc_max_speed(u_x, u_y, u_z)
        curr_dt = CFL * dx / max_speed[None]
        if save_frame_each_step:
            output_frame = True
            frame_idx += 1
        elif sub_t + curr_dt >= visualize_dt:
            curr_dt = visualize_dt - sub_t
            sub_t = 0.0
            if frame_idx <= total_steps - 1:
                print(f'frame execution time: {frame_times[frame_idx]:.6f} seconds')
            frame_idx += 1
            output_frame = True
            print(f'Visualized frame {frame_idx}')
        else:
            sub_t += curr_dt
            print(f'Visualize time {sub_t}/{visualize_dt}')
            output_frame = False
        if jj == 0:
            init_particles_pos_uniform(particles_smoke_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
            init_particles_smoke(particles_smoke, particles_init_grad_smoke, particles_smoke_pos, smoke, dx)
            reset_T_to_identity(T_x_init_smoke, T_y_init_smoke, T_z_init_smoke)
            reset_T_to_identity(T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            ikk = i
        kk = (i - ikk) % reinit_every_grad_smoke
        if kk == 0:
            update_T(T_x_init_smoke, T_y_init_smoke, T_z_init_smoke, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            reset_T_to_identity(T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            init_particles_smoke_grad(particles_init_grad_smoke, particles_smoke_pos, smoke, dx)
        stretch_T_and_advect_particles(particles_smoke_pos, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke, u_x, u_y, u_z, curr_dt)
        P2G_smoke2(particles_smoke, particles_init_grad_smoke, particles_smoke_pos, smoke, smoke_min, smoke_max, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke, T_x_init_smoke, T_y_init_smoke, T_z_init_smoke, p2g_weight)
        RK4_particles(new_particles_smoke_pos, u_x, u_y, u_z, curr_dt)
        advect_wave2(X, wave_grid, new_wave_grid, u_x, u_y, u_z, curr_dt)
        copy_to(new_wave_grid, wave_grid)
        normalize_wave(wave_grid)
        wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
        solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
        project_wave(wave_grid, phi_grid, 0.2)
        end_time = time.time()
        frame_time = end_time - start_time
        print(f'step execution time: {frame_time:.6f} seconds')
        if frame_idx <= total_steps - 1:
            frame_times[frame_idx] += frame_time
        print('[Simulate] Done with step: ', i, ' / substep: ', j, '\n', flush=True)
        if output_frame:
            get_central_vector(u_x, u_y, u_z, u)
            curl(u, w, dx)
            w_numpy = w.to_numpy()
            w_norm = np.linalg.norm(w_numpy, axis=-1)
            u_numpy = u.to_numpy()
            print('-------------------------------', u_numpy.shape)
            u_norm = np.linalg.norm(u_numpy, axis=-1)
            write_field(w_norm[:, :, res_z // 2], vort2dir, frame_idx, vmin=w_min, vmax=w_max)
            smoke_numpy = smoke.to_numpy()
            smoke_norm = smoke_numpy[..., -1]
            write_image(smoke_numpy[:, :, res_z // 2][..., :3], smoke2dir, frame_idx)
            write_w_and_smoke(w_norm, smoke_norm, vtkdir, frame_idx)
            write_new_smoke_particles(new_particles_smoke_pos, new_particles_smoke_type, vtkdir1, frame_idx, new_actual_num[None])
            write_w(u_numpy[:, :, :, 0], smoke_norm, vtkdir1, frame_idx)
            write_w(u_numpy[:, :, :, 1], smoke_norm, vtkdir2, frame_idx)
            write_w(u_numpy[:, :, :, 2], smoke_norm, vtkdir3, frame_idx)
            if frame_idx % ckpt_every == 0:
                np.save(os.path.join(ckptdir, 'smoke_numpy_' + str(frame_idx)), smoke_numpy)
                if save_particle_pos_numpy:
                    np.save(os.path.join(ckptdir, 'particles_pos_numpy_' + str(frame_idx)), particles_pos.to_numpy())
            print('[Simulate] Finished frame: ', frame_idx, ' in ', i - last_output_substep, 'substeps \n\n')
            last_output_substep = i
            if frame_idx >= total_frames:
                frame_time_dir = 'frame_time'
                frame_time_dir = os.path.join(logsdir, frame_time_dir)
                os.makedirs(f'{frame_time_dir}', exist_ok=True)
                np.save(f'{frame_time_dir}/frame_times.npy', frame_times)
                break
        if use_total_steps and frame_idx >= total_steps - 1:
            frame_time_dir = 'frame_time'
            frame_time_dir = os.path.join(logsdir, frame_time_dir)
            os.makedirs(f'{frame_time_dir}', exist_ok=True)
            np.save(f'{frame_time_dir}/frame_times.npy', frame_times)
            break
