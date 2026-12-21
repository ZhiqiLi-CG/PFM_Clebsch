"""Clebsch wave-function particle flow map solver with sources, static and moving solids,
and blending with the semi-Lagrangian velocity near solids."""
from .params import *
from .taichi_utils import *
from .taichi_utils2 import *
from .mgpcg_solid import MGPCG_3_surface
from .mgpcg_moving_solid import MGPCG_3_Moving_solid
from .init_conditions import *
from .io_utils import *
import shutil
import time
from .wave2vel import *
from .advect import *
from .p2g import *
from .g2p import *
from .solid_model import *
dx = domain_range / res_y
sdx = small_dx_ratio * dx
ti.init(arch=ti.cuda, device_memory_GB=device_memory_GB, debug=False)
particles_per_cell_axis = 2
dist_between_neighbor = dx / particles_per_cell_axis
one_sixth = 1.0 / 6
boundary_mask = ti.field(float, shape=(res_x, res_y, res_z))
boundary_vel = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
solid_model_mask = ti.field(float, shape=(res_x, res_y, res_z))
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
initial_smoke_particle_num = (res_x + tem_ratio * res_y) * int(res_y / tem_ratio_y) * int(res_z / tem_ratio_z) * particles_per_cell
smoke_particle_num = initial_smoke_particle_num * total_particles_num_ratio
particles_pos = ti.Vector.field(3, float, shape=particle_num)
particles_active = ti.field(int, shape=particle_num)
particles_smoke = ti.Vector.field(4, float, shape=smoke_particle_num)
particles_init_grad_smoke = ti.Matrix.field(3, 4, float, shape=smoke_particle_num)
particles_smoke_pos = ti.Vector.field(3, float, shape=smoke_particle_num)
particles_smoke_active = ti.field(int, shape=smoke_particle_num)
particles_smoke_active.fill(1)
wave = ti.Vector.field(4, float, shape=particle_num)
wave_grad1 = ti.Vector.field(3, float, shape=particle_num)
wave_grad2 = ti.Vector.field(3, float, shape=particle_num)
wave_grad3 = ti.Vector.field(3, float, shape=particle_num)
wave_grad4 = ti.Vector.field(3, float, shape=particle_num)
wave_grid = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
phi_grid = ti.field(float, shape=(res_x, res_y, res_z))
T_x_init = ti.Vector.field(3, float, shape=particle_num)
T_y_init = ti.Vector.field(3, float, shape=particle_num)
T_z_init = ti.Vector.field(3, float, shape=particle_num)
T_x_init_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
T_y_init_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
T_z_init_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
T_x_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_y_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_z_grad_m = ti.Vector.field(3, float, shape=particle_num)
T_x_grad_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
T_y_grad_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
T_z_grad_smoke = ti.Vector.field(3, float, shape=smoke_particle_num)
u = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
w = ti.Vector.field(3, float, shape=(res_x, res_y, res_z))
u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
ad_u_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
ad_u_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
ad_u_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
if use_small_grid:
    wave_x1 = ti.Vector.field(4, float, shape=(res_x + 1, res_y, res_z))
    wave_x2 = ti.Vector.field(4, float, shape=(res_x + 1, res_y, res_z))
    wave_y1 = ti.Vector.field(4, float, shape=(res_x, res_y + 1, res_z))
    wave_y2 = ti.Vector.field(4, float, shape=(res_x, res_y + 1, res_z))
    wave_z1 = ti.Vector.field(4, float, shape=(res_x, res_y, res_z + 1))
    wave_z2 = ti.Vector.field(4, float, shape=(res_x, res_y, res_z + 1))
p2g_weight = ti.field(float, shape=(res_x, res_y, res_z))
p2g_weight_x = ti.field(float, shape=(res_x + 1, res_y, res_z))
p2g_weight_y = ti.field(float, shape=(res_x, res_y + 1, res_z))
p2g_weight_z = ti.field(float, shape=(res_x, res_y, res_z + 1))
max_speed = ti.field(float, shape=())
smoke = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
smoke_min = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
smoke_max = ti.Vector.field(4, float, shape=(res_x, res_y, res_z))
new_smoke_particle_num = 3000000
new_particles_smoke_pos = ti.Vector.field(3, float, shape=new_smoke_particle_num)
new_particles_smoke_type = ti.field(int, shape=new_smoke_particle_num)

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
def RK4_T_forward(psi: ti.template(), particles_active: ti.template(), T_x: ti.template(), T_y: ti.template(), T_z: ti.template(), u_x0: ti.template(), u_y0: ti.template(), u_z0: ti.template(), dt: float):
    for i in psi:
        if particles_active[i] == 1:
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

def stretch_T_and_advect_particles(particles_pos, particles_active, T_x, T_y, T_z, u_x, u_y, u_z, dt):
    RK4_T_forward(particles_pos, particles_active, T_x, T_y, T_z, u_x, u_y, u_z, dt)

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
def normalize_wave(wave: ti.template()):
    for I in ti.grouped(wave):
        if wave_norm(wave[I]) > 0:
            wave[I] = wave[I] / wave_norm(wave[I])

@ti.kernel
def P2G_smoke(particles_smoke: ti.template(), particles_init_grad_smoke: ti.template(), particles_pos: ti.template(), smoke: ti.template(), smoke_min: ti.template(), smoke_max: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), p2g_weight: ti.template()):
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
def fusion_velocity(u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), ad_u_x: ti.template(), ad_u_y: ti.template(), ad_u_z: ti.template()):
    beta = fusion_ratio
    for I in ti.grouped(u_x):
        u_x[I] = beta * u_x[I] + (1 - beta) * ad_u_x[I]
    for I in ti.grouped(u_y):
        u_y[I] = beta * u_y[I] + (1 - beta) * ad_u_y[I]
    for I in ti.grouped(u_z):
        u_z[I] = beta * u_z[I] + (1 - beta) * ad_u_z[I]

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
        if scene == 'bunny':
            boundary_types = ti.Matrix([[2, 2], [2, 2], [2, 2]], ti.i32)
            solver = MGPCG_3_surface(boundary_types=boundary_types, boundary_mask=boundary_mask, solid_model_mask=solid_model_mask, N=[res_x, res_y, res_z], base_level=3)
            boundary_mask.fill(0.0)
            solid_model_mask.fill(0.0)
            load_model(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', 'bunny.obj'), boundary_mask, solid_model_mask, dx)
            set_boundary(boundary_mask, dx)
            init_psi_constant_velocity(wave_grid, boundary_mask, dx)
            normalize_wave(wave_grid)
            wave2velocity2(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
        elif scene == 'multi_obstacles':
            boundary_types = ti.Matrix([[2, 1], [2, 2], [2, 2]], ti.i32)
            solver = MGPCG_3_surface(boundary_types=boundary_types, boundary_mask=boundary_mask, solid_model_mask=solid_model_mask, N=[res_x, res_y, res_z], base_level=3)
            boundary_mask.fill(0.0)
            solid_model_mask.fill(0.0)
            set_boundary(boundary_mask, dx)
            init_psi_constant_velocity(wave_grid, boundary_mask, dx)
            normalize_wave(wave_grid)
            wave2velocity2(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
        elif scene == 'kh':
            boundary_types = ti.Matrix([[2, 1], [2, 2], [2, 2]], ti.i32)
            solver = MGPCG_3_surface(boundary_types=boundary_types, boundary_mask=boundary_mask, solid_model_mask=solid_model_mask, N=[res_x, res_y, res_z], base_level=3)
            boundary_mask.fill(0.0)
            solid_model_mask.fill(0.0)
            set_boundary(boundary_mask, dx)
            init_psi_constant_velocity(wave_grid, boundary_mask, dx)
            normalize_wave(wave_grid)
            wave2velocity2(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
        elif scene == 'paddle':
            boundary_types = ti.Matrix([[2, 2], [2, 2], [2, 2]], ti.i32)
            solver = MGPCG_3_Moving_solid(boundary_types=boundary_types, boundary_mask=boundary_mask, boundary_vel=boundary_vel, solid_model_mask=solid_model_mask, N=[res_x, res_y, res_z], base_level=3)
            boundary_mask.fill(0.0)
            solid_model_mask.fill(0.0)
            set_boundary(boundary_mask, dx)
            move_boundary_mask(boundary_mask, boundary_vel, dx, 0.0)
            init_moving_paddle_smoke(X, smoke)
            init_moving_paddle_smoke_particles(new_particles_smoke_pos, new_particles_smoke_type, new_smoke_particle_num)
            init_psi_constant_velocity(wave_grid, boundary_mask, dx)
            normalize_wave(wave_grid)
            wave2velocity2(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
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
    write_w_and_smoke(boundary_mask.to_numpy(), smoke_norm, vtkdir, from_frame)
    np.save(os.path.join(ckptdir, 'smoke_numpy_' + str(from_frame)), smoke_numpy)
    if save_particle_pos_numpy:
        np.save(os.path.join(ckptdir, 'particles_pos_numpy_' + str(from_frame)), particles_pos.to_numpy())
    sub_t = 0.0
    frame_idx = from_frame
    last_output_substep = 0
    num_reinits = 0
    i = -1
    ik = 0
    ikk = 0
    curr_time = 0.0
    frame_times = np.zeros(total_steps)
    while True:
        start_time = time.time()
        i += 1
        j = i % reinit_every
        i_next = i + 1
        j_next = i_next % reinit_every
        jj = i % reinit_every_smoke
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
        if j == 0:
            print('[Simulate] Reinitializing the flow map for the: ', num_reinits, ' time!')
            if reinit_particle_pos or i == 0:
                init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
                ik = i
            init_particles_pos_uniform(particles_pos, X, res_x, res_y, particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
            mask_particles(boundary_mask, particles_pos, particles_active, dx)
            copy_to(u_x, ad_u_x)
            copy_to(u_y, ad_u_y)
            copy_to(u_z, ad_u_z)
            if i == 0:
                set_psi_constant_velocity(wave_grid, boundary_mask, dx, curr_time)
                wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
            elif use_small_grid:
                set_fine_psi_constant_velocity(wave_x1, boundary_mask, ti.Vector([1.0, 0.0, 0.0]), 1, dx, sdx, 0.0, 0.5, 0.5, curr_time)
                set_fine_psi_constant_velocity(wave_x2, boundary_mask, ti.Vector([1.0, 0.0, 0.0]), -1, dx, sdx, 0.0, 0.5, 0.5, curr_time)
                set_fine_psi_constant_velocity(wave_y1, boundary_mask, ti.Vector([0.0, 1.0, 0.0]), 1, dx, sdx, 0.5, 0.0, 0.5, curr_time)
                set_fine_psi_constant_velocity(wave_y2, boundary_mask, ti.Vector([0.0, 1.0, 0.0]), -1, dx, sdx, 0.5, 0.0, 0.5, curr_time)
                set_fine_psi_constant_velocity(wave_z1, boundary_mask, ti.Vector([0.0, 0.0, 1.0]), 1, dx, sdx, 0.5, 0.5, 0.0, curr_time)
                set_fine_psi_constant_velocity(wave_z2, boundary_mask, ti.Vector([0.0, 0.0, 1.0]), -1, dx, sdx, 0.5, 0.5, 0.0, curr_time)
                wave2velocity4(wave_x1, wave_x2, wave_y1, wave_y2, wave_z1, wave_z2, u_x, u_y, u_z, dx, sdx, max_speed)
            else:
                set_psi_constant_velocity(wave_grid, boundary_mask, dx, curr_time)
                wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
            solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx)
            project_wave(wave_grid, phi_grid, 1.0)
            normalize_wave(wave_grid)
            boundary_extrapolate(wave_grid, boundary_mask)
            boundary_extrapolate_moving_object(wave_grid, boundary_mask, boundary_vel, dx)
            normalize_wave(wave_grid)
            G2P_wave(wave, wave_grid, particles_pos, dx)
            normalize_wave(wave)
            set_particle_psi_constant_velocity(particles_pos, wave, boundary_mask, dx, curr_time)
            normalize_wave(wave_grid)
            normalize_wave(wave)
            reset_T_to_identity(T_x_init, T_y_init, T_z_init)
            reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
            copy_to(ad_u_x, u_x)
            copy_to(ad_u_y, u_y)
            copy_to(ad_u_z, u_z)
        k = (i - ik) % reinit_every_grad_m
        kk = (i - ikk) % reinit_every_grad_smoke
        if jj == 0:
            init_particles_pos_uniform_smoke(particles_smoke_pos, X, res_x + tem_ratio * res_y, int(res_y / tem_ratio_y), int(res_z / tem_ratio_z), particles_per_cell, dx, particles_per_cell_axis, dist_between_neighbor)
            set_smoke_constant_grid(boundary_mask, smoke, dx)
            init_particles_smoke(particles_smoke, particles_init_grad_smoke, particles_smoke_pos, smoke, dx)
            set_smoke_constant(boundary_mask, particles_smoke_pos, particles_smoke, dx)
            reset_T_to_identity(T_x_init_smoke, T_y_init_smoke, T_z_init_smoke)
            reset_T_to_identity(T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            ikk = i
        if k == 0:
            update_T(T_x_init, T_y_init, T_z_init, T_x_grad_m, T_y_grad_m, T_z_grad_m)
            reset_T_to_identity(T_x_grad_m, T_y_grad_m, T_z_grad_m)
            boundary_extrapolate(wave_grid, boundary_mask)
            boundary_extrapolate_moving_object(wave_grid, boundary_mask, boundary_vel, dx)
            G2P_wave_grad(wave, wave_grid, particles_pos, wave_grad1, wave_grad2, wave_grad3, wave_grad4, dx)
        if kk == 0:
            update_T(T_x_init_smoke, T_y_init_smoke, T_z_init_smoke, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            reset_T_to_identity(T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke)
            init_particles_smoke_grad(particles_init_grad_smoke, particles_smoke_pos, smoke, dx)
        if use_midpoint_vel:
            copy_to(u_x, p2g_weight_x)
            copy_to(u_y, p2g_weight_y)
            copy_to(u_z, p2g_weight_z)
            advect_u(p2g_weight_x, p2g_weight_y, p2g_weight_z, u_x, u_y, u_z, dx, 0.5 * curr_dt)
            solver.Poisson(u_x, u_y, u_z, False)
        move_boundary_mask(boundary_mask, boundary_vel, dx, curr_time)
        stretch_T_and_advect_particles(particles_pos, particles_active, T_x_grad_m, T_y_grad_m, T_z_grad_m, u_x, u_y, u_z, curr_dt)
        stretch_T_and_advect_particles(particles_smoke_pos, particles_smoke_active, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke, u_x, u_y, u_z, curr_dt)
        if scene == 'paddle':
            RK4_particles(new_particles_smoke_pos, u_x, u_y, u_z, curr_dt)
        curr_time += curr_dt
        mask_particles(boundary_mask, particles_pos, particles_active, dx)
        mask_particles_smoke(boundary_mask, particles_smoke_pos, particles_smoke, particles_smoke_active, dx)
        set_particle_psi_constant_velocity(particles_pos, wave, boundary_mask, dx, curr_time)
        if use_small_grid:
            P2G_wave3_1_with_active(wave, particles_pos, T_x_grad_m, T_y_grad_m, T_z_grad_m, T_x_init, T_y_init, T_z_init, wave_grad1, wave_grad2, wave_grad3, wave_grad4, wave_x1, wave_x2, wave_y1, wave_y2, wave_z1, wave_z2, p2g_weight_x, p2g_weight_y, p2g_weight_z, dx, particles_active)
            P2G_wave3_2_with_active(wave, particles_pos, T_x_grad_m, T_y_grad_m, T_z_grad_m, T_x_init, T_y_init, T_z_init, wave_grad1, wave_grad2, wave_grad3, wave_grad4, wave_x1, wave_x2, wave_y1, wave_y2, wave_z1, wave_z2, p2g_weight_x, p2g_weight_y, p2g_weight_z, dx, particles_active)
        P2G_wave2_with_active(wave, wave_grid, p2g_weight, particles_pos, T_x_grad_m, T_y_grad_m, T_z_grad_m, T_x_init, T_y_init, T_z_init, wave_grad1, wave_grad2, wave_grad3, wave_grad4, dx, particles_active)
        normalize_wave(wave_grid)
        copy_to(u_x, p2g_weight_x)
        copy_to(u_y, p2g_weight_y)
        copy_to(u_z, p2g_weight_z)
        copy_to(u_x, ad_u_x)
        copy_to(u_y, ad_u_y)
        copy_to(u_z, ad_u_z)
        advect_u(p2g_weight_x, p2g_weight_y, p2g_weight_z, ad_u_x, ad_u_y, ad_u_z, dx, curr_dt)
        if use_small_grid:
            wave2velocity4(wave_x1, wave_x2, wave_y1, wave_y2, wave_z1, wave_z2, u_x, u_y, u_z, dx, sdx, max_speed)
        else:
            wave2velocity3(wave_grid, u_x, u_y, u_z, dx)
        fusion_velocity(u_x, u_y, u_z, ad_u_x, ad_u_y, ad_u_z)
        set_smoke_constant(boundary_mask, particles_smoke_pos, particles_smoke, dx)
        P2G_smoke(particles_smoke, particles_init_grad_smoke, particles_smoke_pos, smoke, smoke_min, smoke_max, T_x_grad_smoke, T_y_grad_smoke, T_z_grad_smoke, T_x_init_smoke, T_y_init_smoke, T_z_init_smoke, p2g_weight)
        set_smoke_constant_grid(boundary_mask, smoke, dx)
        solver.Poisson_out_p(u_x, u_y, u_z, phi_grid, dx, False)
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
            if scene == 'paddle':
                write_new_smoke_particles(new_particles_smoke_pos, new_particles_smoke_type, vtkdir1, frame_idx, new_smoke_particle_num)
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
