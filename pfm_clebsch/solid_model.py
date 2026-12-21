"""Solid obstacles, sources and moving boundaries of the scenes."""
import os
import numpy as np
from .params import *
import matplotlib.pyplot as plt
from .levelset import *
from .mesh_interpolation import *
from .taichi_utils import *
from .taichi_utils2 import *
import math

def draw_3D_point(x, y, z):
    ax = plt.subplot(projection='3d')
    ax.set_title('3d_image_show')
    ax.scatter(x, y, z, c='r')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, 'model_points.png'))

def stretch_model(v):
    if scene == 'bunny':
        v[:, 0] *= 2.5
        v[:, 1] *= 2.5
        v[:, 2] *= 2.5
        v[:, 0] += domain_range * 0.8
        v[:, 1] += domain_range / 2
        v[:, 2] += domain_range / 2

def read_obj(path):
    v, f = [], []
    for line in open(path):
        t = line.split()
        if t and t[0] == 'v':
            v.append([float(x) for x in t[1:4]])
        elif t and t[0] == 'f':
            f.append([int(x.split('/')[0]) - 1 for x in t[1:4]])
    return np.array(v, dtype=np.float64), np.array(f, dtype=np.int32)

def load_model(model_name, boundary_mask, solid_model_mask, dx, verbose=True):
    v, f = read_obj(model_name)
    (max_x, min_x) = (np.max(v[:, 0]), np.min(v[:, 0]))
    (max_y, min_y) = (np.max(v[:, 1]), np.min(v[:, 1]))
    (max_z, min_z) = (np.max(v[:, 2]), np.min(v[:, 2]))
    if verbose:
        print(max_x, min_x, max_y, min_y, max_z, min_z)
        print('shape of vertex array', v.shape, 'shape of face array', f.shape)
    ratio_y = (max_y - min_y) / (max_z - min_z)
    ratio_x = (max_x - min_x) / (max_z - min_z)
    v[:, 0] = ((v[:, 0] - min_x) / (max_x - min_x) - 0.5) * ratio_x
    v[:, 1] = ((v[:, 1] - min_y) / (max_y - min_y) - 0.5) * ratio_y
    v[:, 2] = (v[:, 2] - min_z) / (max_z - min_z) - 0.5
    stretch_model(v)
    mesh_v = ti.Vector.field(3, float, shape=v.shape[0])
    mesh_f = ti.Vector.field(3, int, shape=f.shape[0])
    mesh_v.from_numpy(v)
    mesh_f.from_numpy(f)
    draw_3D_point(v[:, 0], v[:, 1], v[:, 2])
    level_set = LevelSet([res_x, res_y, res_z], dx, mesh_f)
    level_set.redistance(mesh_v)
    level_set.fill_occu1(boundary_mask)
    level_set.fill_occu1(solid_model_mask)

@ti.func
def mask_at(boundary_mask, grid_idx):
    """boundary_mask at a cell index that may lie outside the grid: the read is made as long as the flat
    row-major index stays inside the field (it then returns the cell with that flat index), 0 beyond the field."""
    res = 0.0
    flat = (grid_idx[0] * res_y + grid_idx[1]) * res_z + grid_idx[2]
    if 0 <= flat < res_x * res_y * res_z:
        res = boundary_mask[grid_idx]
    return res

@ti.func
def in_source(grid_idx, boundary_mask, dx):
    res = False
    if scene == 'bunny':
        pos = (grid_idx + ti.Vector([0.5, 0.5, 0.5])) * dx
        pos_2D = ti.Vector([pos[1], pos[2]])
        if domain_range * 0.05 < pos[0] < domain_range * 0.15 and mask_at(boundary_mask, grid_idx) <= 0 and ((pos_2D - domain_range * ti.Vector([0.5, 0.5])).norm() < domain_range * 0.075):
            res = True
    elif scene == 'multi_obstacles':
        pos = (grid_idx + ti.Vector([0.5, 0.5, 0.5])) * dx
        pos_2D = ti.Vector([pos[1], pos[2]])
        if pos[0] < domain_range * 0.025 and mask_at(boundary_mask, grid_idx) <= 0 and (pos[1] < domain_range * 0.15):
            res = True
    elif scene == 'kh':
        pos = (grid_idx + ti.Vector([0.5, 0.5, 0.5])) * dx
        pos_2D = ti.Vector([pos[1], pos[2]])
        if pos[0] < domain_range * 0.025 and mask_at(boundary_mask, grid_idx) <= 0 and (pos[1] < domain_range * 0.75):
            res = True
    elif scene == 'paddle':
        res = False
    return res

@ti.func
def check_source_pos(boundary_mask, pos, dx):
    grid_idx = ti.floor(pos / dx, int)
    return check_source_grid(boundary_mask, grid_idx, dx)

@ti.func
def check_source_pos_smoke(boundary_mask, pos, dx):
    grid_idx = ti.floor(pos / dx, int)
    pos_2D = ti.Vector([pos[1], pos[2]])
    res = False
    if scene == 'bunny':
        if pos[0] < domain_range * 0.05 and mask_at(boundary_mask, grid_idx) <= 0 and ((pos_2D - domain_range * ti.Vector([0.5, 0.5])).norm() < domain_range * 0.08) and ((pos_2D - domain_range * ti.Vector([0.5, 0.5])).norm() > domain_range * 0.07):
            res = True
    elif scene == 'multi_obstacles':
        if pos[0] < domain_range * 0.025 and mask_at(boundary_mask, grid_idx) <= 0 and (pos[1] < domain_range * 0.15):
            res = True
    elif scene == 'kh':
        if pos[0] < domain_range * 0.025 and mask_at(boundary_mask, grid_idx) <= 0 and (pos[1] < domain_range * 0.75):
            res = True
    elif scene == 'paddle':
        res = False
    return res

@ti.func
def check_source_grid(boundary_mask, grid_idx, dx):
    res = False
    if mask_at(boundary_mask, grid_idx) == 2:
        res = True
    return res

@ti.func
def set_source_velocity(pos):
    v = ti.Vector([0.0, 0.0, 0.0])
    if scene == 'bunny':
        v = ti.Vector([1, 0.0, 0.0]) * source_velocity
    elif scene == 'multi_obstacles':
        v = ti.Vector([1, 0.0, 0.0]) * source_velocity
    elif scene == 'kh':
        if pos[1] < domain_range * 0.25:
            v = ti.Vector([1, 0.0, 0.0]) * source_velocity
        elif pos[1] < domain_range * 0.5:
            v = ti.Vector([1, 0.0, 0.0]) * source_velocity1
        elif pos[1] < domain_range * 0.75:
            v = ti.Vector([1, 0.0, 0.0]) * source_velocity2
    elif scene == 'paddle':
        v = ti.Vector([1, 0.0, 0.0]) * source_velocity
    return v

@ti.func
def set_background_velocity():
    v = ti.Vector([0.0, 0.0, 0.0])
    if scene == 'bunny':
        v = ti.Vector([1, 0.0, 0.0]) * background_velocity
    elif scene == 'multi_obstacles':
        v = ti.Vector([1, 0.0, 0.0]) * background_velocity
    elif scene == 'kh':
        v = ti.Vector([1, 0.0, 0.0]) * background_velocity
    elif scene == 'paddle':
        v = ti.Vector([1, 0.0, 0.0]) * background_velocity
    return v

@ti.kernel
def set_particle_psi_constant_velocity(particles_pos: ti.template(), particles_wave: ti.template(), boundary_mask: ti.template(), dx: float, curr_time: float):
    for I in particles_pos:
        pos = particles_pos[I]
        if check_source_pos(boundary_mask, pos, dx):
            particles_wave[I] = wave_mul_complex(vel2Psi(set_source_velocity(pos), pos), phase2complex(-curr_time * source_velocity * source_velocity))

@ti.kernel
def set_psi_constant_velocity(psi_grid: ti.template(), boundary_mask: ti.template(), dx: float, curr_time: float):
    for (i, j, k) in psi_grid:
        pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
        if check_source_grid(boundary_mask, ti.Vector([i, j, k]), dx):
            psi_grid[i, j, k] = wave_mul_complex(vel2Psi(set_source_velocity(pos), pos), phase2complex(-curr_time * source_velocity * source_velocity))

@ti.kernel
def set_fine_psi_constant_velocity(psi_grid: ti.template(), boundary_mask: ti.template(), axis: ti.template(), sign: float, dx: float, sdx: float, Bx: float, By: float, Bz: float, curr_time: float):
    for (i, j, k) in psi_grid:
        pos = ti.Vector([i + Bx, j + By, k + Bz]) * dx + axis * sign * sdx
        if check_source_pos(boundary_mask, pos, dx):
            psi_grid[i, j, k] = wave_mul_complex(vel2Psi(set_source_velocity(pos), pos), phase2complex(-curr_time * source_velocity * source_velocity))

@ti.func
def set_smoke_color(pos):
    res = ti.Vector([1.0, 1.0, 1.0, 1.0])
    if scene == 'kh':
        if domain_range * 0.0 < pos[1] < domain_range * 0.25:
            res = ti.Vector([1.0, 0, 0, 1.0])
        elif domain_range * 0.25 < pos[1] < domain_range * 0.5:
            res = ti.Vector([0, 1.0, 0, 1.0])
        elif domain_range * 0.5 < pos[1] < domain_range * 0.75:
            res = ti.Vector([0, 0, 1.0, 1.0])
    else:
        res = ti.Vector([1.0, 1.0, 1.0, 1.0])
    return res

@ti.func
def normalize_smoke_color(smoke):
    res = smoke
    if scene == 'kh':
        if res[0] < 0:
            res[0] = 0
        if res[1] < 0:
            res[1] = 0
        if res[2] < 0:
            res[2] = 0
        sum0 = res[0] + res[1] + res[2]
        if sum0 > 0:
            res[0] = res[0] / sum0 * smoke[3]
            res[1] = res[1] / sum0 * smoke[3]
            res[2] = res[2] / sum0 * smoke[3]
        else:
            smoke[3] = sum0
    return res

@ti.kernel
def set_smoke_constant_grid(boundary_mask: ti.template(), smoke: ti.template(), dx: float):
    for (i, j, k) in smoke:
        pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
        if check_source_pos_smoke(boundary_mask, pos, dx):
            smoke[i, j, k] = set_smoke_color(pos)
        smoke[i, j, k] = normalize_smoke_color(smoke[i, j, k])

@ti.kernel
def set_smoke_constant(boundary_mask: ti.template(), particles_pos: ti.template(), particles_smoke: ti.template(), dx: float):
    for I in ti.grouped(particles_smoke):
        pos = particles_pos[I]
        if check_source_pos_smoke(boundary_mask, pos, dx):
            particles_smoke[I] = set_smoke_color(pos)
        elif pos[0] < 0:
            particles_smoke[I] = ti.Vector([0.0, 0.0, 0.0, 0.0])
        particles_smoke[I] = normalize_smoke_color(particles_smoke[I])

@ti.func
def in_sphere(pos, c, r):
    return (pos - c).norm() < r

@ti.func
def in_cylinder(pos, c, r):
    pos_2D = ti.Vector([pos[0], pos[2]])
    c_2D = ti.Vector([c[0], c[2]])
    return (pos_2D - c_2D).norm() < r

@ti.kernel
def set_boundary(boundary_mask: ti.template(), dx: float):
    for (i, j, k) in boundary_mask:
        if scene == 'bunny':
            pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
            pos_2D = ti.Vector([pos[1], pos[2]])
            if in_source(ti.Vector([i, j, k]), boundary_mask, dx):
                boundary_mask[i, j, k] = 2
        if scene == 'multi_obstacles':
            pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
            pos_2D = ti.Vector([pos[1], pos[2]])
            r1 = 1.0
            r2 = 0.8
            r3 = 0.8
            r4 = 0.8
            r5 = 1.25
            r6 = 0.8
            c1 = ti.Vector([0.3 * 2 * domain_range, r1, 0.35 * domain_range])
            c2 = ti.Vector([0.4 * 2 * domain_range, 0.0, 0.65 * domain_range])
            c3 = ti.Vector([0.6 * 2 * domain_range, r3, 0.6 * domain_range])
            c4 = ti.Vector([0.5 * 2 * domain_range, 0.0, 0.325 * domain_range])
            c5 = ti.Vector([0.75 * 2 * domain_range, r5, 0.3 * domain_range])
            c6 = ti.Vector([0.8 * 2 * domain_range, 0.0, 0.7 * domain_range])
            if in_sphere(pos, c1, r1) or in_cylinder(pos, c2, r2) or in_sphere(pos, c3, r3) or in_cylinder(pos, c4, r4) or in_sphere(pos, c5, r5) or in_cylinder(pos, c6, r6):
                boundary_mask[i, j, k] = 1
            if in_source(ti.Vector([i, j, k]), boundary_mask, dx):
                boundary_mask[i, j, k] = 2
        if scene == 'kh':
            if in_source(ti.Vector([i, j, k]), boundary_mask, dx):
                boundary_mask[i, j, k] = 2
        if scene == 'paddle':
            if in_source(ti.Vector([i, j, k]), boundary_mask, dx):
                boundary_mask[i, j, k] = 2

def move_boundary_mask(boundary_mask, boundary_vel, dx, _t):
    if scene == 'paddle':
        moving_paddle_boundary_mask(boundary_mask, boundary_vel, dx, _t)

@ti.kernel
def moving_paddle_boundary_mask(boundary_mask: ti.template(), boundary_vel: ti.template(), dx: float, _t: float):
    t = _t * 0.25
    tmp_dt = 0.001
    pos_left = 0.5 * domain_range
    pos_right = 1.7 * domain_range
    COM = ti.Vector([lerp(pos_left, pos_right, 0.5 * (1 + ti.cos(t))), 0.5 * domain_range, 0.5 * domain_range])
    COM_next = ti.Vector([lerp(pos_left, pos_right, 0.5 * (1 + ti.cos(t + tmp_dt))), 0.5 * domain_range, 0.5 * domain_range])
    body2world = ti.math.rot_yaw_pitch_roll(0.0, 0.0, 1.5 * t)
    world2body = body2world.inverse()
    body2world_next = ti.math.rot_yaw_pitch_roll(0.0, 0.0, 1.5 * (t + tmp_dt))
    world2body_next = body2world_next.inverse()
    x_width = 0.025 * domain_range
    y_width = 0.27 * domain_range
    z_width = 0.27 * domain_range
    for (i, j, k) in boundary_mask:
        pos_world = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
        pos = pos_world - COM
        pos = (world2body @ ti.Vector([pos.x, pos.y, pos.z, 1])).xyz
        if -x_width < pos.x < x_width and -y_width < pos.y < y_width and (-z_width < pos.z < z_width):
            boundary_mask[i, j, k] = 1
            pos_world_next = (body2world_next @ ti.Vector([pos.x, pos.y, pos.z, 1])).xyz + COM_next
            boundary_vel[i, j, k] = (pos_world_next - pos_world) / tmp_dt
        else:
            boundary_mask[i, j, k] = 0
            boundary_vel[i, j, k] *= 0
