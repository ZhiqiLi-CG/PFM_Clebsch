"""Initial conditions and particle seeding."""
from .taichi_utils import *
from .taichi_utils2 import *
import math
from .params import *
from .solid_model import *
import taichi as ti

@ti.kernel
def init_psi_constant_velocity(psi_grid: ti.template(), boundary_mask: ti.template(), dx: float):
    for (i, j, k) in psi_grid:
        pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
        if check_source_grid(boundary_mask, ti.Vector([i, j, k]), dx):
            psi_grid[i, j, k] = vel2Psi(set_source_velocity(pos), pos)
        else:
            psi_grid[i, j, k] = vel2Psi(set_background_velocity(), pos)

@ti.kernel
def boundary_extrapolate(wave_function: ti.template(), boundary_mask: ti.template()):
    for (i, j, k) in boundary_mask:
        if boundary_mask[i, j, k] == 1:
            if use_free_surface_type_extrapolation:
                weight = 0
                wave = ti.Vector([0.0, 0.0, 0.0, 0.0])
                I = ti.Vector([i, j, k])
                for offset in ti.grouped(ti.ndrange(*((-1, 2),) * dim)):
                    idx = I + offset
                    if boundary_mask[idx] != 1:
                        wave += wave_function[idx]
                        weight += 1
                if weight > 0:
                    wave_function[I] = wave / weight
            else:
                wave_function[i, j, k] = ti.Vector([0.0, 0.0, 0.0, 0.0])

@ti.kernel
def boundary_extrapolate_moving_object(wave_function: ti.template(), boundary_mask: ti.template(), boundary_vel: ti.template(), dx: float):
    for (i, j, k) in boundary_mask:
        if boundary_mask[i, j, k] == 1:
            if scene == 'paddle':
                wave = ti.Vector([0.0, 0.0, 0.0, 0.0])
                I = ti.Vector([i, j, k])
                for d in range(dim):
                    for ii in range(-1, 2):
                        if ii != 0:
                            offset = ti.Vector([0, 0, 0])
                            offset[d] = ii
                            idx = I + offset
                            if boundary_mask[idx] != 1:
                                wave += vel2Psi3(wave_function[idx], boundary_vel[I], -offset * dx)
                wave_function[I] = wave

@ti.kernel
def mask_particles(boundary_mask: ti.template(), particles_pos: ti.template(), particles_active: ti.template(), dx: float):
    particles_active.fill(1)
    for i in particles_pos:
        grid_idx = ti.floor(particles_pos[i] / dx, int)
        if not (grid_idx[0] >= 0 and grid_idx[0] < res_x - 0 and (grid_idx[1] >= 0) and (grid_idx[1] < res_y - 0) and (grid_idx[2] >= 0) and (grid_idx[2] < res_z - 0)):
            particles_active[i] = 0
        elif mask_at(boundary_mask, grid_idx) == 1:
            particles_active[i] = 0

@ti.kernel
def mask_particles_smoke(boundary_mask: ti.template(), particles_pos: ti.template(), particles_smoke: ti.template(), particles_active: ti.template(), dx: float):
    particles_active.fill(1)
    for i in particles_pos:
        grid_idx = ti.floor(particles_pos[i] / dx, int)
        if not (grid_idx[0] < res_x - 0 and grid_idx[1] >= 0 and (grid_idx[1] < res_y - 0) and (grid_idx[2] >= 0) and (grid_idx[2] < res_z - 0)):
            particles_active[i] = 0
        elif mask_at(boundary_mask, grid_idx) == 1:
            particles_active[i] = 0
            particles_smoke[i] = ti.Vector([0.0, 0.0, 0.0, 0.0])

@ti.kernel
def add_vortex_ring_smoke_only(w: float, rad: float, delta: float, c: ti.types.vector(3, float), unit_x: ti.types.vector(3, float), unit_y: ti.types.vector(3, float), pf: ti.template(), smokef: ti.template(), color: ti.types.vector(3, float), num_samples: int):
    curve_length = 2 * math.pi * rad / num_samples
    for (i, j, k) in smokef:
        for l in range(num_samples):
            theta = l / num_samples * 2 * math.pi
            p_sampled = rad * (ti.cos(theta) * unit_x + ti.sin(theta) * unit_y) + c
            p_diff = pf[i, j, k] - p_sampled
            r = p_diff.norm()
            smokef[i, j, k][3] += curve_length * ti.exp(-(r / delta) ** 3)
    for (i, j, k) in smokef:
        if smokef[i, j, k][3] > smoke_filter:
            smokef[i, j, k][3] = 1.0
            smokef[i, j, k].xyz = color
        else:
            smokef[i, j, k] = ti.Vector([0.0, 0.0, 0.0, 0.0])

@ti.kernel
def add_vortex_ring_and_smoke_Clebsch2(w: float, rad: float, delta: float, c: ti.types.vector(3, float), unit_x: ti.types.vector(3, float), unit_y: ti.types.vector(3, float), pf: ti.template(), wavef: ti.template(), smokef: ti.template(), color: ti.types.vector(3, float), num_samples: int):
    for I in ti.grouped(wavef):
        dist_vec = pf[I] - c
        cylinder_normal = ti.math.cross(unit_x, unit_y)
        z = ti.math.dot(cylinder_normal, dist_vec)
        rx = z / rad
        r2 = (pf[I] - c).norm() ** 2 / rad ** 2
        D = ti.exp(-(r2 / 9) ** 4)
        q = ti.Vector([2.0 * rx * D / (r2 + 1), (r2 + 1.0 - 2.0 * D) / (r2 + 1)])
        comp = complex_mul(wavef[I][0:2], q)
        (wavef[I][0], wavef[I][1]) = (comp[0], comp[1])

@ti.kernel
def wave_init_epsilon(wave: ti.template(), X: ti.template()):
    for I in ti.grouped(wave):
        pos = X[I]
        wave[I] = ti.Vector([1.0, 0.0, epsilon_init, 0.0])
        wave[I] = wave[I] / wave_norm(wave[I])

def init_vorts_oblique_Clebsch(X, wavef, smoke1, smoke2):
    x_offset = 0.15
    y_offset = 0.22
    size = 0.13
    w = 0.0
    wave_init_epsilon(wavef, X)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.2 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5]) * domain_range, unit_x=ti.Vector([-0.7, 0.7, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, smokef=smoke1, color=ti.Vector([1, 0.4, 0.4]), num_samples=500)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.2 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5]) * domain_range, unit_x=ti.Vector([0.7, 0.7, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.02, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5]) * domain_range, unit_x=ti.Vector([-0.7, 0.7, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, wavef=wavef, smokef=smoke1, color=ti.Vector([1, 0.4, 0.4]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.02, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5]) * domain_range, unit_x=ti.Vector([0.7, 0.7, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0, 1, 0.6]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)

@ti.kernel
def set_smoke_by_wave2(w: ti.template(), max_w: ti.template(), smoke: ti.template()):
    for I in ti.grouped(smoke):
        if w[I].norm() > smoke_filter:
            ti.atomic_max(max_w[None], w[I].norm())
    for I in ti.grouped(smoke):
        if w[I].norm() > smoke_filter:
            smoke[I][3] = (max_w[None] - w[I].norm() + 0.1) / (max_w[None] - smoke_filter + 0.1)
            smoke[I].xyz = ti.Vector([1, 0.4, 0.4])
        else:
            smoke[I] = ti.Vector([0.0, 0.0, 0.0, 0.0])

@ti.kernel
def set_particle_smoke_by_wave(w: ti.template(), max_w: ti.template(), tem_num: ti.template(), grid_delta: ti.template(), new_actual_num: ti.template(), new_particles_smoke_pos: ti.template(), new_particles_smoke_type: ti.template(), new_smoke_particle_num: int, dx: float):
    tem_num[None] = 0
    max_w[None] = -1
    for I in ti.grouped(w):
        if w[I].norm() > smoke_filter * 0.5:
            tem_num[None] += 1
            ti.atomic_max(max_w[None], w[I].norm())
    grid_delta[None] = int(new_smoke_particle_num / tem_num[None])
    new_actual_num[None] = 0
    for I in ti.grouped(w):
        if w[I].norm() > smoke_filter * 0.5:
            real_num = int((max_w[None] - w[I].norm() + 0.01) / (max_w[None] - smoke_filter + 0.01) * grid_delta[None])
            if scene == 'trefoil':
                real_num = int((w[I].norm() / max_w[None]) ** 0.5 * grid_delta[None])
            begin_ind = ti.atomic_add(new_actual_num[None], real_num)
            for i in range(real_num):
                ind = begin_ind + i
                new_particles_smoke_pos[ind] = (I + ti.Vector([ti.random(), ti.random(), ti.random()])) * dx
                new_particles_smoke_type[ind] = 1

@ti.kernel
def delete_particle_smoke_by_wave(w: ti.template(), new_actual_num: ti.template(), new_particles_smoke_pos: ti.template(), new_particles_smoke_type: ti.template(), new_new_actual_num: ti.template(), new_new_particles_smoke_pos: ti.template(), new_new_particles_smoke_type: ti.template(), dx: float):
    new_new_actual_num[None] = 0
    for I in new_particles_smoke_pos:
        if I < new_actual_num[None]:
            w0 = interp_2_vector(w, new_particles_smoke_pos[I], dx)
            if w0.norm() > smoke_filter:
                ind = ti.atomic_add(new_new_actual_num[None], 1)
                new_new_particles_smoke_pos[ind] = new_particles_smoke_pos[I]
                new_new_particles_smoke_type[ind] = new_particles_smoke_type[I]
    new_actual_num[None] = new_new_actual_num[None]
    for I in new_particles_smoke_pos:
        if I < new_actual_num[None]:
            new_particles_smoke_pos[I] = new_new_particles_smoke_pos[I]
            new_particles_smoke_type[I] = new_new_particles_smoke_type[I]

def init_vorts_leapfrog_Clebsch(X, wave, smoke1, smoke2):
    radius = 0.21
    x_gap = 0.625 * radius * dist_coef
    x_start = 0.16
    delta = 0.08 * radius * delta_dist_coef
    w = radius * 0.1
    wave_init_epsilon(wave, X)
    add_vortex_ring_smoke_only(w=w, rad=radius * domain_range, delta=delta * domain_range, c=ti.Vector([x_start, 0.5, 0.5]) * domain_range, unit_x=ti.Vector([0.0, 0.0, -1.0]), unit_y=ti.Vector([0.0, 1, 0.0]), pf=X, smokef=smoke1, color=ti.Vector([1.0, 0, 0]), num_samples=2000)
    add_vortex_ring_smoke_only(w=w, rad=radius * domain_range, delta=delta * domain_range, c=ti.Vector([x_start + x_gap, 0.5, 0.5]) * domain_range, unit_x=ti.Vector([0.0, 0.0, -1.0]), unit_y=ti.Vector([0.0, 1, 0.0]), pf=X, smokef=smoke2, color=ti.Vector([0, 0, 1.0]), num_samples=2000)
    add_vortex_ring_and_smoke_Clebsch2(w=w, rad=radius * domain_range, delta=delta * domain_range, c=ti.Vector([x_start + x_gap, 0.5, 0.5]) * domain_range, unit_x=ti.Vector([0.0, 0.0, -1.0]), unit_y=ti.Vector([0.0, 1, 0.0]), pf=X, wavef=wave, smokef=smoke1, color=ti.Vector([1.0, 0, 0]), num_samples=2000)
    add_vortex_ring_and_smoke_Clebsch2(w=w, rad=radius * domain_range, delta=delta * domain_range, c=ti.Vector([x_start, 0.5, 0.5]) * domain_range, unit_x=ti.Vector([0.0, 0.0, -1.0]), unit_y=ti.Vector([0.0, 1, 0.0]), pf=X, wavef=wave, smokef=smoke2, color=ti.Vector([0, 0, 1.0]), num_samples=2000)
    add_fields(smoke1, smoke2, smoke1, 1.0)

def init_vorts_eight_Clebsch(X, wavef, smoke1, smoke2):
    wave_init_epsilon(wavef, X)
    cos45 = ti.cos(math.pi / 4)
    tan_theta = ti.sqrt(2) / 2
    cot_theta = ti.sqrt(2)
    x_offset = 0.16 * 2
    y_offset = 0.16 * 2
    z_offset = 0.16 * 2 / cos45 * tan_theta
    size = 0.12
    w = 0
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, -cos45, cot_theta]).normalized(), pf=X, smokef=smoke1, color=ti.Vector([1.0, 0, 0]), num_samples=500)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, -cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([0.0, 0.0, 1]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([0.0, 0.0, 0.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([0.0, 1, 1]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([1, 0, 1.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, -cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([1.0, 1.0, 0.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, -cos45, cot_theta]).normalized(), pf=X, smokef=smoke2, color=ti.Vector([1.0, 1.0, 1.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, -cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke1, color=ti.Vector([1, 0.0, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=-ti.Vector([cos45, -cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([-cos45, cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 1]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 0.5 - z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=-ti.Vector([cos45, cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke1, color=ti.Vector([1, 0.0, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=-ti.Vector([-cos45, cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([cos45, -cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 1]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 0.5 + z_offset]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=-ti.Vector([-cos45, -cos45, cot_theta]).normalized(), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 0.0]), num_samples=500)

def init_vorts_new_trefoil_knot(X, wf):
    lamb = ti.Vector([1.2, 1.2, 3.0])
    c = ti.Vector([0.5, 0.5, 0.5 * 0.5]) * domain_range
    add_vorts_new_trefoil_knot(X, wf, lamb, c)

def init_vorts_two_link_knot(X, wf):
    lamb = ti.Vector([1.2, 1.2, 3.0])
    c = ti.Vector([0.5 / 2, 0.5, 0.5 * 0.5 / 2]) * domain_range
    add_vorts_two_link_knot(X, wf, lamb, c)

def init_vorts_three_link_knot(X, wf):
    lamb = ti.Vector([1.2, 1.2, 0.8])
    c = ti.Vector([0.5, 0.5, 0.5 * 0.75]) * domain_range
    add_vorts_three_link_knot(X, wf, lamb, c)

@ti.kernel
def add_vorts_new_trefoil_knot(X: ti.template(), wavef: ti.template(), lamb: ti.types.vector(3, float), c: ti.types.vector(3, float)):
    for I in ti.grouped(X):
        pos = X[I]
        XYZ = (pos - c) * lamb
        R = XYZ.norm()
        fR = ti.exp(-R ** 8.0 / 9.0 ** 4)
        alpha = ti.Vector([XYZ[0], XYZ[1]]) * 2.0 * fR / (1 + R * R)
        beta = ti.Vector([2.0 * XYZ[2] * fR, 1 + R * R - 2 * fR]) / (1 + R * R)
        P = complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, alpha)))
        Q = complex_mul(alpha, complex_mul(alpha, alpha)) + complex_mul(beta, beta)
        (wavef[I][0], wavef[I][1]) = (P[0], P[1])
        (wavef[I][2], wavef[I][3]) = (Q[0], Q[1])
        wavef[I] = wavef[I] / wave_norm(wavef[I])

@ti.kernel
def add_vorts_two_link_knot(X: ti.template(), wavef: ti.template(), lamb: ti.types.vector(3, float), c: ti.types.vector(3, float)):
    for I in ti.grouped(X):
        pos = X[I]
        XYZ = (pos - c) * lamb
        R = XYZ.norm()
        fR = ti.exp(-R ** 8.0 / 9.0 ** 4)
        alpha = ti.Vector([XYZ[0], XYZ[1]]) * 2.0 * fR / (1 + R * R)
        beta = ti.Vector([2.0 * XYZ[2] * fR, 1 + R * R - 2 * fR]) / (1 + R * R)
        P = complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, alpha)))
        Q = complex_mul(alpha, alpha) - complex_mul(beta, beta)
        (wavef[I][0], wavef[I][1]) = (P[0], P[1])
        (wavef[I][2], wavef[I][3]) = (Q[0], Q[1])
        wavef[I] = wavef[I] / wave_norm(wavef[I])

@ti.kernel
def add_vorts_three_link_knot(X: ti.template(), wavef: ti.template(), lamb: ti.types.vector(3, float), c: ti.types.vector(3, float)):
    for I in ti.grouped(X):
        pos = X[I]
        XYZ = (pos - c) * lamb
        R = XYZ.norm()
        fR = ti.exp(-R ** 8.0 / 9.0 ** 4)
        alpha = ti.Vector([XYZ[0], XYZ[1]]) * 2.0 * fR / (1 + R * R)
        beta = ti.Vector([2.0 * XYZ[2] * fR, 1 + R * R - 2 * fR]) / (1 + R * R)
        P = complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, alpha)))))
        Q = complex_mul(alpha, complex_mul(alpha, complex_mul(alpha, alpha))) - complex_mul(beta, complex_mul(beta, complex_mul(beta, beta)))
        (wavef[I][0], wavef[I][1]) = (P[0], P[1])
        (wavef[I][2], wavef[I][3]) = (Q[0], Q[1])
        wavef[I] = wavef[I] / wave_norm(wavef[I])

@ti.kernel
def init_moving_paddle_smoke(X: ti.template(), smoke1: ti.template()):
    for (i, j, k) in X:
        pos = X[i, j, k]
        pos2D = ti.Vector([pos[0], pos[2]])
        num = 6
        delta = domain_range / num
        r = delta / 2 * 0.5
        for ii in range(1, num * 2 - 2):
            for jj in range(1, num - 1):
                c = ti.Vector([ii + 0.5, jj + 0.5]) * delta
                if (pos2D - c).norm() < r:
                    if (ii + jj) % 4 == 0:
                        smoke1[i, j, k] = color = ti.Vector([1.0, 0, 0, 1.0])
                    elif (ii + jj) % 4 == 1:
                        smoke1[i, j, k] = color = ti.Vector([0.0, 1.0, 0, 1.0])
                    elif (ii + jj) % 4 == 2:
                        smoke1[i, j, k] = color = ti.Vector([0.0, 0, 1.0, 1.0])
                    elif (ii + jj) % 4 == 3:
                        smoke1[i, j, k] = color = ti.Vector([0.0, 0, 0, 1.0])

def init_vorts_four_Clebsch(X, wavef, smoke1, smoke2):
    wave_init_epsilon(wavef, X)
    x_offset = 0.16
    y_offset = 0.16
    size = 0.15
    cos45 = ti.cos(math.pi / 4)
    w = 0
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 1]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, smokef=smoke1, color=ti.Vector([1.0, 0, 0]), num_samples=500)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 1]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 1]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, smokef=smoke2, color=ti.Vector([0.0, 0.0, 1]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    smoke2.fill(0.0)
    add_vortex_ring_smoke_only(w=w, rad=size * domain_range, delta=0.1 * delta_dist_coef, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 1]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, smokef=smoke2, color=ti.Vector([0.0, 0.0, 0.0]), num_samples=500)
    add_fields(smoke1, smoke2, smoke1, 1.0)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 - y_offset, 1]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, wavef=wavef, smokef=smoke1, color=ti.Vector([1, 0.0, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 - y_offset, 1]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0, 1, 0.0]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 - x_offset, 0.5 + y_offset, 1]) * domain_range, unit_x=ti.Vector([cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, 1.0]), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 1]), num_samples=500)
    add_vortex_ring_and_smoke_Clebsch2(w=-0.02, rad=size * domain_range, delta=0.024, c=ti.Vector([0.5 + x_offset, 0.5 + y_offset, 1]) * domain_range, unit_x=ti.Vector([-cos45, cos45, 0.0]).normalized(), unit_y=ti.Vector([0.0, 0.0, -1.0]), pf=X, wavef=wavef, smokef=smoke2, color=ti.Vector([0.0, 0.0, 0.0]), num_samples=500)

@ti.kernel
def init_particles_pos_uniform(particles_pos: ti.template(), X: ti.template(), res_x: int, res_y: int, particles_per_cell: int, dx: float, particles_per_cell_axis: int, dist_between_neighbor: float):
    particles_x_num = particles_per_cell_axis * res_x
    particles_y_num = particles_per_cell_axis * res_y
    for i in particles_pos:
        id_x = i % particles_x_num
        id_yz = i // particles_x_num
        id_y = id_yz % particles_y_num
        id_z = id_yz // particles_y_num
        particles_pos[i] = (ti.Vector([id_x, id_y, id_z]) + 0.5) * dist_between_neighbor

@ti.kernel
def init_particles_pos_uniform_smoke(particles_pos: ti.template(), X: ti.template(), res_x: int, res_y: int, res_z: int, particles_per_cell: int, dx: float, particles_per_cell_axis: int, dist_between_neighbor: float):
    particles_x_num = particles_per_cell_axis * res_x
    particles_y_num = particles_per_cell_axis * res_y
    for i in particles_pos:
        id_x = i % particles_x_num
        id_yz = i // particles_x_num
        id_y = id_yz % particles_y_num
        id_z = id_yz // particles_y_num
        offset = ti.Vector([0.0, 0.0, 0.0])
        if scene == 'bunny' or scene == 'paddle':
            offset = -ti.Vector([domain_range * tem_ratio, res_y / 2 * dx, res_z / 2 * dx]) + ti.Vector([0.0, 0.5, 0.5]) * domain_range
            particles_pos[i] = (ti.Vector([id_x, id_y, id_z]) + 0.5) * dist_between_neighbor + offset
        elif scene == 'multi_obstacles' or scene == 'kh':
            offset = -ti.Vector([domain_range * tem_ratio, 0, 0])
            particles_pos[i] = (ti.Vector([id_x, id_y, id_z]) + 0.5) * dist_between_neighbor + offset

@ti.kernel
def init_particles_imp(particles_init_imp: ti.template(), particles_pos: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), C_x: ti.template(), C_y: ti.template(), C_z: ti.template(), dx: float):
    for i in particles_init_imp:
        (particles_init_imp[i], _, new_C_x, new_C_y, new_C_z) = interp_u_MAC_grad_imp(u_x, u_y, u_z, particles_pos[i], dx)

@ti.kernel
def init_particles_imp_grad_m(particles_imp: ti.template(), particles_pos: ti.template(), u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), C_x: ti.template(), C_y: ti.template(), C_z: ti.template(), dx: float):
    for i in particles_imp:
        (particles_imp[i], _, new_C_x, new_C_y, new_C_z) = interp_u_MAC_grad_imp(u_x, u_y, u_z, particles_pos[i], dx)
        C_x[i] = new_C_x
        C_y[i] = new_C_y
        C_z[i] = new_C_z

@ti.kernel
def init_particles_smoke(particles_smoke: ti.template(), particles_grad_smoke: ti.template(), particles_pos: ti.template(), smoke: ti.template(), dx: float):
    for i in particles_smoke:
        (particles_smoke[i], particles_grad_smoke[i]) = interp_u_MAC_smoke(smoke, particles_pos[i], dx)

@ti.kernel
def init_particles_smoke_grad(particles_grad_smoke: ti.template(), particles_pos: ti.template(), smoke: ti.template(), dx: float):
    for i in particles_grad_smoke:
        (_, particles_grad_smoke[i]) = interp_u_MAC_smoke(smoke, particles_pos[i], dx)

@ti.kernel
def init_moving_paddle_smoke_particles(pos: ti.template(), ptype: ti.template(), particle_num: int):
    for I in pos:
        num = 6
        delta = domain_range / num
        r = delta / 2 * 0.5
        x_size = num * 2 - 3
        y_size = num - 2
        total_size = x_size * y_size
        total_delta = int(particle_num / total_size) + 1
        c_ind = int(I / total_delta)
        y_ind = int(c_ind % y_size) + 1
        x_ind = int(c_ind / y_size) + 1
        c = ti.Vector([x_ind + 0.5, y_ind + 0.5]) * delta
        res = ti.Vector([0.0, 0.0])
        while True:
            vec = ti.Vector([ti.random(), ti.random()])
            if (vec - ti.Vector([0.5, 0.5])).norm() < 0.5:
                res = vec
                break
        res = (res - 0.5) * 2 * r
        pos[I] = ti.Vector([res[0] + c[0], ti.random() * domain_range, res[1] + c[1]])
        ptype[I] = (x_ind + y_ind) % 4
