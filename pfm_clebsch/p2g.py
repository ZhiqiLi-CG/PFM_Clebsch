"""Particle-to-grid transfer of the wave function and its gradient."""
from .params import *
from .taichi_utils import *
from .taichi_utils2 import *
from .mgpcg import *
from .init_conditions import *
from .io_utils import *
import shutil
import time

@ti.kernel
def P2G_wave2(wave: ti.template(), wave_grid: ti.template(), p2g_weight: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), dx: float):
    wave_grid.fill(0.0)
    p2g_weight.fill(0.0)
    for i in particles_pos:
        T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose
        wave_grad1 = T_transpose @ wave_grad1_init[i]
        wave_grad2 = T_transpose @ wave_grad2_init[i]
        wave_grad3 = T_transpose @ wave_grad3_init[i]
        wave_grad4 = T_transpose @ wave_grad4_init[i]
        pos = particles_pos[i] / dx
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight[face_id] += weight
                wave_grid[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight):
        if p2g_weight[I] > 0:
            wave_grid[I] /= p2g_weight[I]

@ti.kernel
def P2G_wave3_1(wave: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), wave_x1: ti.template(), wave_x2: ti.template(), wave_y1: ti.template(), wave_y2: ti.template(), wave_z1: ti.template(), wave_z2: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), p2g_weight_z: ti.template(), dx: float):
    wave_x1.fill(0.0)
    wave_y1.fill(0.0)
    wave_z1.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_pos:
        T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose
        wave_grad1 = T_transpose @ wave_grad1_init[i]
        wave_grad2 = T_transpose @ wave_grad2_init[i]
        wave_grad3 = T_transpose @ wave_grad3_init[i]
        wave_grad4 = T_transpose @ wave_grad4_init[i]
        pos = particles_pos[i] / dx
        base_face_id = int(pos - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - small_dx_ratio * 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + small_dx_ratio * 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_x[face_id] += weight
                wave_x1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - small_dx_ratio * 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + small_dx_ratio * 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_y[face_id] += weight
                wave_y1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - small_dx_ratio * 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + small_dx_ratio * 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_z[face_id] += weight
                wave_z1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            wave_x1[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            wave_y1[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            wave_z1[I] /= p2g_weight_z[I]

@ti.kernel
def P2G_wave3_2(wave: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), wave_x1: ti.template(), wave_x2: ti.template(), wave_y1: ti.template(), wave_y2: ti.template(), wave_z1: ti.template(), wave_z2: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), p2g_weight_z: ti.template(), dx: float):
    wave_x2.fill(0.0)
    wave_y2.fill(0.0)
    wave_z2.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_pos:
        T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
        T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
        T_transpose = T_grad_m_transpose
        wave_grad1 = T_transpose @ wave_grad1_init[i]
        wave_grad2 = T_transpose @ wave_grad2_init[i]
        wave_grad3 = T_transpose @ wave_grad3_init[i]
        wave_grad4 = T_transpose @ wave_grad4_init[i]
        pos = particles_pos[i] / dx
        base_face_id = int(pos + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] + small_dx_ratio * 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] - small_dx_ratio * 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_x[face_id] += weight
                wave_x2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] + small_dx_ratio * 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - small_dx_ratio * 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_y[face_id] += weight
                wave_y2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
        base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 2))
        for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
            face_id = base_face_id + offset
            if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] + small_dx_ratio * 0.5)
                dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] - small_dx_ratio * 0.5 - pos[2]]) * dx
                delta1 = wave_grad1.dot(dpos)
                delta2 = wave_grad2.dot(dpos)
                delta3 = wave_grad3.dot(dpos)
                delta4 = wave_grad4.dot(dpos)
                p2g_weight_z[face_id] += weight
                wave_z2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            wave_x2[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            wave_y2[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            wave_z2[I] /= p2g_weight_z[I]

@ti.kernel
def P2G_wave2_with_active(wave: ti.template(), wave_grid: ti.template(), p2g_weight: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), dx: float, particle_active: ti.template()):
    wave_grid.fill(0.0)
    p2g_weight.fill(0.0)
    for i in particles_pos:
        if particle_active[i] == 1:
            T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
            T_transpose = T_grad_m_transpose
            wave_grad1 = T_transpose @ wave_grad1_init[i]
            wave_grad2 = T_transpose @ wave_grad2_init[i]
            wave_grad3 = T_transpose @ wave_grad3_init[i]
            wave_grad4 = T_transpose @ wave_grad4_init[i]
            pos = particles_pos[i] / dx
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight[face_id] += weight
                    wave_grid[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight):
        if p2g_weight[I] > 0:
            wave_grid[I] /= p2g_weight[I]

@ti.kernel
def P2G_wave3_1_with_active(wave: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), wave_x1: ti.template(), wave_x2: ti.template(), wave_y1: ti.template(), wave_y2: ti.template(), wave_z1: ti.template(), wave_z2: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), p2g_weight_z: ti.template(), dx: float, particle_active: ti.template()):
    wave_x1.fill(0.0)
    wave_y1.fill(0.0)
    wave_z1.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_pos:
        if particle_active[i] == 1:
            T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
            T_transpose = T_grad_m_transpose
            wave_grad1 = T_transpose @ wave_grad1_init[i]
            wave_grad2 = T_transpose @ wave_grad2_init[i]
            wave_grad3 = T_transpose @ wave_grad3_init[i]
            wave_grad4 = T_transpose @ wave_grad4_init[i]
            pos = particles_pos[i] / dx
            base_face_id = int(pos - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] - small_dx_ratio * 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    dpos = ti.Vector([face_id[0] + small_dx_ratio * 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_x[face_id] += weight
                    wave_x1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - small_dx_ratio * 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + small_dx_ratio * 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_y[face_id] += weight
                    wave_y1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - small_dx_ratio * 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - small_dx_ratio * 0.5)
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + small_dx_ratio * 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_z[face_id] += weight
                    wave_z1[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            wave_x1[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            wave_y1[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            wave_z1[I] /= p2g_weight_z[I]

@ti.kernel
def P2G_wave3_2_with_active(wave: ti.template(), particles_pos: ti.template(), T_x_grad_m: ti.template(), T_y_grad_m: ti.template(), T_z_grad_m: ti.template(), T_x_init: ti.template(), T_y_init: ti.template(), T_z_init: ti.template(), wave_grad1_init: ti.template(), wave_grad2_init: ti.template(), wave_grad3_init: ti.template(), wave_grad4_init: ti.template(), wave_x1: ti.template(), wave_x2: ti.template(), wave_y1: ti.template(), wave_y2: ti.template(), wave_z1: ti.template(), wave_z2: ti.template(), p2g_weight_x: ti.template(), p2g_weight_y: ti.template(), p2g_weight_z: ti.template(), dx: float, particle_active: ti.template()):
    wave_x2.fill(0.0)
    wave_y2.fill(0.0)
    wave_z2.fill(0.0)
    p2g_weight_x.fill(0.0)
    p2g_weight_y.fill(0.0)
    p2g_weight_z.fill(0.0)
    for i in particles_pos:
        if particle_active[i] == 1:
            T_grad_m = ti.Matrix.rows([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_grad_m_transpose = ti.Matrix.cols([T_x_grad_m[i], T_y_grad_m[i], T_z_grad_m[i]])
            T_init = ti.Matrix.cols([T_x_init[i], T_y_init[i], T_z_init[i]])
            T_transpose = T_grad_m_transpose
            wave_grad1 = T_transpose @ wave_grad1_init[i]
            wave_grad2 = T_transpose @ wave_grad2_init[i]
            wave_grad3 = T_transpose @ wave_grad3_init[i]
            wave_grad4 = T_transpose @ wave_grad4_init[i]
            pos = particles_pos[i] / dx
            base_face_id = int(pos + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] <= res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] + small_dx_ratio * 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    dpos = ti.Vector([face_id[0] - small_dx_ratio * 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_x[face_id] += weight
                    wave_x2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 1) - 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] <= res_y and (0 <= face_id[2] < res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] + small_dx_ratio * 0.5) * N_2(pos[2] - face_id[2] - 0.5)
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] - small_dx_ratio * 0.5 - pos[1], face_id[2] + 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_y[face_id] += weight
                    wave_y2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
            base_face_id = int(pos - 0.5 * ti.Vector.unit(dim, 0) - 0.5 * ti.Vector.unit(dim, 1) + small_dx_ratio * 0.5 * ti.Vector.unit(dim, 2))
            for offset in ti.grouped(ti.ndrange(*((-1, 3),) * dim)):
                face_id = base_face_id + offset
                if 0 <= face_id[0] < res_x and 0 <= face_id[1] < res_y and (0 <= face_id[2] <= res_z):
                    weight = N_2(pos[0] - face_id[0] - 0.5) * N_2(pos[1] - face_id[1] - 0.5) * N_2(pos[2] - face_id[2] + small_dx_ratio * 0.5)
                    dpos = ti.Vector([face_id[0] + 0.5 - pos[0], face_id[1] + 0.5 - pos[1], face_id[2] - small_dx_ratio * 0.5 - pos[2]]) * dx
                    delta1 = wave_grad1.dot(dpos)
                    delta2 = wave_grad2.dot(dpos)
                    delta3 = wave_grad3.dot(dpos)
                    delta4 = wave_grad4.dot(dpos)
                    p2g_weight_z[face_id] += weight
                    wave_z2[face_id] += (wave[i] + ti.Vector([delta1, delta2, delta3, delta4])) * weight
    for I in ti.grouped(p2g_weight_x):
        if p2g_weight_x[I] > 0:
            wave_x2[I] /= p2g_weight_x[I]
    for I in ti.grouped(p2g_weight_y):
        if p2g_weight_y[I] > 0:
            wave_y2[I] /= p2g_weight_y[I]
    for I in ti.grouped(p2g_weight_z):
        if p2g_weight_z[I] > 0:
            wave_z2[I] /= p2g_weight_z[I]
