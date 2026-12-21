"""Complex / wave-function helpers."""
import taichi as ti
from .params import *
from .taichi_utils import *
eps = 1e-06
data_type = ti.f32

@ti.func
def vel2Psi(v, pos):
    psi = ti.Vector([1.0, 0.0, 0.1, 0.0])
    psi = psi / wave_norm(psi)
    phase = ti.math.dot(v, pos)
    return wave_mul_complex(psi, phase2complex(phase))

@ti.func
def vel2Psi3(psi0, v, pos):
    psi = psi0 * 1.0
    phase = ti.math.dot(v, pos)
    return wave_mul_complex(psi, phase2complex(phase))

@ti.func
def wave_project(w, phi):
    return complex2wave(complex_mul(phase2complex(-phi), w[0:2]), complex_mul(phase2complex(-phi), w[2:4]))

@ti.func
def complex2wave(com1, com2):
    res = ti.Vector([0.0, 0.0, 0.0, 0.0])
    (res[0], res[1]) = (com1[0], com1[1])
    (res[2], res[3]) = (com2[0], com2[1])
    return res

@ti.func
def phase2complex(phase):
    return ti.Vector([ti.cos(phase / h), ti.sin(phase / h)])

@ti.func
def wave_norm(w):
    return ti.sqrt(wave_mul_R(w, w))

@ti.func
def arg(z):
    return ti.atan2(z[1], z[0])

@ti.func
def wave2vel(dw, w, h):
    ww = mul_i(w)
    return h * wave_mul_R(dw, ww)

@ti.func
def mul_i(w):
    return ti.Vector([-w[1], w[0], -w[3], w[2]])

@ti.func
def wave_mul_R(w1, w2):
    z = wave_mul(w1, w2)
    return z[0]

@ti.func
def wave_mul(w1, w2):
    return complex_mul(complex_conjugate(w1[0:2]), w2[0:2]) + complex_mul(complex_conjugate(w1[2:4]), w2[2:4])

@ti.func
def wave_mul_complex(w1, c):
    return complex2wave(complex_mul(w1[0:2], c), complex_mul(w1[2:4], c))

@ti.func
def complex_mul(z1, z2):
    return ti.Vector([z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0]])

@ti.func
def comp(r, theta):
    return r * ti.Vector([ti.cos(theta), ti.sin(theta)])

@ti.func
def complex_conjugate(z):
    return ti.Vector([z[0], -z[1]])

@ti.func
def interp_2_vector(vf, p, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5):
    (u_dim, v_dim, w_dim) = vf.shape
    (u, v, w) = p / dx
    u = u - BL_x
    v = v - BL_y
    w = w - BL_z
    s = ti.max(1.0, ti.min(u, u_dim - 2 - eps))
    t = ti.max(1.0, ti.min(v, v_dim - 2 - eps))
    l = ti.max(1.0, ti.min(w, w_dim - 2 - eps))
    (iu, iv, iw) = (ti.floor(s), ti.floor(t), ti.floor(l))
    partial_x = 0.0
    partial_y = 0.0
    partial_z = 0.0
    interped = ti.Vector([0.0, 0.0, 0.0])
    for i in range(-1, 3):
        for j in range(-1, 3):
            for k in range(-1, 3):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                z_p_z_i = l - (iw + k)
                value = sample(vf, iu + i, iv + j, iw + k)
                interped += value * N_2(x_p_x_i) * N_2(y_p_y_i) * N_2(z_p_z_i)
    return interped

@ti.func
def interp_2_wave(vf, p, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5):
    (u_dim, v_dim, w_dim) = vf.shape
    (u, v, w) = p / dx
    u = u - BL_x
    v = v - BL_y
    w = w - BL_z
    s = ti.max(1.0, ti.min(u, u_dim - 2 - eps))
    t = ti.max(1.0, ti.min(v, v_dim - 2 - eps))
    l = ti.max(1.0, ti.min(w, w_dim - 2 - eps))
    (iu, iv, iw) = (ti.floor(s), ti.floor(t), ti.floor(l))
    partial_x = 0.0
    partial_y = 0.0
    partial_z = 0.0
    interped = ti.Vector([0.0, 0.0, 0.0, 0.0])
    for i in range(-1, 3):
        for j in range(-1, 3):
            for k in range(-1, 3):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                z_p_z_i = l - (iw + k)
                value = sample(vf, iu + i, iv + j, iw + k)
                interped += value * N_2(x_p_x_i) * N_2(y_p_y_i) * N_2(z_p_z_i)
    return interped

@ti.func
def interp_2_wave_grad(vf, p, dx, BL_x=0.5, BL_y=0.5, BL_z=0.5, axis=0):
    (u_dim, v_dim, w_dim) = vf.shape
    (u, v, w) = p / dx
    u = u - BL_x
    v = v - BL_y
    w = w - BL_z
    s = ti.max(1.0, ti.min(u, u_dim - 2 - eps))
    t = ti.max(1.0, ti.min(v, v_dim - 2 - eps))
    l = ti.max(1.0, ti.min(w, w_dim - 2 - eps))
    (iu, iv, iw) = (ti.floor(s), ti.floor(t), ti.floor(l))
    partial_x = 0.0
    partial_y = 0.0
    partial_z = 0.0
    interped_grad = ti.Vector([0.0, 0.0, 0.0, 0.0])
    interped = ti.Vector([0.0, 0.0, 0.0, 0.0])
    for i in range(-1, 3):
        for j in range(-1, 3):
            for k in range(-1, 3):
                x_p_x_i = s - (iu + i)
                y_p_y_i = t - (iv + j)
                z_p_z_i = l - (iw + k)
                value = sample(vf, iu + i, iv + j, iw + k)
                if axis == 0:
                    interped_grad += 1.0 / dx * (value * dN_2(x_p_x_i) * N_2(y_p_y_i) * N_2(z_p_z_i))
                elif axis == 1:
                    interped_grad += 1.0 / dx * (value * N_2(x_p_x_i) * dN_2(y_p_y_i) * N_2(z_p_z_i))
                elif axis == 2:
                    interped_grad += 1.0 / dx * (value * N_2(x_p_x_i) * N_2(y_p_y_i) * dN_2(z_p_z_i))
                interped += value * N_2(x_p_x_i) * N_2(y_p_y_i) * N_2(z_p_z_i)
    return (interped, interped_grad)
