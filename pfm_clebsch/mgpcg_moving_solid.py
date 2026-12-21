"""MGPCG Poisson solver with moving solid cells."""
import math
import time
from .taichi_utils import *
from .params import *
from .taichi_utils2 import *
from .init_conditions import *

@ti.data_oriented
class MGPCG:

    def __init__(self, boundary_types, boundary_mask, N, dim=2, base_level=3, real=float):
        self.use_multigrid = True
        self.N = N
        self.n_mg_levels = int(math.log2(min(N))) - base_level + 1
        self.pre_and_post_smoothing = 2
        self.bottom_smoothing = 50
        self.dim = dim
        self.real = real
        self.curvature = ti.field(float, shape=N)
        self.r = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]
        self.bm = [boundary_mask] + [ti.field(dtype=ti.f32) for _ in range(self.n_mg_levels - 1)]
        self.z = [ti.field(dtype=self.real) for _ in range(self.n_mg_levels)]
        self.x = ti.field(dtype=self.real)
        self.p = ti.field(dtype=self.real)
        self.Ap = ti.field(dtype=self.real)
        self.alpha = ti.field(dtype=self.real)
        self.beta = ti.field(dtype=self.real)
        self.sum = ti.field(dtype=self.real)
        self.r_mean = ti.field(dtype=self.real)
        self.num_entries = ti.field(shape=(), dtype=self.real)
        indices = ti.ijk if self.dim == 3 else ti.ij
        self.grid = ti.root.pointer(indices, [n // 4 for n in self.N]).dense(indices, 4).place(self.x, self.p, self.Ap)
        for l in range(self.n_mg_levels):
            self.grid = ti.root.pointer(indices, [n // (4 * 2 ** l) for n in self.N]).dense(indices, 4).place(self.r[l], self.z[l])
        for l in range(1, self.n_mg_levels):
            ti.root.dense(indices, [n // (4 * 2 ** l) for n in self.N]).dense(indices, 4).place(self.bm[l])
        ti.root.place(self.alpha, self.beta, self.sum, self.r_mean)
        self.boundary_types = boundary_types

    @ti.func
    def init_r(self, I, r_I):
        self.r[0][I] = r_I
        self.z[0][I] = 0
        self.Ap[I] = 0
        self.p[I] = 0
        self.x[I] = 0

    @ti.kernel
    def init(self, r: ti.template(), k: ti.template()):
        for I in ti.grouped(ti.ndrange(*self.N)):
            self.init_r(I, r[I] * k)

    @ti.kernel
    def get_result(self, x: ti.template()):
        for I in ti.grouped(ti.ndrange(*self.N)):
            x[I] = self.x[I]

    @ti.kernel
    def downsample_bm(self, bm_fine: ti.template(), bm_coarse: ti.template()):
        for I in ti.grouped(bm_coarse):
            I2 = I * 2
            all_solid = 1
            one_air = 0
            range_d = 2 * ti.Vector.one(ti.i32, self.dim)
            for J in ti.grouped(ti.ndrange(*range_d)):
                if bm_fine[I2 + J] <= 0:
                    all_solid = 0
            bm_coarse[I] = all_solid

    @ti.func
    def neighbor_sum(self, x, I, bm):
        dims = x.shape
        dx = domain_range / dims[1]
        ret = ti.cast(0.0, self.real)
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if I[i] < dims[i] - 1:
                if bm[I + offset] <= 0:
                    ret += x[I + offset]
            if I[i] > 0:
                if bm[I - offset] <= 0:
                    ret += x[I - offset]
        return ret

    @ti.func
    def num_fluid_neighbors(self, x, I, bm):
        dims = x.shape
        num = 0.0
        for i in ti.static(range(self.dim)):
            offset = ti.Vector.unit(self.dim, i)
            if not (I[i] <= 0 and self.boundary_types[i, 0] == 2):
                if I[i] <= 0:
                    num += 1.0
                elif bm[I - offset] <= 0:
                    num += 1.0
            if not (I[i] >= dims[i] - 1 and self.boundary_types[i, 1] == 2):
                if I[i] >= dims[i] - 1:
                    num += 1.0
                elif bm[I + offset] <= 0:
                    num += 1.0
        return num

    @ti.kernel
    def compute_Ap(self):
        for I in ti.grouped(self.Ap):
            if self.bm[0][I] <= 0:
                multiplier = self.num_fluid_neighbors(self.p, I, self.bm[0])
                self.Ap[I] = multiplier * self.p[I] - self.neighbor_sum(self.p, I, self.bm[0])

    @ti.kernel
    def get_Ap(self, p: ti.template(), Ap: ti.template()):
        for I in ti.grouped(Ap):
            if self.bm[0][I] <= 0:
                multiplier = self.num_fluid_neighbors(p, I, self.bm[0])
                Ap[I] = multiplier * p[I] - self.neighbor_sum(p, I, self.bm[0])

    @ti.kernel
    def reduce(self, p: ti.template(), q: ti.template()):
        self.sum[None] = 0
        for I in ti.grouped(p):
            if self.bm[0][I] <= 0:
                self.sum[None] += p[I] * q[I]

    @ti.kernel
    def update_x(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.x[I] += self.alpha[None] * self.p[I]

    @ti.kernel
    def update_r(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.r[0][I] -= self.alpha[None] * self.Ap[I]

    @ti.kernel
    def update_p(self):
        for I in ti.grouped(self.p):
            if self.bm[0][I] <= 0:
                self.p[I] = self.z[0][I] + self.beta[None] * self.p[I]

    @ti.kernel
    def restrict(self, l: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0:
                multiplier = self.num_fluid_neighbors(self.z[l], I, self.bm[l])
                res = self.r[l][I] - (multiplier * self.z[l][I] - self.neighbor_sum(self.z[l], I, self.bm[l]))
                self.r[l + 1][I // 2] += res * 1.0 / (self.dim - 1.0)

    @ti.kernel
    def prolongate(self, l: ti.template()):
        for I in ti.grouped(self.z[l]):
            self.z[l][I] += self.z[l + 1][I // 2]

    @ti.kernel
    def smooth(self, l: ti.template(), phase: ti.template()):
        for I in ti.grouped(self.r[l]):
            if self.bm[l][I] <= 0 and I.sum() & 1 == phase:
                multiplier = self.num_fluid_neighbors(self.z[l], I, self.bm[l])
                self.z[l][I] = (self.r[l][I] + self.neighbor_sum(self.z[l], I, self.bm[l])) / multiplier

    @ti.kernel
    def recenter(self, r: ti.template()):
        self.r_mean[None] = 0.0
        self.num_entries[None] = 0.0
        for I in ti.grouped(r):
            if self.bm[0][I] <= 0:
                self.r_mean[None] += r[I]
                self.num_entries[None] += 1.0
        self.r_mean[None] = self.r_mean[None] / self.num_entries[None]
        for I in ti.grouped(r):
            if self.bm[0][I] <= 0:
                r[I] -= self.r_mean[None]

    def apply_preconditioner(self):
        self.z[0].fill(0)
        for l in range(self.n_mg_levels - 1):
            for i in range(self.pre_and_post_smoothing):
                self.smooth(l, 0)
                self.smooth(l, 1)
            self.z[l + 1].fill(0)
            self.r[l + 1].fill(0)
            self.restrict(l)
        for i in range(self.bottom_smoothing):
            self.smooth(self.n_mg_levels - 1, 0)
            self.smooth(self.n_mg_levels - 1, 1)
        for l in reversed(range(self.n_mg_levels - 1)):
            self.prolongate(l)
            for i in range(self.pre_and_post_smoothing):
                self.smooth(l, 1)
                self.smooth(l, 0)

    def solve(self, max_iters=-1, eps=1e-12, tol=1e-12, verbose=False):
        for l in range(1, self.n_mg_levels):
            self.downsample_bm(self.bm[l - 1], self.bm[l])
        all_neumann = self.boundary_types.sum() == 2 * 2 * self.dim
        if all_neumann:
            self.recenter(self.r[0])
        if self.use_multigrid:
            self.apply_preconditioner()
        else:
            self.z[0].copy_from(self.r[0])
        self.update_p()
        self.reduce(self.z[0], self.r[0])
        old_zTr = self.sum[None]
        it = 0
        start_t = time.time()
        while max_iters == -1 or it < max_iters:
            self.compute_Ap()
            self.reduce(self.p, self.Ap)
            pAp = self.sum[None]
            self.alpha[None] = old_zTr / (pAp + eps)
            self.update_x()
            self.update_r()
            self.reduce(self.r[0], self.r[0])
            rTr = self.sum[None]
            if verbose:
                print(f'iter {it}, |residual|_2={math.sqrt(rTr)}')
            if rTr < tol:
                end_t = time.time()
                print('[MGPCG] Converged at iter: ', it, ' with final error: ', math.sqrt(rTr), ' using time: ', end_t - start_t)
                return
            if all_neumann:
                self.recenter(self.r[0])
            if self.use_multigrid:
                self.apply_preconditioner()
            else:
                self.z[0].copy_from(self.r[0])
            self.reduce(self.z[0], self.r[0])
            new_zTr = self.sum[None]
            self.beta[None] = new_zTr / (old_zTr + eps)
            self.update_p()
            old_zTr = new_zTr
            it += 1
        end_t = time.time()
        print('[MGPCG] Return without converging at iter: ', it, ' with final error: ', math.sqrt(rTr), ' using time: ', end_t - start_t)

class MGPCG_3_Moving_solid(MGPCG):

    def __init__(self, boundary_types, boundary_mask, boundary_vel, solid_model_mask, N, base_level=3, real=float):
        self.u_div = ti.field(float, shape=N)
        self.p = ti.field(float, shape=N)
        self.boundary_types = boundary_types
        self.boundary_mask = boundary_mask
        self.boundary_vel = boundary_vel
        self.solid_model_mask = solid_model_mask
        super().__init__(boundary_types, boundary_mask, N, dim=3, base_level=base_level, real=real)

    @ti.kernel
    def apply_bc(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        (u_dim, v_dim, w_dim) = u_x.shape
        for (i, j, k) in u_x:
            if i == 0 and self.boundary_types[0, 0] == 2:
                u_x[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([1.0, 0.0, 0.0]))
            if i == u_dim - 1 and self.boundary_types[0, 1] == 2:
                u_x[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([1.0, 0.0, 0.0]))
        (u_dim, v_dim, w_dim) = u_y.shape
        for (i, j, k) in u_y:
            if j == 0 and self.boundary_types[1, 0] == 2:
                u_y[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([0.0, 1.0, 0.0]))
            if j == v_dim - 1 and self.boundary_types[1, 1] == 2:
                u_y[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([0.0, 1.0, 0.0]))
        (u_dim, v_dim, w_dim) = u_z.shape
        for (i, j, k) in u_z:
            if k == 0 and self.boundary_types[2, 0] == 2:
                u_z[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([0.0, 0.0, 1.0]))
            if k == w_dim - 1 and self.boundary_types[2, 1] == 2:
                u_z[i, j, k] = ti.math.dot(set_background_velocity(), ti.Vector([0.0, 0.0, 1.0]))
        (u_dim, v_dim, w_dim) = self.boundary_mask.shape
        for (i, j, k) in self.boundary_mask:
            if self.boundary_mask[i, j, k] > 0:
                if self.boundary_mask[i, j, k] == 1:
                    u_x[i, j, k] = self.boundary_vel[i, j, k][0]
                    u_x[i + 1, j, k] = self.boundary_vel[i, j, k][0]
                    u_y[i, j, k] = self.boundary_vel[i, j, k][1]
                    u_y[i, j + 1, k] = self.boundary_vel[i, j, k][1]
                    u_z[i, j, k] = self.boundary_vel[i, j, k][2]
                    u_z[i, j, k + 1] = self.boundary_vel[i, j, k][2]
                elif self.boundary_mask[i, j, k] == 2:
                    dx = domain_range * 1 / v_dim
                    pos = ti.Vector([i + 0.5, j + 0.5, k + 0.5]) * dx
                    u_x[i, j, k] = ti.math.dot(set_source_velocity(pos), ti.Vector([1.0, 0.0, 0.0]))
                    u_x[i + 1, j, k] = ti.math.dot(set_source_velocity(pos), ti.Vector([1.0, 0.0, 0.0]))
                    u_y[i, j, k] = ti.math.dot(set_source_velocity(pos), ti.Vector([0.0, 1.0, 0.0]))
                    u_y[i, j + 1, k] = ti.math.dot(set_source_velocity(pos), ti.Vector([0.0, 1.0, 0.0]))
                    u_z[i, j, k] = ti.math.dot(set_source_velocity(pos), ti.Vector([0.0, 0.0, 1.0]))
                    u_z[i, j, k + 1] = ti.math.dot(set_source_velocity(pos), ti.Vector([0.0, 0.0, 1.0]))

    @ti.kernel
    def divergence(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        (u_dim, v_dim, w_dim) = self.u_div.shape
        dx = domain_range / v_dim
        for (i, j, k) in self.u_div:
            if self.boundary_mask[i, j, k] <= 0:
                vl = sample(u_x, i, j, k)
                vr = sample(u_x, i + 1, j, k)
                vb = sample(u_y, i, j, k)
                vt = sample(u_y, i, j + 1, k)
                va = sample(u_z, i, j, k)
                vc = sample(u_z, i, j, k + 1)
                self.u_div[i, j, k] = vr - vl + vt - vb + vc - va
            else:
                self.u_div[i, j, k] = 0.0

    @ti.kernel
    def subtract_grad_p(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template()):
        (u_dim, v_dim, w_dim) = self.p.shape
        dx = domain_range / v_dim
        for (i, j, k) in u_x:
            if i - 1 >= 0 and i < u_dim:
                pr = sample(self.p, i, j, k)
                pl = sample(self.p, i - 1, j, k)
                u_x[i, j, k] -= pr - pl
        for (i, j, k) in u_y:
            if j - 1 >= 0 and j < v_dim:
                pt = sample(self.p, i, j, k)
                pb = sample(self.p, i, j - 1, k)
                u_y[i, j, k] -= pt - pb
        for (i, j, k) in u_z:
            if k - 1 >= 0 and k < w_dim:
                pc = sample(self.p, i, j, k)
                pa = sample(self.p, i, j, k - 1)
                u_z[i, j, k] -= pc - pa

    @ti.kernel
    def subtract_grad_p_out_grad(self, u_x: ti.template(), u_y: ti.template(), u_z: ti.template(), grad_p_x: ti.template(), grad_p_y: ti.template(), grad_p_z: ti.template()):
        (u_dim, v_dim, w_dim) = self.p.shape
        dx = domain_range / v_dim
        for (i, j, k) in u_x:
            if i - 1 >= 0 and i < u_dim:
                pr = sample(self.p, i, j, k)
                pl = sample(self.p, i - 1, j, k)
                u_x[i, j, k] -= pr - pl
                grad_p_x[i, j, k] -= pr - pl
        for (i, j, k) in u_y:
            if j - 1 >= 0 and j < v_dim:
                pt = sample(self.p, i, j, k)
                pb = sample(self.p, i, j - 1, k)
                u_y[i, j, k] -= pt - pb
                grad_p_y[i, j, k] -= pt - pb
        for (i, j, k) in u_z:
            if k - 1 >= 0 and k < w_dim:
                pc = sample(self.p, i, j, k)
                pa = sample(self.p, i, j, k - 1)
                u_z[i, j, k] -= pc - pa
                grad_p_z[i, j, k] -= pc - pa

    def solve_pressure_MGPCG(self, verbose):
        self.init(self.u_div, -1)
        self.solve(max_iters=400, verbose=verbose, tol=1e-12)
        self.get_result(self.p)

    def Poisson(self, u_x, u_y, u_z, verbose=False):
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG(verbose=verbose)
        self.subtract_grad_p(u_x, u_y, u_z)
        self.apply_bc(u_x, u_y, u_z)

    def Poisson_out_p(self, u_x, u_y, u_z, p, dx, verbose=False):
        self.apply_bc(u_x, u_y, u_z)
        self.divergence(u_x, u_y, u_z)
        self.solve_pressure_MGPCG(verbose=verbose)
        copy_to(self.p, p)
        scale_field(p, dx, p)
        self.subtract_grad_p(u_x, u_y, u_z)
        self.apply_bc(u_x, u_y, u_z)
