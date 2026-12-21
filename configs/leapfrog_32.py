# Leapfrogging Vortices, Clebsch PFM, 64x32x32
# Paper: Fig. 12 (1st row)

scene = 'leapfrog'
solver = 'clebsch_pfm'
device_memory_GB = 20

dim = 3
source_velocity1 = 6.0
source_velocity2 = 4.0
use_midpoint_vel = True
use_APIC = True
use_APIC_smoke = True
save_particle_pos_numpy = False
save_frame_each_step = False
reinit_particle_pos = True
h = 1.0
epsilon_init = 0.005
visualize_dt = 0.025
dist_coef = 1.0
CFL = 0.25
reinit_every = 48
reinit_every_grad_m = 16
delta_dist_coef = 1.5
smoke_filter = 0.001
reinit_every_smoke = 120
reinit_every_grad_smoke = 10
small_dx_ratio = 0.01
domain_range = 10
res_x = 64
res_y = 32
res_z = 32
ckpt_every = 1
total_frames = 1200
use_total_steps = False
total_steps = 1
particles_per_cell = 8
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 1.6
