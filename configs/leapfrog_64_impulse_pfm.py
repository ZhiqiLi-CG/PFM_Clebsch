# Leapfrogging Vortices, impulse-based PFM baseline, 128x64x64
# Paper: Fig. 12 (3rd row)

scene = 'leapfrog'
solver = 'impulse_pfm'
device_memory_GB = 22

dim = 3
source_velocity1 = 6.0
source_velocity2 = 4.0
use_midpoint_vel = True
use_APIC = True
use_APIC_smoke = True
save_particle_pos_numpy = False
save_frame_each_step = False
reinit_particle_pos = True
h = 0.25
epsilon_init = 0.01
visualize_dt = 0.1
dist_coef = 0.75
CFL = 0.5
reinit_every = 24
reinit_every_grad_m = 8
delta_dist_coef = 1.2
smoke_filter = 0.001
reinit_every_smoke = 120
reinit_every_grad_smoke = 10
small_dx_ratio = 0.01
domain_range = 10
res_x = 128
res_y = 64
res_z = 64
ckpt_every = 1
total_frames = 1200
use_total_steps = False
total_steps = 1
particles_per_cell = 8
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 1.6
