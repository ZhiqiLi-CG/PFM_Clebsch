# Oblique Ring Collision, 128x128x128
# Paper: Fig. 9

scene = 'oblique'
solver = 'clebsch_pfm'
device_memory_GB = 20

dim = 3
source_velocity1 = 6.0
source_velocity2 = 4.0
use_midpoint_vel = True
use_APIC = True
use_APIC_smoke = True
save_particle_pos_numpy = True
save_frame_each_step = False
reinit_particle_pos = False
h = 0.5
epsilon_init = 0.01
dist_coef = 0.75
CFL = 0.5
visualize_dt = 0.025
reinit_every = 12
reinit_every_grad_m = 4
delta_dist_coef = 1.2
smoke_filter = 0.01
reinit_every_smoke = 120
reinit_every_grad_smoke = 10
domain_range = 12.5
small_dx_ratio = 0.05
res_x = 128
res_y = 128
res_z = 128
ckpt_every = 1
total_frames = 800
use_total_steps = False
total_steps = 1
particles_per_cell = 8
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 1.6
