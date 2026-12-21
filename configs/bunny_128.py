# Smoke Plume Passing the Bunny, 256x128x128
# Paper: Fig. 10

scene = 'bunny'
solver = 'clebsch_pfm_solid'
device_memory_GB = 16

dim = 3
source_velocity1 = 6.0
source_velocity2 = 4.0
use_midpoint_vel = True
use_APIC = True
use_APIC_smoke = True
save_particle_pos_numpy = False
save_frame_each_step = False
reinit_particle_pos = True
tem_ratio = 2
tem_ratio_y = 1
tem_ratio_z = 1
h = 1.0
fusion_ratio = 0.005
visualize_dt = 0.15
reinit_every = 24
reinit_every_grad_m = 8
CFL = 0.5
res_x = 256
res_y = 128
res_z = 128
reinit_every_smoke = 60
reinit_every_grad_smoke = 24
source_velocity = 4.0
background_velocity = 1.0
small_dx_ratio = 1.0
use_small_grid = False
use_free_surface_type_extrapolation = False
domain_range = 10
ckpt_every = 1
total_frames = 1200
use_total_steps = False
total_steps = 1
particles_per_cell = 8
total_particles_num_ratio = 1
cell_max_particle_num_ratio = 1.6
