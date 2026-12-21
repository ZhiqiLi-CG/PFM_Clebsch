"""Parameters of the selected example.

run.py sets PFM_CLEBSCH_CONFIG / PFM_CLEBSCH_OUT before the solver modules are imported; every name of the
config file becomes a module-level name here and is imported by the solver modules (Taichi kernels read
them as compile-time constants)."""
import os
import runpy
config_path = os.environ['PFM_CLEBSCH_CONFIG']
out_dir = os.environ['PFM_CLEBSCH_OUT']
globals().update({k: v for k, v in runpy.run_path(config_path).items() if not k.startswith('_')})
if os.environ.get('PFM_CLEBSCH_FRAMES'):
    total_frames = int(os.environ['PFM_CLEBSCH_FRAMES'])
if os.environ.get('PFM_CLEBSCH_MEM_GB'):
    device_memory_GB = float(os.environ['PFM_CLEBSCH_MEM_GB'])
