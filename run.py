"""Run one example of "Clebsch Gauge Fluid on Particle Flow Maps".

    python run.py --list
    python run.py leapfrog_64                 # full run, output in logs/leapfrog_64
    python run.py leapfrog_64 --frames 20     # stop after 20 output frames
"""
import argparse
import importlib
import os
import runpy

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(ROOT, 'configs')


def main():
    names = sorted(f[:-3] for f in os.listdir(CONFIGS) if f.endswith('.py'))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('example', nargs='?', help='name of a file in configs/ (without .py)')
    ap.add_argument('--list', action='store_true', help='list the examples and exit')
    ap.add_argument('--frames', type=int, help='number of output frames (default: total_frames of the config)')
    ap.add_argument('--out', help='output directory (default: logs/<example>)')
    ap.add_argument('--mem-gb', type=float, help='GPU memory pre-allocated by Taichi (default: device_memory_GB of the config)')
    ap.add_argument('--seed', type=int, help='seed of the Python and NumPy random number generators')
    ap.add_argument('--save-state', action='store_true', help='save the final velocity, wave function and smoke to <out>/final_state.npz')
    args = ap.parse_args()
    if args.list or args.example is None:
        for n in names:
            print(f'{n:28s}', open(os.path.join(CONFIGS, n + '.py')).readline()[2:].strip())
        return
    if args.example not in names:
        ap.error(f'unknown example {args.example!r}; see --list')

    if args.seed is not None:
        import random
        import numpy
        random.seed(args.seed)
        numpy.random.seed(args.seed)

    config = os.path.join(CONFIGS, args.example + '.py')
    out = os.path.abspath(args.out or os.path.join('logs', args.example))
    os.environ['PFM_CLEBSCH_CONFIG'] = config
    os.environ['PFM_CLEBSCH_OUT'] = out
    if args.frames is not None:
        os.environ['PFM_CLEBSCH_FRAMES'] = str(args.frames)
    if args.mem_gb is not None:
        os.environ['PFM_CLEBSCH_MEM_GB'] = str(args.mem_gb)

    # the solver module allocates its fields at import, with the parameters selected above
    solver = importlib.import_module('pfm_clebsch.' + runpy.run_path(config)['solver'])
    solver.main()
    if args.save_state:
        import numpy as np
        state = {k: getattr(solver, k).to_numpy() for k in ('u_x', 'u_y', 'u_z', 'wave_grid', 'smoke') if hasattr(solver, k)}
        np.savez(os.path.join(out, 'final_state.npz'), **state)


if __name__ == '__main__':
    main()
