"""VTK output of particle sets."""
import taichi as ti
import numpy as np
from pyevtk.vtk import VtkFile, VtkRectilinearGrid, VtkUnstructuredGrid, VtkVertex
import os

def split_array(data, dim):
    if dim == 3:
        (x, y, z) = (np.copy(data[:, 0]), np.copy(data[:, 1]), np.copy(data[:, 2]))
        return (x, y, z)
    elif dim == 2:
        (x, y) = (np.copy(data[:, 0]), np.copy(data[:, 1]))
        return (x, y)

def write_to_vtk(pos, scalar_data, vector_data, file_path, dim):
    w = VtkFile(file_path, VtkUnstructuredGrid)
    npoints = pos.shape[0]
    w.openGrid()
    w.openPiece(ncells=npoints, npoints=npoints)
    w.openElement('Points')
    if dim == 2:
        (x, y) = split_array(pos, dim)
        z = np.zeros_like(x, dtype=x.dtype)
    elif dim == 3:
        (x, y, z) = split_array(pos, dim)
    w.addData('points', (x, y, z))
    w.closeElement('Points')
    w.openElement('Cells')
    offsets = np.arange(start=1, stop=npoints + 1, dtype='int32')
    connectivity = np.arange(npoints, dtype='int32')
    cell_types = np.empty(npoints, dtype='uint8')
    cell_types[:] = VtkVertex.tid
    w.addData('connectivity', connectivity)
    w.addData('offsets', offsets)
    w.addData('types', cell_types)
    w.closeElement('Cells')
    scalar_keys = sorted(list(scalar_data.keys()))
    vector_keys = sorted(list(vector_data.keys()))
    if len(scalar_keys) > 0 and len(vector_keys) > 0:
        w.openData('Point', scalars=scalar_keys[0], vectors=vector_keys[0])
    elif len(scalar_keys) > 0:
        w.openData('Point', scalars=scalar_keys[0])
    elif len(vector_keys) > 0:
        w.openData('Point', vectors=vector_keys[0])
    else:
        w.openData('Point', scalars='scalar')
    for key in scalar_keys:
        data = scalar_data[key]
        w.addData(key, data)
    for key in vector_keys:
        data = vector_data[key]
        if dim == 2:
            (vx, vy) = split_array(data, dim)
            vz = np.zeros_like(vx, dtype=vx.dtype)
        elif dim == 3:
            (vx, vy, vz) = split_array(data, dim)
        w.addData(key, (vx, vy, vz))
    w.closeData('Point')
    w.closePiece()
    w.closeGrid()
    w.appendData((x, y, z))
    w.appendData(connectivity).appendData(offsets).appendData(cell_types)
    for key in scalar_keys:
        data = scalar_data[key]
        w.appendData(data)
    for key in vector_keys:
        data = vector_data[key]
        if dim == 2:
            (vx, vy) = split_array(data, dim)
            vz = np.zeros_like(vx, dtype=vx.dtype)
        elif dim == 3:
            (vx, vy, vz) = split_array(data, dim)
        w.appendData((vx, vy, vz))
    w.save()
if __name__ == '__main__':
    x = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6.0]])
    v = np.array([[2.0, 1.0, 3], [2, 0.9, 4], [0.1, 0.5, 0.9], [4, 5, 6.0]])
    write_to_vtk(pos=x, scalar_data={}, vector_data={'velocity': v}, file_path='.\\test.vtu', dim=3)
