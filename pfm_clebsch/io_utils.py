"""Output of images and VTK files."""
import numpy as np
import imageio.v2 as imageio
import os
import shutil
import glob
import matplotlib.pyplot as plt
from vtk.util import numpy_support
import vtk
import taichi as ti
from .params import *
from .particle_vtk import write_to_vtk

def write_new_smoke_particles(pos, ptype, outdir, i, laden_particle_num):
    if laden_particle_num == 0:
        return
    write_to_vtk(pos.to_numpy()[:laden_particle_num, :], scalar_data={'type': ptype.to_numpy()[:laden_particle_num]}, vector_data={}, file_path=os.path.join(outdir, 'field_{:03d}'.format(i)), dim=3)

def remove_everything_in(folder):
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print('Failed to delete %s. Reason: %s' % (file_path, e))

def to_numpy(x):
    return x.detach().cpu().numpy()

def to8b(x):
    return (255 * np.clip(x, 0, 1)).astype(np.uint8)

def write_image(img_xy, outdir, i):
    img = np.flip(img_xy.transpose([1, 0, 2]), 0)
    img8b = to8b(img)
    save_filepath = os.path.join(outdir, '{:03d}.jpg'.format(i))
    imageio.imwrite(save_filepath, img8b)

def write_field(img, outdir, i, vmin=0, vmax=1):
    array = img[:, :, np.newaxis]
    scale_x = array.shape[0]
    scale_y = array.shape[1]
    array = np.transpose(array, (1, 0, 2))
    x_to_y = array.shape[1] / array.shape[0]
    y_size = 7
    fig = plt.figure(num=1, figsize=(x_to_y * y_size + 1, y_size), clear=True)
    ax = fig.add_subplot()
    ax.set_xlim([0, array.shape[1]])
    ax.set_ylim([0, array.shape[0]])
    cmap = 'jet'
    p = ax.imshow(array, alpha=0.4, cmap=cmap, vmin=vmin, vmax=vmax)
    fig.colorbar(p, fraction=0.046, pad=0.04)
    plt.text(0.87 * scale_x, 0.87 * scale_y, str(i), fontsize=20, color='red')
    fig.savefig(os.path.join(outdir, '{:03d}.jpg'.format(i)), dpi=512 // 8)

def write_w_and_smoke(w_numpy, smoke_numpy, outdir, i):
    data = w_numpy.squeeze()
    smoke_data = smoke_numpy.squeeze()
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(data.shape)
    imageData.SetOrigin(0, 0, 0)
    imageData.SetSpacing(1, 1, 1)
    vtkDataArray = numpy_support.numpy_to_vtk(data.ravel(order='F'), deep=True)
    vtkDataArray.SetName('vorticity')
    imageData.GetPointData().SetScalars(vtkDataArray)
    smokeDataArray = numpy_support.numpy_to_vtk(smoke_data.ravel(order='F'), deep=True)
    smokeDataArray.SetName('smoke')
    imageData.GetPointData().AddArray(smokeDataArray)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(os.path.join(outdir, 'field_{:03d}.vti'.format(i)))
    writer.SetInputData(imageData)
    writer.Write()

def write_w(w_numpy, smoke_numpy, outdir, i):
    data = w_numpy.squeeze()
    smoke_data = smoke_numpy.squeeze()
    imageData = vtk.vtkImageData()
    imageData.SetDimensions(data.shape)
    imageData.SetOrigin(0, 0, 0)
    imageData.SetSpacing(1, 1, 1)
    vtkDataArray = numpy_support.numpy_to_vtk(data.ravel(order='F'), deep=True)
    vtkDataArray.SetName('vorticity')
    imageData.GetPointData().SetScalars(vtkDataArray)
    writer = vtk.vtkXMLImageDataWriter()
    writer.SetFileName(os.path.join(outdir, 'field_{:03d}.vti'.format(i)))
    writer.SetInputData(imageData)
    writer.Write()
