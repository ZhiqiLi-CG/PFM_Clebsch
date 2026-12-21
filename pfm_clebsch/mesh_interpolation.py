""""""
import taichi as ti
import numpy as np
padding = 1

@ti.func
def point_segment_distance(x0: ti.template(), x1: ti.template(), x2: ti.template()):
    dx = x2 - x1
    m2 = ti.math.dot(dx, dx)
    s12 = ti.math.dot(dx, x2 - x0) / m2
    if s12 < 0.0:
        s12 = 0.0
    elif s12 > 1.0:
        s12 = 1.0
    return (x0 - (s12 * x1 + (1 - s12) * x2)).norm()

@ti.func
def point_triangle_distance(x0: ti.template(), x1: ti.template(), x2: ti.template(), x3: ti.template()):
    result = 0.0
    x13 = x1 - x3
    x23 = x2 - x3
    x03 = x0 - x3
    m13 = ti.math.dot(x13, x13)
    m23 = ti.math.dot(x23, x23)
    d = ti.math.dot(x13, x23)
    invdet = 1.0 / ti.max(m13 * m23 - d * d, 1e-30)
    a = ti.math.dot(x13, x03)
    b = ti.math.dot(x23, x03)
    w23 = invdet * (m23 * a - d * b)
    w31 = invdet * (m13 * b - d * a)
    w12 = 1 - w23 - w31
    if w23 >= 0 and w31 >= 0 and (w12 >= 0):
        result = (x0 - (w23 * x1 + w31 * x2 + w12 * x3)).norm()
    elif w23 > 0:
        result = ti.min(point_segment_distance(x0, x1, x2), point_segment_distance(x0, x1, x3))
    elif w31 > 0:
        result = ti.min(point_segment_distance(x0, x1, x2), point_segment_distance(x0, x2, x3))
    else:
        result = ti.min(point_segment_distance(x0, x1, x3), point_segment_distance(x0, x2, x3))
    return result
