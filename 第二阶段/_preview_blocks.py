"""积木版机械臂预览：把线段换成有体积的方块/圆柱，每个零件挂在自己的关节坐标系上。"""
import math

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config import DEG, DH

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']

BODY = '#5b7fa6'
JOINT = '#2d3748'
DARK = '#3a4a5c'
GRIP = '#9aa8b8'


def M_of(q):
    """返回每一节的'零件坐标系'：T0( i-1 ) @ Rz(theta_i)"""
    from kinematics import dh_matrix
    out, T = [], np.eye(4)
    for i in range(6):
        F = T @ np.array([[math.cos(q[i]), -math.sin(q[i]), 0, 0],
                          [math.sin(q[i]), math.cos(q[i]), 0, 0],
                          [0, 0, 1, 0], [0, 0, 0, 1]], float)
        out.append(F.copy())
        T = T @ dh_matrix(*DH[i], q[i])
    return out


def box(M, x0, x1, y0, y1, z0, z1):
    pts = []
    for x in (x0, x1):
        for y in (y0, y1):
            for z in (z0, z1):
                p = M @ np.array([x, y, z, 1.0])
                pts.append(p[:3])
    idx = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
           (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [np.array([pts[i] for i in f]) for f in idx]


def cyl(M, r, z0, z1, n=28):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    lo = [M @ np.array([r * math.cos(t), r * math.sin(t), z0, 1.0]) for t in a]
    hi = [M @ np.array([r * math.cos(t), r * math.sin(t), z1, 1.0]) for t in a]
    lo = [p[:3] for p in lo]
    hi = [p[:3] for p in hi]
    out = [np.array([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]]) for i in range(n)]
    out.append(np.array(lo))
    out.append(np.array(hi[::-1]))
    return out


def build(q):
    F = M_of(q)
    parts = []
    parts.append((cyl(np.eye(4), 95, 0, 22), JOINT))
    parts.append((cyl(np.eye(4), 72, 22, 40), DARK))
    parts.append((cyl(F[0], 58, 0, 120), BODY))
    parts.append((cyl(F[0], 66, 118, 138), JOINT))
    parts.append((box(F[1], 0, 220, -34, 34, -30, 30), BODY))
    parts.append((cyl(F[2], 44, -32, 32), JOINT))
    parts.append((box(F[3], -30, 30, -28, 28, 0, 200), BODY))
    parts.append((cyl(F[4], 40, -30, 30), JOINT))
    parts.append((cyl(F[5], 32, 0, 80), DARK))
    parts.append((cyl(F[5], 36, 78, 92), JOINT))
    for sx in (-1, 1):
        parts.append((box(F[5], sx * 12, sx * 26, -18, 18, 92, 150), GRIP))
    return parts


def draw(ax, q):
    polys, colors = [], []
    for geo, c in build(q):
        polys += geo
        colors += [c] * len(geo)
    pc = Poly3DCollection(polys, facecolors=colors, edgecolors='#22303f',
                          linewidths=0.4, alpha=1.0)
    pc.set_zsort('average')
    ax.add_collection3d(pc)


if __name__ == '__main__':
    fig = plt.figure(figsize=(6.4, 5.6), facecolor='white')
    ax = fig.add_subplot(111, projection='3d')

    q = [40 * DEG, -30 * DEG, 40 * DEG, 0, 50 * DEG, 0]
    draw(ax, q)

    ax.set_xlim(-150, 450)
    ax.set_ylim(-300, 300)
    ax.set_zlim(0, 480)
    ax.set_box_aspect((3, 3, 2.4))
    ax.view_init(elev=20, azim=-62)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('积木版机械臂（实体零件，非线段）')
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig('_preview_blocks.png', dpi=115, facecolor='white')
    print('saved')
