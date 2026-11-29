"""积木版零件：每个连杆就是一个圆柱或方料，**两端正好顶在两个关节点上**。

这个文件只做一件事：给 6 个关节角，吐出「一堆多边形」。
怎么画、画几个人，由 app.py 决定。

核心思想：
    关节角 → 7 个关节点 → 每两个相邻关节点之间插一根零件
零件自己不会动，是它两端的关节点在动。
"""
import numpy as np
from functools import lru_cache

import _paths  # noqa: F401

from config import DH
from kinematics import dh_matrix

N = 20          # 圆柱一圈分多少段（越大越圆，也越慢）


def part_frames(q):
    """F[i] = 第 i+1 节做完之后的位姿（F[0] 是基座系，F[6] 是工具系）"""
    cum = [np.eye(4)]
    for i in range(6):
        cum.append(cum[-1] @ dh_matrix(*DH[i], q[i]))
    return cum


def joint_pts(q):
    """7 个关节点坐标 (7,3)"""
    return np.array([F[:3, 3] for F in part_frames(q)])


def _apply(M, pts):
    pts = np.asarray(pts, dtype=float)
    return (M[:3, :3] @ pts.T).T + M[:3, 3]


def seg_frame(a, b):
    """造一个"z 轴从 a 指向 b、原点在 a"的坐标系 -> (M, 长度)"""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None, 0.0
    z = d / L
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(z @ ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, np.asarray(a, dtype=float)
    return M, L


def box(M, x0, x1, y0, y1, z0, z1):
    """以 M 为坐标系的一根方料 -> 6 个四边形"""
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    p = _apply(M, v)
    idx = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1),
           (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return [p[list(f)] for f in idx]


def cyl(M, r, z0, z1, n=N):
    """以 M 为坐标系的一根圆柱（沿 z）-> n 个侧面 + 2 个端面"""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    lo = _apply(M, np.hstack([ring, np.full((n, 1), z0)]))
    hi = _apply(M, np.hstack([ring, np.full((n, 1), z1)]))
    faces = [[lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]] for i in range(n)]
    faces.append(lo[::-1])
    faces.append(hi)
    return faces


def tube(a, b, r):
    """从点 a 到点 b 的一根圆柱；两点重合时返回空"""
    M, L = seg_frame(a, b)
    return [] if M is None else cyl(M, r, 0.0, L)


def bar(a, b, w, h):
    """从点 a 到点 b 的一根方料（截面 2w × 2h）"""
    M, L = seg_frame(a, b)
    return [] if M is None else box(M, -w, w, -h, h, 0.0, L)


def jaw(M, sx):
    """夹爪的一根指头，沿工具系的 +z 伸出去"""
    return box(M, sx * 13, sx * 30, -16, 16, 0.0, 60.0)


# 7 个零件的颜色（顺序固定），蓝红两套
COOL = ['#4a5568', '#4a5568', '#2b6cb0', '#2b6cb0', '#4299e1', '#63b3ed', '#63b3ed']
WARM = ['#7b341e', '#7b341e', '#c05621', '#c05621', '#dd6b20', '#f6ad55', '#f6ad55']

# 每个零件的面数，必须和 face_colors / build 严格对应
FACE_COUNTS = [N + 2, N + 2, 6, 6, N + 2, 6, 6]


def build(q):
    """6 个关节角(弧度) -> 整条臂的多边形列表（顺序和 FACE_COUNTS 一致）"""
    F = part_frames(q)
    P = [F[i][:3, 3] for i in range(7)]
    out = []
    out += cyl(np.eye(4), 108, 0.0, 22.0)      # 1 底座（不转）
    out += tube(P[0], P[1], 70)                # 2 腰柱 p0->p1
    out += bar(P[1], P[2], 44, 36)             # 3 大臂 p1->p2
    out += bar(P[3], P[4], 38, 32)             # 4 小臂 p3->p4
    out += tube(P[5], P[6], 34)                # 5 腕/工具 p5->p6
    out += jaw(F[6], +1)                       # 6 夹爪 A
    out += jaw(F[6], -1)                       # 7 夹爪 B
    return out


def face_colors(palette):
    """把 7 个颜色铺到 90 个面上（面数固定，只需算一次）"""
    cols = []
    for c, n in zip(palette, FACE_COUNTS):
        cols += [c] * n
    return cols


# 假光源固定在"默认视角"附近（azim≈-62, elev≈20），不随相机转。
# 这是刻意的简化：真正的光照要跟相机走，但 matplotlib 没有光照模型，
# 每次转视角都重算 90 个面的颜色不值得。转到背面时明暗不会跟着变，属已知取舍。
# 用 abs() 是因为各个基本体的多边形绕向不统一，取绝对值才对正反面都成立。
_LIGHT = np.array([0.45, -0.85, 0.35])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)


@lru_cache(maxsize=32)
def _rgb(c):
    c = c.lstrip('#')
    return np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def shaded(palette, polys):
    """按每个面的朝向算明暗 —— 同一个零件，正面亮、侧面暗，立刻有立体感"""
    out = []
    for base, poly in zip(face_colors(palette), polys):
        n = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            k = 0.85
        else:
            k = 0.40 + 0.60 * abs(float(np.dot(n / ln, _LIGHT)))
        out.append(tuple(np.clip(_rgb(base) * k, 0.0, 1.0)))
    return out


def n_faces():
    return sum(FACE_COUNTS)


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from config import DEG

    q = np.array([40, -30, 40, 0, 50, 0]) * DEG
    polys = build(q)
    assert len(polys) == n_faces(), f'{len(polys)} != {n_faces()}'
    print(f'面数 = {len(polys)}，与 FACE_COUNTS 一致')

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.add_collection3d(Poly3DCollection(polys, facecolors=shaded(COOL, polys),
                                         edgecolors='#f7fafc', linewidths=0.3))
    ax.set_xlim(-150, 450)
    ax.set_ylim(-300, 300)
    ax.set_zlim(0, 480)
    ax.set_box_aspect((3, 3, 2.4))
    ax.view_init(elev=20, azim=-62)
    ax.set_title('积木版机械臂（实体零件，不是线段）')
    fig.savefig('_check_shapes.png', dpi=110)
    print('saved')
