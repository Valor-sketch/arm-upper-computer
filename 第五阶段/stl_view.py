"""把 Fusion 导出的 STL 挂到机械臂骨架上。

目录结构（放在 第五阶段\模型\ 下）：
    模型\link0.stl  ← 固定底座，挂在世界系
    模型\link1.stl  ← 腰部，挂在 T0_1（绕 J1 转）
    模型\link2.stl  ← 大臂，挂在 T0_2（绕 J2 转）
    ...
    模型\link6.stl  ← 夹爪，挂在 T0_6（绕 J6 转）

用法：
    from stl_view import Model
    m = Model('模型')
    polys, colors = m.build(q)      # q: 6 个关节角(rad)

返回值和 shapes.build() 完全一样（三角形列表 + 颜色列表），可直接喂 Poly3DCollection。

三条铁律（导出的 STL 必须满足，否则零件会绕着错的地方转）：
    ① 零件原点在该关节的轴线上
    ② 局部 Z 轴 = 该关节的转轴方向
    ③ 按全零位姿态导出，单位毫米
"""
import os
import struct

import numpy as np

import _paths  # noqa: F401  把 第二阶段 加进 sys.path
from config import DH
from kinematics import dh_matrix

# 颜色按零件分档：底座深灰、腰部深灰、大臂蓝、小臂蓝、腕浅蓝、夹爪最浅
COOL = ['#4a5568', '#4a5568', '#2b6cb0', '#2b6cb0', '#4299e1', '#63b3ed', '#63b3ed']
WARM = ['#7b341e', '#7b341e', '#c05621', '#c05621', '#dd6b20', '#f6ad55', '#f6ad55']


def _read_binary(raw):
    """二进制 STL：80 字节头 + u32 面数 + 每面 50 字节（法向 3f + 顶点 9f + 属性 2B）。"""
    if len(raw) < 84:
        raise ValueError('文件太短，不是有效的 STL')
    n = struct.unpack('<I', raw[80:84])[0]
    need = 84 + n * 50
    if len(raw) < need:
        raise ValueError(f'文件被截断：声明 {n} 个面，需要 {need} 字节，实际 {len(raw)}')
    tris = np.frombuffer(raw, dtype=np.uint8, count=n * 50, offset=84)
    tris = tris.reshape(n, 50)
    v = tris[:, 12:48].copy().view('<f4').reshape(n, 3, 3)
    return v.astype(np.float64)


def _read_ascii(raw):
    """ASCII STL：逐行找 'vertex x y z'。"""
    xs = []
    for line in raw.decode('ascii', 'ignore').splitlines():
        s = line.strip()
        if s.startswith('vertex'):
            p = s.split()
            xs.append([float(p[1]), float(p[2]), float(p[3])])
    if not xs:
        raise ValueError(
            '按 ASCII 解析后一个三角面都没有：这个文件可能其实是二进制 STL，'
            '或者头部被改坏了（二进制 STL 的 80 字节头 + 面数是固定布局）')
    if len(xs) % 3:
        raise ValueError('ASCII STL 的顶点数不是 3 的倍数')
    return np.array(xs, dtype=np.float64).reshape(-1, 3, 3)


def load_stl(path):
    """读一个 STL，返回 (N,3,3) 三角形数组，单位 mm。自动识别二进制/ASCII。

    判定顺序很重要：**先按长度判二进制，再看是不是 ASCII**。
    反过来会把"80 字节头刚好以 solid 开头"的二进制 STL 当成 ASCII 去逐行解析，
    顶点全错、模型渲染成一团——Fusion 等工具导出的二进制 STL 经常是这样开头的。
    """
    with open(path, 'rb') as f:
        raw = f.read()
    if len(raw) >= 84:
        n = int(np.frombuffer(raw[80:84], dtype='<u4')[0])
        if n > 0 and len(raw) == 84 + n * 50:
            return _read_binary(raw)
    if raw[:5].lower() == b'solid':
        return _read_ascii(raw)
    return _read_binary(raw)   # 长度对不上又没有 solid 头：按二进制硬读，报错更明确


def frames(q):
    """cum[k] = T0_k（k=0 为单位阵）。cum[k] 就是 link k 要找的变换矩阵。"""
    cum = [np.eye(4)]
    for i in range(6):
        cum.append(cum[-1] @ dh_matrix(*DH[i], q[i]))
    return cum


class Model:
    def __init__(self, folder):
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f'找不到模型目录：{folder}\n'
                '请把 link0.stl … link6.stl 放进这个目录（见 stl_view.py 顶部说明）')
        self.parts = []
        self._cache = None
        for k in range(7):
            p = os.path.join(folder, f'link{k}.stl')
            if not os.path.isfile(p):
                raise FileNotFoundError(f'缺文件：{p}')
            self.parts.append(load_stl(p))

    def n_tris(self):
        return [len(p) for p in self.parts]

    def total_tris(self):
        return sum(self.n_tris())

    def build(self, q, warm=False):
        """q: 6 个关节角(rad)。返回 (polys, colors)，与 shapes.build() 同接口。

        结果按 q 缓存：界面 60 ms 一次的 tick 和滑块回调都会调用它，
        姿态没变时直接返回上次算好的顶点，否则几万面模型每帧全量重算会卡死。
        """
        key = (tuple(round(float(v), 6) for v in q), bool(warm))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]

        cum = frames(q)
        pal = WARM if warm else COOL
        polys, colors = [], []
        for k in range(7):
            R = cum[k][:3, :3]
            t = cum[k][:3, 3]
            tris = self.parts[k]
            moved = np.einsum('ij,nkj->nki', R, tris) + t
            polys.extend(moved)
            colors.extend([pal[k]] * len(tris))
        self._cache = (key, (polys, colors))
        return polys, colors


# ---------------------------------------------------------------- 自测

def _write_cube(path, sx, sy, sz):
    """造一个从原点开始的立方体 STL（二进制），只用于自测。"""
    x, y, z = sx, sy, sz
    v = np.array([
        [0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0],
        [0, 0, z], [x, 0, z], [x, y, z], [0, y, z],
    ], dtype='<f4')
    faces = [
        (0, 1, 2), (0, 2, 3),   # 底
        (4, 6, 5), (4, 7, 6),   # 顶
        (0, 4, 5), (0, 5, 1),   # 前
        (1, 5, 6), (1, 6, 2),   # 右
        (2, 6, 7), (2, 7, 3),   # 后
        (3, 7, 4), (3, 4, 0),   # 左
    ]
    with open(path, 'wb') as f:
        f.write(b'\0' * 80)
        f.write(struct.pack('<I', len(faces)))
        for a, b, c in faces:
            f.write(struct.pack('<3f', 0, 0, 0))
            f.write(v[a].tobytes() + v[b].tobytes() + v[c].tobytes())
            f.write(struct.pack('<H', 0))


if __name__ == '__main__':
    import tempfile
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 造一套假模型：每个 link 一个方块，尺寸各不相同，能看出是"分段"的
    sizes = [(220, 220, 120), (150, 150, 120), (40, 40, 220),
             (200, 36, 36), (70, 70, 60), (60, 60, 80), (30, 90, 70)]
    tmp = tempfile.mkdtemp()
    for k, s in enumerate(sizes):
        _write_cube(os.path.join(tmp, f'link{k}.stl'), *s)

    m = Model(tmp)
    print('每个零件三角面数:', m.n_tris(), '合计', m.total_tris())

    q = np.deg2rad([35, -20, 40, 0, 45, 0])
    polys, colors = m.build(q)
    print('build 返回三角面数:', len(polys))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.add_collection3d(Poly3DCollection(polys, facecolors=colors,
                                         edgecolors='none', alpha=1.0))
    ax.set_xlim(-400, 400); ax.set_ylim(-400, 400); ax.set_zlim(0, 520)
    ax.set_box_aspect((2, 2, 1.3))
    ax.view_init(elev=20, azim=-62)
    ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_zlabel('Z (mm)')
    ax.set_title('STL 加载器自测（用假方块代替真模型）')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_check_stl.png')
    fig.savefig(out, dpi=110)
    print('saved', out)
