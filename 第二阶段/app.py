"""第二阶段 V0.2：给目标位姿，程序自己算 6 个关节角，再用正解反算回来对账。

橙黄 ✕ = 你给的目标点；蓝线 = 程序解出来的姿态；红线 = 末端实际到的地方。
两者重合、且误差 < 1e-4，说明逆解是对的。
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

from config import DEG, Q_LIMIT
from ik import ik_solve, pick_nearest, pose_error
from kinematics import fkine, joint_points

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

REACH = 620.0

fig = plt.figure(figsize=(13.6, 7.4))
fig.canvas.manager.set_window_title('机械臂上位机 V0.2')
ax = fig.add_axes([0.36, 0.05, 0.62, 0.92], projection='3d')

gx, gy = np.meshgrid([-REACH, REACH], [-REACH, REACH])
ax.plot_surface(gx, gy, np.zeros_like(gx), alpha=0.07, color='gray')
ax.plot([0, 0], [0, 0], [0, REACH], ':', color='gray', lw=1)
ax.set_xlim(-REACH, REACH)
ax.set_ylim(-REACH, REACH)
ax.set_zlim(0, REACH)
ax.set_box_aspect((2, 2, 1))
ax.set_xlabel('X 轴 (mm)')
ax.set_ylabel('Y 轴 (mm)')
ax.set_zlabel('Z 轴 (mm)')

arm, = ax.plot([], [], [], 'o-', lw=3, ms=4, color='#2b6cb0')
tip, = ax.plot([], [], [], 'o', ms=9, color='#e53e3e')
tgt, = ax.plot([], [], [], 'X', ms=13, mew=2.2, color='#e6a817')

# 名称, 最小, 最大, 初始, 格式
SPEC = [
    ('目标 X (mm)', -560, 560, 350, '%.0f'),
    ('目标 Y (mm)', -560, 560, 0, '%.0f'),
    ('目标 Z (mm)', -100, 680, 200, '%.0f'),
    ('偏航 (°)', -180, 180, 0, '%.0f'),
    ('俯仰 (°)', -180, 180, 90, '%.0f'),
    ('横滚 (°)', -180, 180, 0, '%.0f'),
]

sliders = []
for i, (name, lo, hi, v0, fmt) in enumerate(SPEC):
    axs = fig.add_axes([0.100, 0.865 - i * 0.070, 0.220, 0.026])
    s = Slider(axs, name, lo, hi, valinit=v0, valfmt=fmt, valstep=1.0)
    s.label.set_fontsize(9)
    s.on_changed(lambda _v: recompute())
    sliders.append(s)

btn_next = Button(fig.add_axes([0.040, 0.400, 0.125, 0.045]), '换一组解')
btn_home = Button(fig.add_axes([0.180, 0.400, 0.125, 0.045]), '回零位')

note = fig.text(0.36, 0.965, '', fontsize=11, color='#c53030', va='center')

lbl = fig.text(0.030, 0.030, '可达解数\n当前第几组\n位置误差\n姿态误差\n关节角(度)',
               fontsize=9, va='bottom', linespacing=2.0)
info = fig.text(0.105, 0.030, '', fontsize=9, family='DejaVu Sans Mono',
                va='bottom', linespacing=2.0)

state = {'sols': [], 'idx': 0, 'q': np.zeros(6)}


def build_T():
    x, y, z = [s.val for s in sliders[:3]]
    yaw, pitch, roll = [s.val * DEG for s in sliders[3:]]
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = (x, y, z)
    return T


def in_limit(q):
    return all(Q_LIMIT[i][0] <= math.degrees(q[i]) <= Q_LIMIT[i][1] for i in range(6))


def draw(T):
    sols = state['sols']
    tgt.set_data_3d([T[0, 3]], [T[1, 3]], [T[2, 3]])

    if not sols:
        arm.set_data_3d([], [], [])
        tip.set_data_3d([], [], [])
        info.set_text('0\n--\n--\n--\n--')
        note.set_text('这组位姿不可达：超出工作空间，或逆解超了关节限位')
        note.set_color('#c53030')
        fig.canvas.draw_idle()
        return

    note.set_text('')
    if state['idx'] >= len(sols):
        state['idx'] = 0
    q = sols[state['idx']]
    state['q'] = q
    pts = joint_points(q)
    arm.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    tip.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])

    dp, da = pose_error(fkine(q), T)
    n_ok = sum(1 for s in sols if in_limit(s))
    msg = f'{len(sols)} 组解，其中 {n_ok} 组在软限位内'
    if not in_limit(q):
        msg += '　·　当前这组超限，真机上不能用'
    note.set_text(msg)
    note.set_color('#2f855a' if in_limit(q) else '#c53030')
    ang = ' '.join(f'{v / DEG:6.1f}' for v in q)
    info.set_text(f'{len(sols)}\n{state["idx"] + 1} / {len(sols)}\n'
                  f'{dp:9.6f} mm\n{da / DEG:9.6f} °\n{ang}')
    fig.canvas.draw_idle()


def recompute():
    T = build_T()
    sols = ik_solve(T, state['q'])
    state['sols'] = sols
    if sols:
        best = pick_nearest(sols, state['q'], Q_LIMIT)
        state['idx'] = sols.index(best) if best in sols else 0
    else:
        state['idx'] = 0
    draw(T)


def next_sol(_=None):
    if state['sols']:
        state['idx'] = (state['idx'] + 1) % len(state['sols'])
        draw(build_T())


def reset(_=None):
    for s, spec in zip(sliders, SPEC):
        s.set_val(spec[3])


btn_next.on_clicked(next_sol)
btn_home.on_clicked(reset)

recompute()
plt.show()
