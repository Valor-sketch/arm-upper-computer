"""第四阶段 V0.4：界面 + 通信接起来。

蓝线 = 目标（逆解算出来的要去的姿态）
橙线 = 实际（主站回传的真实姿态）
没连接的时候只有蓝线；连上以后橙线会"追"蓝线——那就是真机上的跟随延迟。
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

import _paths  # noqa: F401  把第二、第三阶段加进路径

import link as L
import shapes
from config import DEG, Q_LIMIT
from ik import ik_solve, pick_nearest, pose_error
from kinematics import fkine, joint_points
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from session import Session

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 关掉 matplotlib 自带的键盘快捷键，否则 s 存图、q 退出、a 缩放全都会跟我们的键打架
for _k in [k for k in plt.rcParams if k.startswith('keymap.')]:
    plt.rcParams[_k] = []

REACH = 560.0

fig = plt.figure(figsize=(13.6, 7.4))
fig.canvas.manager.set_window_title('机械臂上位机 V0.4')
ax = fig.add_axes([0.36, 0.05, 0.62, 0.92], projection='3d')

gx, gy = np.meshgrid([-REACH, REACH], [-REACH, REACH])
ax.plot_surface(gx, gy, np.zeros_like(gx), alpha=0.07, color='gray')
ax.plot([0, 0], [0, 0], [0, REACH], ':', color='gray', lw=1)
ax.set_xlim(-REACH, REACH)
ax.set_ylim(-REACH, REACH)
ax.set_zlim(0, REACH)
ax.set_box_aspect((2, 2, 1), zoom=1.10)
ax.set_xlabel('X 轴 (mm)')
ax.set_ylabel('Y 轴 (mm)')
ax.set_zlabel('Z 轴 (mm)')
ax.text2D(0.02, 0.90, '蓝 = 目标      橙 = 实际', transform=ax.transAxes, fontsize=10)

arm_t, = ax.plot([], [], [], 'o-', lw=3, ms=4, color='#2b6cb0')   # 目标
tip_t, = ax.plot([], [], [], 'o', ms=9, color='#e53e3e')
arm_a, = ax.plot([], [], [], 'o-', lw=3, ms=4, color='#dd6b20')   # 实际
tip_a, = ax.plot([], [], [], 'o', ms=9, color='#dd6b20')
tgt, = ax.plot([], [], [], 'X', ms=13, mew=2.2, color='#e6a817')

# 积木版实体零件（蓝=目标 / 橙=实际）
_p0 = shapes.build(np.zeros(6))
blocks_t = Poly3DCollection(_p0, facecolors=shapes.shaded(shapes.COOL, _p0),
                            edgecolors='#f7fafc', linewidths=0.3)
ax.add_collection3d(blocks_t)
blocks_a = Poly3DCollection(_p0, facecolors=shapes.shaded(shapes.WARM, _p0),
                            edgecolors='#fffaf0', linewidths=0.3)
blocks_a.set_visible(False)
ax.add_collection3d(blocks_a)


def set_blocks(coll, q, palette):
    polys = shapes.build(q)
    coll.set_verts(polys)
    coll.set_facecolors(shapes.shaded(palette, polys))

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
    axs = fig.add_axes([0.100, 0.870 - i * 0.048, 0.220, 0.022])
    s = Slider(axs, name, lo, hi, valinit=v0, valfmt=fmt, valstep=1.0)
    s.label.set_fontsize(9)
    s.on_changed(lambda _v: recompute())
    sliders.append(s)

btn_next = Button(fig.add_axes([0.040, 0.570, 0.125, 0.036]), '换一组解')
btn_home = Button(fig.add_axes([0.180, 0.570, 0.125, 0.036]), '回默认位姿')
btn_port = Button(fig.add_axes([0.040, 0.505, 0.190, 0.036]), '端口：假主站')
btn_conn = Button(fig.add_axes([0.245, 0.505, 0.120, 0.036]), '连 接')
btn_view = Button(fig.add_axes([0.040, 0.440, 0.190, 0.036]), '视图：积木')

note = fig.text(0.36, 0.965, '', fontsize=11, color='#c53030', va='center')

lbl2 = fig.text(0.030, 0.105, '链路\n发送/接收\nCRC/垃圾\n回带seq/主站\n关节最大差',
                fontsize=8.5, va='bottom', linespacing=1.7)
info2 = fig.text(0.098, 0.105, 'OFFLINE\n0 / 0\n0 / 0\n-- / --\n--',
                 fontsize=8.5, family='DejaVu Sans Mono',
                 va='bottom', linespacing=1.7)

lbl = fig.text(0.030, 0.310, '可达解/组数\n位置误差\n姿态误差\n关节角(度)',
               fontsize=8.5, va='bottom', linespacing=1.7)
info = fig.text(0.098, 0.310, '', fontsize=8.5, family='DejaVu Sans Mono',
                va='bottom', linespacing=1.7)

PORTS = [None] + [d for d, _ in L.list_ports()]
state = {'sols': [], 'idx': 0, 'q': np.zeros(6),
         'sess': None, 'port_idx': 0, 'blocks': True}


# ---------- 目标姿态 ----------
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


def show_actual(on):
    """实际臂（橙）只在连着的时候画，而且跟着视图开关走"""
    b = state['blocks']
    arm_a.set_visible(on and not b)
    tip_a.set_visible(on and not b)
    blocks_a.set_visible(on and b)


def draw(T):
    sols = state['sols']
    tgt.set_data_3d([T[0, 3]], [T[1, 3]], [T[2, 3]])

    if not sols:
        arm_t.set_data_3d([], [], [])
        tip_t.set_data_3d([], [], [])
        blocks_t.set_visible(False)
        info.set_text('0 / --\n--\n--\n--')
        note.set_text('这组位姿不可达：超出工作空间，或逆解超了关节限位')
        note.set_color('#c53030')
        fig.canvas.draw_idle()
        return

    if state['idx'] >= len(sols):
        state['idx'] = 0
    q = sols[state['idx']]
    state['q'] = q
    pts = joint_points(q)
    arm_t.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    tip_t.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
    set_blocks(blocks_t, q, shapes.COOL)
    blocks_t.set_visible(state['blocks'])
    arm_t.set_visible(not state['blocks'])
    tip_t.set_visible(not state['blocks'])

    dp, da = pose_error(fkine(q), T)
    n_ok = sum(1 for s in sols if in_limit(s))
    msg = f'{len(sols)} 组解，其中 {n_ok} 组在软限位内'
    if not in_limit(q):
        msg += '　·　当前这组超限，真机上不能用'
    note.set_text(msg)
    note.set_color('#2f855a' if in_limit(q) else '#c53030')

    ang = ' '.join(f'{v / DEG:6.1f}' for v in q)
    info.set_text(f'{len(sols)} / {state["idx"] + 1}of{len(sols)}\n'
                  f'{dp:9.6f} mm\n{da / DEG:9.6f} °\n{ang}')

    if state['sess']:
        state['sess'].set_target(q)
    fig.canvas.draw_idle()


def toggle_view(_=None):
    state['blocks'] = not state['blocks']
    btn_view.label.set_text('视图：积木' if state['blocks'] else '视图：线段')
    show_actual(state['sess'] is not None and state['sess'].tp.latest is not None)
    recompute()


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


# ---------- 连接 ----------
def cycle_port(_=None):
    if state['sess']:
        return
    state['port_idx'] = (state['port_idx'] + 1) % len(PORTS)
    p = PORTS[state['port_idx']]
    btn_port.label.set_text('端口：假主站' if p is None else f'端口：{p}')
    fig.canvas.draw_idle()


def toggle_conn(_=None):
    if state['sess']:
        state['sess'].close()
        state['sess'] = None
        btn_conn.label.set_text('连 接')
        arm_a.set_data_3d([], [], [])
        tip_a.set_data_3d([], [], [])
        show_actual(False)
        info2.set_text('OFFLINE\n0 / 0\n0 / 0\n-- / --\n--')
        note.set_text('已断开')
        note.set_color('#718096')
        fig.canvas.draw_idle()
        return

    port = PORTS[state['port_idx']]
    try:
        sess = Session(port).start()
    except Exception as e:
        note.set_text(f'连不上：{e}')
        note.set_color('#c53030')
        fig.canvas.draw_idle()
        return

    state['sess'] = sess
    sess.set_target(state['q'])
    btn_conn.label.set_text('断 开')
    note.set_text('已连接' + ('（假主站）' if port is None else f'（{port}）'))
    note.set_color('#2f855a')
    fig.canvas.draw_idle()


def on_tick(_evt=None):
    sess = state['sess']
    if sess is None:
        return
    s = sess.snapshot()
    qa = s['q_actual_rad']

    if qa:
        pts = joint_points(qa)
        arm_a.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        tip_a.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
        if state['blocks']:
            set_blocks(blocks_a, qa, shapes.WARM)
        show_actual(True)
        dmax = max(abs(a - b) for a, b in zip(qa, state['q'])) / DEG
    else:
        show_actual(False)
        dmax = None

    alive = 'ONLINE' if s['alive'] else 'OFFLINE'
    seq = '--' if s['seq_echo'] is None else str(s['seq_echo'])
    dm = '--' if dmax is None else f'{dmax:.2f} °'
    info2.set_text(f'{alive}\n{s["sent"]} / {s["rx"]}\n'
                   f'{s["crc"]} / {s["garbage"]}\n{seq} / {s["state"]}\n{dm}')
    fig.canvas.draw_idle()


def next_sol(_=None):
    if state['sols']:
        state['idx'] = (state['idx'] + 1) % len(state['sols'])
        draw(build_T())


def reset(_=None):
    for s, spec in zip(sliders, SPEC):
        s.set_val(spec[3])


btn_next.on_clicked(next_sol)
btn_home.on_clicked(reset)
btn_port.on_clicked(cycle_port)
btn_conn.on_clicked(toggle_conn)
btn_view.on_clicked(toggle_view)

# ---------- 键盘微调 ----------
KEYS = {
    'right': (0, +1), 'left': (0, -1),        # X
    'up': (1, +1), 'down': (1, -1),           # Y
    'pageup': (2, +1), 'pagedown': (2, -1),   # Z
    'd': (3, +1), 'a': (3, -1),               # 偏航
    'w': (4, +1), 's': (4, -1),               # 俯仰
    'e': (5, +1), 'q': (5, -1),               # 横滚
}


def on_key(ev):
    key = ev.key or ''
    mods = []
    while '+' in key:
        m, key = key.split('+', 1)
        mods.append(m)

    if key == 'home':
        reset()
        return
    if key == 'n':
        next_sol()
        return
    if key not in KEYS:
        return

    i, sgn = KEYS[key]
    mult = 10.0 if 'shift' in mods else (0.1 if 'ctrl' in mods else 1.0)
    s = sliders[i]
    s.set_val(min(max(s.val + sgn * mult, s.valmin), s.valmax))


fig.canvas.mpl_connect('key_press_event', on_key)

fig.text(0.36, 0.012,
         '键盘：←→ X    ↑↓ Y    PgUp/PgDn Z    A/D 偏航    W/S 俯仰    Q/E 横滚'
         '      Home 默认位姿    N 换解      （按住 Shift ×10，Ctrl ×0.1）',
         fontsize=8, color='#718096', va='bottom')

timer = fig.canvas.new_timer(interval=60)
timer.add_callback(on_tick)
timer.start()

recompute()
plt.show()
