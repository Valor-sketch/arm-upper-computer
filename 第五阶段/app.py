"""第五阶段 V1.0：安全层 + 状态机 + 看门狗。

两个模式（左上角 `模式` 按钮切换）：
    姿态模式 —— 给末端"去哪、朝哪、怎么转"，逆解算出 6 个关节角
    关节模式 —— 六个滑块直接给关节角，不做逆解（就是第一阶段那一页）

蓝 = 目标 / 橙 = 实际（主站回传）。没连接时只有蓝。

和第四阶段的区别：**每一条要发出去的关节角都要先过 safety.Guard**，
连接健康由 state_machine.Monitor 判定，界面左上角那行字就是它的输出。
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import _paths  # noqa: F401  把第二、第三、第四阶段加进路径

import link as L
import shapes
import state_machine as sm
from config import DEG, Q_LIMIT
from ik import ik_solve, pick_nearest, pose_error
from kinematics import fkine, joint_points
from safety import Guard, clamp_limit
from session import Session
from state_machine import Monitor

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 关掉 matplotlib 自带的键盘快捷键，否则 s 存图、q 退出、a 缩放全都会跟我们的键打架
for _k in [k for k in plt.rcParams if k.startswith('keymap.')]:
    plt.rcParams[_k] = []

REACH = 560.0

fig = plt.figure(figsize=(13.6, 7.4))
fig.canvas.manager.set_window_title('机械臂上位机 V1.0')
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


# ---------- 两种模式的滑块规格 ----------
# 姿态模式：位置 + 工具指向（方位角/仰角）+ 绕工具轴自转
#   工具轴 = (cos仰角·cos方位角, cos仰角·sin方位角, sin仰角)
#   仰角 0 = 水平朝前，+90 = 朝天，-90 = 朝地
#   这个写法永远不会出现"两个旋钮干一件事"（除非仰角顶到 ±90°）
POSE0 = [350.0, 0.0, 200.0, 0.0, 0.0, 0.0]
SPEC_POSE = [
    ('目标 X (mm)', -560.0, 560.0),
    ('目标 Y (mm)', -560.0, 560.0),
    ('目标 Z (mm)', -100.0, 680.0),
    ('方位角 (°)', -180.0, 180.0),
    ('仰角 (°)', -90.0, 90.0),
    ('自转 (°)', -180.0, 180.0),
]
SPEC_JOINT = [(f'关节{i + 1} (°)', Q_LIMIT[i][0], Q_LIMIT[i][1]) for i in range(6)]

VALS = {'pose': list(POSE0), 'joint': [0.0] * 6}
_state = {'mode': 'pose', 'sols': [], 'idx': 0, 'q': np.zeros(6),
          'sess': None, 'port_idx': 0, 'blocks': True, 'busy': False,
          'hold': '', 'notice': '', 'warn': False, 'paused': False, 'limited': False, 'health': None}

guard = Guard()                     # 每一条下发前都过它
mon = Monitor(timeout_ms=150)       # 主站 50 Hz 回 STATE；150 ms = 连续丢 7~8 帧才报警

sliders = []
for i in range(6):
    axs = fig.add_axes([0.100, 0.870 - i * 0.048, 0.220, 0.022])
    s = Slider(axs, '', 0.0, 1.0, valinit=0.0, valfmt='%.1f')
    s.label.set_fontsize(9)
    s.on_changed(lambda _v: on_slider())
    sliders.append(s)

btn_next = Button(fig.add_axes([0.040, 0.570, 0.125, 0.036]), '换一组解')
btn_home = Button(fig.add_axes([0.180, 0.570, 0.125, 0.036]), '回默认位姿')
btn_mode = Button(fig.add_axes([0.040, 0.510, 0.125, 0.036]), '模式：姿态')
btn_view = Button(fig.add_axes([0.180, 0.510, 0.125, 0.036]), '视图：积木')
btn_port = Button(fig.add_axes([0.040, 0.450, 0.190, 0.036]), '端口：假主站')
btn_conn = Button(fig.add_axes([0.245, 0.450, 0.120, 0.036]), '连 接')
btn_pause = Button(fig.add_axes([0.040, 0.398, 0.325, 0.032]), '暂停下发')

note = fig.text(0.36, 0.965, '', fontsize=11, color='#c53030', va='center')
conn = fig.text(0.045, 0.965, '未连接', fontsize=9.5, color='#718096', va='center')
hint = fig.text(0.36, 0.012, '', fontsize=8, color='#718096', va='bottom')

lbl2 = fig.text(0.030, 0.105, '链路\n发送/接收\nCRC/垃圾\n回带seq/主站\n关节最大差',
                fontsize=8.5, va='bottom', linespacing=1.7)
info2 = fig.text(0.098, 0.105, 'OFFLINE\n0 / 0\n0 / 0\n-- / --\n--',
                 fontsize=8.5, family='DejaVu Sans Mono',
                 va='bottom', linespacing=1.7)

lbl = fig.text(0.030, 0.268, '可达解/组数\n位置误差\n姿态误差\n关节角(度)',
               fontsize=8.5, va='bottom', linespacing=1.7)
info = fig.text(0.098, 0.268, '', fontsize=8.5, family='DejaVu Sans Mono',
                va='bottom', linespacing=1.7)

PORTS = [None] + [d for d, _ in L.list_ports()]


# ---------- 小工具 ----------
def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def in_limit(q):
    return all(Q_LIMIT[i][0] <= math.degrees(q[i]) <= Q_LIMIT[i][1] for i in range(6))


def dir_to_azel(d):
    """单位向量 -> (方位角, 仰角) 度"""
    az = math.degrees(math.atan2(d[1], d[0]))
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(d[2])))))
    return az, el


# ---------- 姿态模式 ----------
def build_T():
    """R = Rz(方位角) · Ry(90° − 仰角) · Rz(自转)"""
    x, y, z, az, el, spin = VALS['pose']
    R = rot_z(az * DEG) @ rot_y((90.0 - el) * DEG) @ rot_z(spin * DEG)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (x, y, z)
    return T


def show_actual(on):
    b = _state['blocks']
    arm_a.set_visible(on and not b)
    tip_a.set_visible(on and not b)
    blocks_a.set_visible(on and b)


def send(q, allow=True):
    """设置"想去哪"。返回 True 表示这个目标已经被接受。

    注意：**安全闸不在这里跑**。这里只在滑块变动时被调用一次，
    如果在这里削步长，用户一松手就不再有人调用，机械臂走到 0.45° 就停住。
    真正的 Guard 挂在 Session 的发送线程里，按 200 Hz 每帧削一次。
    """
    if _state['sess'] is None:
        _state['hold'] = ''
        return False

    h = _state['health']
    if h is not None and h.state in (sm.FAULT, sm.DISCONNECTED):
        _state['hold'] = h.reason or h.state
        return False

    if _state['paused']:
        _state['hold'] = '手动暂停'
        return False

    if not allow:
        _state['hold'] = '当前这组解超出软限位'
        return False

    _state['hold'] = ''
    _state['sess'].set_target(q)
    return True


def draw_pose(T):
    sols = _state['sols']
    tgt.set_data_3d([T[0, 3]], [T[1, 3]], [T[2, 3]])

    if not sols:
        arm_t.set_data_3d([], [], [])
        tip_t.set_data_3d([], [], [])
        blocks_t.set_visible(False)
        info.set_text('0 / --\n--\n--\n--')
        note.set_text('这组位姿不可达：超出工作空间，或逆解超了关节限位')
        note.set_color('#c53030')
        _state['hold'] = '位姿不可达，保持上一目标不动'   # 让状态机诚实地显示 HOLDING
        fig.canvas.draw_idle()
        return

    if _state['idx'] >= len(sols):
        _state['idx'] = 0
    q = sols[_state['idx']]
    _state['q'] = q
    pts = joint_points(q)
    arm_t.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    tip_t.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
    set_blocks(blocks_t, q, shapes.COOL)
    blocks_t.set_visible(_state['blocks'])
    arm_t.set_visible(not _state['blocks'])
    tip_t.set_visible(not _state['blocks'])

    dp, da = pose_error(fkine(q), T)
    n_ok = sum(1 for s in sols if in_limit(s))
    over = not in_limit(q)                       # 这组解超软限位 —— 会拦住下发
    singular = abs(VALS['pose'][4]) > 88.0
    msg = f'{len(sols)} 组解，其中 {n_ok} 组在软限位内'
    if over:
        msg += '　·　当前这组超限，已停止下发'
    if singular:
        msg += '　·　仰角接近 ±90°：方位角与自转都变成绕竖直轴转'
    note.set_text(msg)
    note.set_color('#c53030' if (over or singular) else '#2f855a')

    ang = ' '.join(f'{v / DEG:6.1f}' for v in q)
    info.set_text(f'{_state["idx"] + 1} / {len(sols)}\n'
                  f'{dp:9.6f} mm\n{da / DEG:9.6f} °\n{ang}')

    send(q, allow=not over)
    fig.canvas.draw_idle()


# ---------- 关节模式 ----------
def draw_joint(q):
    q = np.asarray(q, dtype=float)
    _state['q'] = q
    T = fkine(q)
    p, d = T[:3, 3], T[:3, 2]
    pts = joint_points(q)

    tgt.set_data_3d([p[0]], [p[1]], [p[2]])
    arm_t.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    tip_t.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
    set_blocks(blocks_t, q, shapes.COOL)
    blocks_t.set_visible(_state['blocks'])
    arm_t.set_visible(not _state['blocks'])
    tip_t.set_visible(not _state['blocks'])

    az, el = dir_to_azel(d)
    ang = ' '.join(f'{v / DEG:6.1f}' for v in q)
    info.set_text(f'JOINT\n{p[0]:7.1f} {p[1]:7.1f} {p[2]:7.1f}\n'
                  f'{az:6.1f}    {el:6.1f}\n{ang}')
    if abs(el) > 88.0:
        note.set_text('工具几乎竖直：此时方位角没有意义，只剩自转和仰角在起作用')
        note.set_color('#c53030')
    else:
        note.set_text('关节模式：六个滑块直接给关节角，不做逆解')
        note.set_color('#2b6cb0')

    if _state['sess']:
        send(q, allow=True)
    fig.canvas.draw_idle()


def update():
    if _state['mode'] == 'pose':
        T = build_T()
        sols = ik_solve(T, _state['q'])
        _state['sols'] = sols
        if sols:
            best = pick_nearest(sols, _state['q'], Q_LIMIT)
            # 用身份比较找下标：pick_nearest 返回的是原列表里的同一个对象。
            # 不能用 sols.index(best)——将来若返回拷贝，numpy 数组 == 会抛 ValueError
            _state['idx'] = next((i for i, s in enumerate(sols) if s is best), 0)
        else:
            _state['idx'] = 0
        draw_pose(T)
    else:
        _state['sols'] = []
        draw_joint(np.asarray(VALS['joint']) * DEG)


def on_slider():
    if _state['busy']:
        return
    VALS[_state['mode']] = [s.val for s in sliders]
    update()


# ---------- 模式切换 ----------
def apply_mode(m):
    _state['mode'] = m
    spec = SPEC_POSE if m == 'pose' else SPEC_JOINT
    _state['busy'] = True
    for i, s in enumerate(sliders):
        name, lo, hi = spec[i]
        s.label.set_text(name)
        s.valmin, s.valmax = lo, hi
        s.ax.set_xlim(lo, hi)
        s.set_val(VALS[m][i])
    _state['busy'] = False
    # set_val 会把值夹到滑块自己的范围里；不读回来，VALS 和界面就会不一致
    # （典型表现：滑块显示 -90，实际下发 -95）
    VALS[m] = [s.val for s in sliders]

    btn_mode.label.set_text('模式：姿态' if m == 'pose' else '模式：关节')
    btn_home.label.set_text('回默认位姿' if m == 'pose' else '全部归零')
    btn_next.ax.set_visible(m == 'pose')
    if m == 'pose':
        lbl.set_text('可达解/组数\n位置误差\n姿态误差\n关节角(度)')
        hint.set_text('键盘：←→ X    ↑↓ Y    PgUp/PgDn Z    方位角 A/D    仰角 W/S    自转 Q/E'
                      '      Home 回默认位姿    N 换一组解      （Shift ×10，Ctrl ×0.1）')
    else:
        lbl.set_text('模式\n末端位置(mm)\n工具指向(°)\n关节角(度)')
        hint.set_text('键盘：←→ 关节1    ↑↓ 关节2    PgUp/PgDn 关节3    关节4 A/D    关节5 W/S'
                      '    关节6 Q/E      Home 全部归零      （Shift ×10，Ctrl ×0.1）')
    update()


def toggle_mode(_=None):
    """切换模式时把当前姿态带过去，避免机械臂"跳"一下"""
    if _state['mode'] == 'pose':
        VALS['joint'] = [v / DEG for v in _state['q']]
        apply_mode('joint')
    else:
        T = fkine(np.asarray(VALS['joint']) * DEG)
        p, d = T[:3, 3], T[:3, 2]
        az, el = dir_to_azel(d)
        # R = Rz(az)·Ry(90-el)·Rz(spin)  =>  Ry(90-el)ᵀ·Rz(az)ᵀ·R = Rz(spin)
        # 而 Ry(θ)·Rz(s) 的第 2 行是 [sin s, cos s, 0]，所以 spin = atan2(第2行第1列, 第2行第2列)
        R0 = rot_y(-(90.0 - el) * DEG) @ rot_z(-az * DEG) @ T[:3, :3]
        spin = math.degrees(math.atan2(R0[1, 0], R0[1, 1]))
        VALS['pose'] = [float(p[0]), float(p[1]), float(p[2]), az, el, spin]
        apply_mode('pose')


# ---------- 连接 ----------
def cycle_port(_=None):
    if _state['sess']:
        return
    _state['port_idx'] = (_state['port_idx'] + 1) % len(PORTS)
    p = PORTS[_state['port_idx']]
    btn_port.label.set_text('端口：假主站' if p is None else f'端口：{p}')
    fig.canvas.draw_idle()


def toggle_conn(_=None):
    if _state['sess']:
        _state['sess'].close()
        _state['sess'] = None
        btn_conn.label.set_text('连 接')
        arm_a.set_data_3d([], [], [])
        tip_a.set_data_3d([], [], [])
        show_actual(False)
        info2.set_text('OFFLINE\n0 / 0\n0 / 0\n-- / --\n--')
        conn.set_text('未连接')
        conn.set_color('#718096')
        guard.reset()                     # 解锁"突变闸"，下次连接从零开始记
        mon.reset()
        _state['hold'] = ''
        _state['health'] = None
        _state['paused'] = False
        btn_pause.label.set_text('暂停下发')
        update()                          # 把顶部提示还给解信息
        return

    port = PORTS[_state['port_idx']]
    # 起始目标是超限的话，限位闸会拒掉每一帧，而这时"上一帧"还不存在 →
    # 一帧都发不出去，界面永远停在"等主站第一帧"。所以先夹进软限位。
    q0, clipped = clamp_limit(_state['q'])
    if clipped:
        _state['q'] = q0
    guard.reset(q0)                       # 基准先设好，再起线程
    try:
        # 关键是 start(q)：目标必须在发送线程起来之前就设好，
        # 否则头几帧发的是"全零关节角"，真机会朝零位冲过去
        sess = Session(port, filter_fn=guard.filter).start(q0)
    except Exception as e:
        note.set_text(f'连不上：{e}')
        note.set_color('#c53030')
        fig.canvas.draw_idle()
        return

    _state['sess'] = sess
    btn_conn.label.set_text('断 开')
    mon.reset()
    _state['hold'] = ''
    _state['paused'] = False
    btn_pause.label.set_text('暂停下发')
    update()
    if clipped:
        note.set_text('起始姿态超出软限位，已夹到最接近的合法姿态')
        note.set_color('#b7791f')
        _state['warn'] = True
    fig.canvas.draw_idle()


def toggle_pause(_=None):
    _state['paused'] = not _state['paused']
    btn_pause.label.set_text('继续下发' if _state['paused'] else '暂停下发')
    if _state['paused']:
        _state['hold'] = '手动暂停'
    else:
        _state['hold'] = ''
        update()                          # 恢复时立刻补发一帧当前目标
    fig.canvas.draw_idle()


def on_tick(_evt=None):
    sess = _state['sess']
    if sess is None:
        return
    s = sess.snapshot()
    qa = s['q_actual_rad']

    if qa:
        pts = joint_points(qa)
        arm_a.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        tip_a.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])
        if _state['blocks']:
            set_blocks(blocks_a, qa, shapes.WARM)
        show_actual(True)
        dmax = max(abs(a - b) for a, b in zip(qa, _state['q'])) / DEG
    else:
        show_actual(False)
        dmax = None

    alive = 'ONLINE' if s['alive'] else 'OFFLINE'
    seq = '--' if s['seq_echo'] is None else str(s['seq_echo'])
    dm = '--' if dmax is None else f'{dmax:.2f} °'
    info2.set_text(f'{alive}\n{s["sent"]} / {s["rx"]}\n'
                   f'{s["crc"]} / {s["garbage"]}\n{seq} / {s["state"]}\n{dm}')

    # ---- 状态机：左上角那行字就是它 ----
    hold = _state['hold'] or s.get('hold', '')
    _state['limited'] = s.get('limited', False)
    _state['notice'] = s.get('notice', '')
    h = mon.feed(s, holding=bool(hold), hold_reason=hold)
    _state['health'] = h

    # 一旦判到故障，就把目标钉在当前下发位置上：
    # 否则发送线程还会朝"用户最后设的目标"继续走，出事之后机械臂还在动。
    # 注意仍然继续发帧（心跳），这样主站不会跟着触发它自己的看门狗。
    if h.is_fault:
        sess.freeze_target()
    port = PORTS[_state['port_idx']]
    label = h.state
    if _state['limited'] and h.state in (sm.READY, sm.MOVING):
        label += ' · 限速中'
    conn.set_text(f'{label} · ' + ('假主站' if port is None else str(port)))
    if h.state in (sm.FAULT, sm.DISCONNECTED):
        conn.set_color('#c53030')
    elif h.state == sm.HOLDING:
        conn.set_color('#b7791f')
    else:
        conn.set_color('#2f855a')

    if h.is_fault:
        note.set_text(h.reason)
        note.set_color('#c53030')
        _state['warn'] = True
    elif hold:
        note.set_text(hold)
        note.set_color('#b7791f')
        _state['warn'] = True
    elif _state.get('notice'):
        note.set_text(_state['notice'])
        note.set_color('#b7791f')
        _state['warn'] = True
    elif _state.get('warn'):        # 警告消失后要擦掉，否则会一直挂在那儿
        note.set_text('')
        _state['warn'] = False

    fig.canvas.draw_idle()


# ---------- 按钮 ----------
def next_sol(_=None):
    if _state['mode'] != 'pose' or not _state['sols']:
        return
    _state['idx'] = (_state['idx'] + 1) % len(_state['sols'])
    draw_pose(build_T())


def reset(_=None):
    VALS[_state['mode']] = list(POSE0) if _state['mode'] == 'pose' else [0.0] * 6
    _state['busy'] = True
    for i, s in enumerate(sliders):
        s.set_val(VALS[_state['mode']][i])
    _state['busy'] = False
    VALS[_state['mode']] = [s.val for s in sliders]
    update()


def toggle_view(_=None):
    _state['blocks'] = not _state['blocks']
    btn_view.label.set_text('视图：积木' if _state['blocks'] else '视图：线段')
    update()


btn_next.on_clicked(next_sol)
btn_home.on_clicked(reset)
btn_mode.on_clicked(toggle_mode)
btn_view.on_clicked(toggle_view)
btn_port.on_clicked(cycle_port)
btn_conn.on_clicked(toggle_conn)
btn_pause.on_clicked(toggle_pause)


# ---------- 键盘微调 ----------
KEYS = {
    'right': (0, +1), 'left': (0, -1),
    'up': (1, +1), 'down': (1, -1),
    'pageup': (2, +1), 'pagedown': (2, -1),
    'd': (3, +1), 'a': (3, -1),
    'w': (4, +1), 's': (4, -1),
    'e': (5, +1), 'q': (5, -1),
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

timer = fig.canvas.new_timer(interval=60)
timer.add_callback(on_tick)
timer.start()

apply_mode('pose')
plt.show()
