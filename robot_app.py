"""第一阶段 V0.1：6 个滑块 + 3D 骨架。全部假数据，不连任何硬件。"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from config import Q_LIMIT, HOME_XYZ
from kinematics import fkine, joint_points

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 读数区拆成两块：左边中文标签用雅黑，右边数字用等宽，各自单一字体才不会掉字
REACH = 560.0

fig = plt.figure(figsize=(11.5, 6.6))
fig.canvas.manager.set_window_title("机械臂上位机 V0.1")
ax = fig.add_axes([0.32, 0.10, 0.66, 0.85], projection="3d")
fig.text(0.030, 0.020, "关节角(度)\n末端位置(mm)", fontsize=10, va="bottom", linespacing=1.7)
info = fig.text(0.115, 0.020, "", family="DejaVu Sans Mono", fontsize=10, va="bottom", linespacing=1.7)

# 地面参考面 + 原点竖线，用来判断姿态朝向
gx, gy = np.meshgrid([-REACH, REACH], [-REACH, REACH])
ax.plot_surface(gx, gy, np.zeros_like(gx), alpha=0.07, color="gray")
ax.plot([0, 0], [0, 0], [0, REACH], ":", color="gray", lw=1)

ax.set_xlim(-REACH, REACH)
ax.set_ylim(-REACH, REACH)
ax.set_zlim(0, REACH)
ax.set_box_aspect((2, 2, 1))
ax.set_xlabel("X 轴 (mm)")
ax.set_ylabel("Y 轴 (mm)")
ax.set_zlabel("Z 轴 (mm)")
ax.set_title("拖动左边滑块 → 蓝色是连杆，红点是末端", fontsize=11, pad=2)

arm, = ax.plot([], [], [], "o-", lw=3, ms=5, color="#2b6cb0")
tip, = ax.plot([], [], [], "o", ms=11, color="#e53e3e")

sliders = []
for i in range(6):
    lo, hi = Q_LIMIT[i]
    axs = fig.add_axes([0.085, 0.90 - i * 0.078, 0.165, 0.026])
    s = Slider(axs, f"关节{i + 1}", lo, hi, valinit=0.0, valstep=1.0)
    s.on_changed(lambda _v: redraw())
    sliders.append(s)


def redraw(_=None):
    q = np.deg2rad([s.val for s in sliders])
    pts = joint_points(q)

    # 只更新已有线条的数据，不 cla() 重画，否则拖动会卡
    arm.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
    tip.set_data_3d(pts[-1:, 0], pts[-1:, 1], pts[-1:, 2])

    x, y, z = fkine(q)[:3, 3]
    ang = " ".join(f"{s.val:7.1f}" for s in sliders)
    info.set_text(f"{ang}\n{x:8.2f} {y:9.2f} {z:9.2f}")
    fig.canvas.draw_idle()


def reset(_=None):
    for s in sliders:
        s.set_val(0.0)
    redraw()


btn = Button(fig.add_axes([0.06, 0.40, 0.20, 0.05]), "全部归零")
btn.on_clicked(reset)

# 启动自检：q=0 对不上 HOME_XYZ 就是 DH 填错了
p0 = joint_points(np.zeros(6))[-1]
print(f"启动自检 q=0 -> {np.round(p0, 2)} mm，期望 {HOME_XYZ}")

redraw()
plt.show()
