"""轨迹：关节空间梯形速度 + 笛卡尔直线插补。

为什么不用匀加速一步到位：电机会过流、机械臂会震、还会撞限位。
梯形速度 = 慢慢加速 -> 匀速走 -> 慢慢减速，是所有伺服的标准走法。
"""
import math

import numpy as np

from ik import ik_solve, pick_nearest


def _plan(L, vmax, amax):
    """给距离 L、最大速度、最大加速度，算出加速段/匀速段时间与峰值速度。"""
    if L <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    if L >= vmax * vmax / amax:          # 够长，能跑到匀速
        ta = vmax / amax
        tb = (L - vmax * vmax / amax) / vmax
        return ta, tb, vmax, 2 * ta + tb
    ta = math.sqrt(L / amax)             # 太短，只能跑到三角形
    return ta, 0.0, amax * ta, 2 * ta


def _s(t, L, vmax, amax, ta, tb):
    """第 t 秒时走了总路程的百分之几。"""
    if t <= 0.0:
        return 0.0
    if t < ta:
        return 0.5 * amax * t * t / L
    if t < ta + tb:
        return (0.5 * amax * ta * ta + vmax * (t - ta)) / L
    if t < 2 * ta + tb:
        td = t - ta - tb
        return (0.5 * amax * ta * ta + vmax * tb + vmax * td - 0.5 * amax * td * td) / L
    return 1.0


def joint_traj(q0, q1, vmax, amax, dt):
    """关节空间梯形速度。vmax/amax 按"位移最大的那个轴"算，其它轴等比例。

    返回 (ts, qs)：时间列表 + 每帧的 6 个关节角。
    """
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = q1 - q0
    L = float(np.max(np.abs(d)))
    ta, tb, v, T = _plan(L, vmax, amax)
    n = int(math.ceil(T / dt)) + 1
    ts, qs = [], []
    for k in range(n):
        t = min(k * dt, T)
        ts.append(t)
        qs.append(q0 + _s(t, L, v, amax, ta, tb) * d)
    return ts, qs


def slerp(R0, R1, s):
    """两个旋转矩阵之间按比例 s 平滑过渡（绕固定轴匀速转）。"""
    Rrel = R0.T @ R1
    c = max(-1.0, min(1.0, (np.trace(Rrel) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return R0.copy()
    ax = np.array([Rrel[2, 1] - Rrel[1, 2],
                   Rrel[0, 2] - Rrel[2, 0],
                   Rrel[1, 0] - Rrel[0, 1]]) / (2.0 * math.sin(ang))
    K = np.array([[0.0, -ax[2], ax[1]],
                  [ax[2], 0.0, -ax[0]],
                  [-ax[1], ax[0], 0.0]])
    return R0 @ (np.eye(3) + math.sin(ang * s) * K + (1.0 - math.cos(ang * s)) * (K @ K))


def line_traj(T0, T1, vmax, amax, dt, q_ref=None, q_limit=None):
    """笛卡尔直线：位置走直线、姿态平滑转，每个点都逆解一次。

    返回 (ts, qs, err)；某点解不出来时 qs 为 None，err 说明卡在第几点。
    为什么每个点都要逆解：电机只认关节角，不认 xyz。
    """
    T0, T1 = np.asarray(T0, float), np.asarray(T1, float)
    p0, p1 = T0[:3, 3], T1[:3, 3]
    L = float(np.linalg.norm(p1 - p0))
    ta, tb, v, T = _plan(L, vmax, amax)
    n = int(math.ceil(T / dt)) + 1
    ts, qs = [], []
    ref = q_ref
    for k in range(n):
        t = min(k * dt, T)
        s = _s(t, L, v, amax, ta, tb)
        Tt = np.eye(4)
        Tt[:3, 3] = p0 + s * (p1 - p0)
        Tt[:3, :3] = slerp(T0[:3, :3], T1[:3, :3], s)
        q = pick_nearest(ik_solve(Tt, ref), ref, q_limit)
        if q is None:
            where = Tt[:3, 3].round(1)
            return ts, None, f'第 {k} 点逆解失败（t={t:.3f}s，位置 {where}）——超出工作空间或关节限位'
        ts.append(t)
        qs.append(q)
        ref = q
    return ts, qs, None


if __name__ == '__main__':
    import numpy as np

    from config import DEG
    from ik import pose_error
    from kinematics import fkine

    T0 = fkine(np.zeros(6))
    T1 = T0.copy()
    T1[:3, 3] += np.array([0.0, 200.0, 0.0])      # 往 Y 方向平移 200mm

    ts, qs, err = line_traj(T0, T1, vmax=200.0, amax=1000.0, dt=0.005)
    if err:
        print('失败：', err)
    else:
        q0, q6 = qs[0], qs[-1]
        dq = np.abs(np.asarray(q6) - np.asarray(q0))
        dp, da = pose_error(fkine(q6), T1)
        print(f'规划点数 {len(qs)}，总时长 {ts[-1]:.3f}s')
        print(f'各轴总转角(deg) {np.degrees(dq).round(2)}')
        print(f'末端误差 {dp:.2e} mm / {math.degrees(da):.2e} 度')
        print('最大单帧关节变化(deg)', round(float(np.degrees(np.max(np.abs(np.diff(np.array(qs), axis=0))))), 4))
