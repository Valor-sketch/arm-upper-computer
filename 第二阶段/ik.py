"""逆运动学：6R 球腕解析解，最多 8 组。

两步：
  1) 末端退回腕心 W = p - d6·R[:,2]，用 θ1/θ2/θ3 解腕心（平面二连杆）
  2) 用 M = R03ᵀ·R 解腕部三轴（等价于 Z–Y–Z 欧拉分解）
"""
import math

import numpy as np

from config import DH
from kinematics import fkine, fkine_frames

D1 = DH[0][2]        # 120
A2 = DH[1][1]        # 220
D4 = DH[3][2]        # 200
D6 = DH[5][2]        # 80

C3_K = A2 * A2 + D4 * D4      # 88400
C3_M = 2.0 * A2 * D4          # 88000


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def pose_error(T1, T2):
    """返回 (位置误差 mm, 姿态误差 rad)"""
    T1, T2 = np.asarray(T1, float), np.asarray(T2, float)
    dp = float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))
    Rr = T1[:3, :3].T @ T2[:3, :3]
    c = max(-1.0, min(1.0, (np.trace(Rr) - 1.0) / 2.0))
    return dp, math.acos(c)


def ik_solve(T, q_ref=None, check=True):
    """T: 4x4 目标位姿（末端在 base 系）。

    返回：可达解列表，每组是 6 个 rad。顺序固定（枚举顺序），方便界面"换一组解"。
    """
    T = np.asarray(T, float)
    R, p = T[:3, :3], T[:3, 3]

    W = p - D6 * R[:, 2]                  # 腕心
    wx, wy, wz = W
    Wr = math.hypot(wx, wy)
    vz = wz - D1                          # 相对肩关节高度

    out = []
    for u_sign in (1.0, -1.0):            # 肩部两种构型（u = 腕心到 z 轴的水平距离，可为负）
        u = u_sign * Wr
        s3 = (C3_K - (u * u + vz * vz)) / C3_M
        if abs(s3) > 1.0 + 1e-9:          # 够不着
            continue
        s3 = max(-1.0, min(1.0, s3))
        c3 = math.sqrt(max(0.0, 1.0 - s3 * s3))
        t1 = math.atan2(wy, wx) if u > 0 else math.atan2(-wy, -wx)

        for sgn3 in (1.0, -1.0):          # 肘部两种构型
            t3 = math.atan2(s3, sgn3 * c3)
            t2 = math.atan2(vz, u) - math.atan2(D4 * sgn3 * c3, A2 - D4 * s3)
            q_arm = [_wrap(t1), _wrap(t2), _wrap(t3)]

            R03 = fkine_frames(q_arm + [0.0, 0.0, 0.0])[2][:3, :3]
            M = R03.T @ R
            c5 = max(-1.0, min(1.0, M[2, 2]))
            s5 = math.sqrt(max(0.0, 1.0 - c5 * c5))

            for sgn5 in (1.0, -1.0):      # 腕部两种构型
                s5v = sgn5 * s5
                t5 = math.atan2(s5v, c5)
                if s5 < 1e-12:            # 腕奇异：θ4 自由，用 q_ref 兜底
                    t4 = q_ref[3] if q_ref is not None else 0.0
                    t6 = _wrap(math.atan2(M[1, 0], M[0, 0]) - t4)
                elif s5v > 0:
                    t4 = math.atan2(-M[1, 2], -M[0, 2])
                    t6 = math.atan2(-M[2, 1], M[2, 0])
                else:
                    t4 = math.atan2(M[1, 2], M[0, 2])
                    t6 = math.atan2(M[2, 1], -M[2, 0])

                q = q_arm + [_wrap(t4), _wrap(t5), _wrap(t6)]
                if check:                  # 每组都用正解反算验证，错的直接丢
                    dp, da = pose_error(fkine(q), T)
                    if dp > 1e-4 or da > 1e-4:
                        continue
                if not any(_same(q, r) for r in out):
                    out.append(q)
    return out


def _same(a, b, tol=1e-9):
    return all(abs(_wrap(a[i] - b[i])) < tol for i in range(6))


def pick_nearest(sols, q_ref, q_limit=None):
    """挑离 q_ref 最近的一组；给了 q_limit 就只在没超限的解里挑。"""
    if not sols:
        return None
    cand = sols
    if q_limit:
        ok = [q for q in sols
              if all(q_limit[i][0] <= math.degrees(q[i]) <= q_limit[i][1] for i in range(6))]
        if ok:
            cand = ok
    if q_ref is None:
        return cand[0]
    best, bd = cand[0], 1e18
    for q in cand:
        d = max(abs(_wrap(q[i] - q_ref[i])) for i in range(6))
        if d < bd:
            best, bd = q, d
    return best
