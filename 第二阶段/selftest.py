"""第二阶段自检：正解 -> 逆解 -> 正解 闭环。全过才算 V0.2 数学内核完成。"""
import math
import random

import numpy as np

from config import DEG, Q_LIMIT, HOME_XYZ
from ik import ik_solve, pick_nearest, pose_error
from kinematics import fkine

random.seed(0)
fails = 0


def head(t):
    print('\n' + t)


head('[1] 正解基准：q=0 应到 (220, 0, 400)')
p = fkine(np.zeros(6))[:3, 3]
e = float(np.linalg.norm(p - np.array(HOME_XYZ)))
print(f'    末端 {p.round(3)} mm，误差 {e:.9f} mm')
ok = e < 1e-6
print('    ' + ('通过' if ok else '失败'))
fails += 0 if ok else 1

head('[2] 随机 2000 组姿态：正解 -> 逆解，能否找回原来的角度')
N = 2000
worst_q = 0.0
worst_pose = 0.0
dist = {}
bad = 0
for _ in range(N):
    q = [random.uniform(*Q_LIMIT[i]) * DEG for i in range(6)]
    T = fkine(q)
    sols = ik_solve(T, q)
    dist[len(sols)] = dist.get(len(sols), 0) + 1
    if not sols:
        bad += 1
        continue
    dq = min(max(abs(math.atan2(math.sin(s[i] - q[i]), math.cos(s[i] - q[i])))
                 for i in range(6)) for s in sols)
    dp, da = pose_error(fkine(pick_nearest(sols, q)), T)
    worst_q = max(worst_q, dq)
    worst_pose = max(worst_pose, dp, da * 1000.0)
print(f'    无解 {bad} 组；最大关节误差 {worst_q:.2e} rad；最大位姿误差 {worst_pose:.2e}')
print(f'    解数量分布 {dict(sorted(dist.items()))}')
ok = bad == 0 and worst_q < 1e-6
print('    ' + ('通过' if ok else '失败'))
fails += 0 if ok else 1

head('[3] 不可达点应返回 0 组解')
T = np.eye(4)
T[:3, 3] = (2000.0, 0.0, 0.0)
n = len(ik_solve(T))
print(f'    (2000, 0, 0) -> {n} 组解')
ok = n == 0
print('    ' + ('通过' if ok else '失败'))
fails += 0 if ok else 1

head('[4] 全部 8 组解各自代入正解，都应回到同一个位姿')
q0 = [20 * DEG, -30 * DEG, 40 * DEG, 10 * DEG, 50 * DEG, 5 * DEG]
T0 = fkine(q0)
sols = ik_solve(T0, q0)
worst = 0.0
for s in sols:
    dp, da = pose_error(fkine(s), T0)
    worst = max(worst, dp, da * 1000.0)
print(f'    共 {len(sols)} 组解，最大反算误差 {worst:.2e}')
ok = len(sols) == 8 and worst < 1e-6
print('    ' + ('通过' if ok else '失败'))
fails += 0 if ok else 1

print('\n' + '=' * 46)
print('自检结果：' + ('全部通过' if fails == 0 else f'{fails} 项失败'))
print('=' * 46)
raise SystemExit(0 if fails == 0 else 1)
