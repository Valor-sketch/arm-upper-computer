"""正运动学。标准 DH (distal)：T = Rz(theta) * Tz(d) * Tx(a) * Rx(alpha)"""

import numpy as np

from config import DH, DEG, HOME_XYZ


def dh_matrix(alpha_deg, a, d, theta):
    """单节 4x4 齐次变换"""
    ca, sa = np.cos(alpha_deg * DEG), np.sin(alpha_deg * DEG)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fkine(q):
    """6 个关节角(rad) -> 4x4"""
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_matrix(*DH[i], q[i])
    return T


def joint_points(q):
    """6 个关节角(rad) -> (7,3) 各关节坐标，画骨架用"""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh_matrix(*DH[i], q[i])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


if __name__ == "__main__":
    tip = joint_points(np.zeros(6))[-1]
    err = float(np.linalg.norm(tip - np.array(HOME_XYZ)))
    print(f"q=0 末端 = {np.round(tip, 3)} mm, 期望 {HOME_XYZ}, 误差 {err:.6f}")
    print("自检:", "通过" if err < 1e-6 else "失败 —— 检查 DH 约定是否用错")
