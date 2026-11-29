"""正运动学。标准 DH（distal）：T = Rz(theta)·Tz(d)·Tx(a)·Rx(alpha)"""
import numpy as np

from config import DH, DEG, HOME_XYZ


def dh_matrix(alpha_deg, a, d, theta):
    ca, sa = np.cos(alpha_deg * DEG), np.sin(alpha_deg * DEG)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fkine(q):
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_matrix(*DH[i], q[i])
    return T


def fkine_frames(q):
    """返回 [T01, T02, ..., T06]，逆解要用 T03。"""
    out = []
    T = np.eye(4)
    for i in range(6):
        T = T @ dh_matrix(*DH[i], q[i])
        out.append(T.copy())
    return out


def joint_points(q):
    """6 个角度(rad) -> (7,3) 关节点坐标，画骨架用"""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for i in range(6):
        T = T @ dh_matrix(*DH[i], q[i])
        pts.append(T[:3, 3].copy())
    return np.array(pts)


if __name__ == "__main__":
    p = joint_points(np.zeros(6))[-1]
    err = np.linalg.norm(p - np.array(HOME_XYZ))
    print(f"q=0 末端: {p.round(3)}  期望 {HOME_XYZ}  误差 {err:.6f} mm")
    print("自检", "通过" if err < 1e-6 else "失败")
