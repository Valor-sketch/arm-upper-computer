"""安全层：所有要发给主站的关节角，必须先过这里。

三道闸（从松到紧）：

1. 数值闸   —— 必须是 6 个数，且都是有限值（NaN / inf 直接拒）
2. 限位闸   —— 每个关节必须落在自己的软限位内；超了【整帧不发】，主站保持上一目标
3. 速率闸   —— 相邻两帧的跳变按最大角速度"削"掉，不准一帧跳几十度

为什么第 2 道是"拒绝"而不是"夹住"：
    夹住会让人以为"机械臂去了我要的地方"，其实差一大截。
    拒绝 + 红字，人立刻知道这组解不能用。

为什么第 3 道是"削"而不是"拒绝"：
    你拖滑块、点"换一组解"、点"回默认位姿"，本来就是一步到位。
    拒绝等于按钮坏了。

**这里刻意没有"跳变就锁死"这道闸**（第五阶段第一版有，实测被砍掉）：
    PC 端分不清"用户点了换解"和"程序算错了"，两者都表现为目标突然跳很远。
    锁死会在正常操作时误触发，用户只会觉得程序坏了。
    而"每帧不超过 MAX_QD_DPS / SEND_HZ"这一条，保证的是
    **我们发出去的目标轨迹不超速**（不是机械臂的实际速度——那取决于主站跟不跟得上）。
    会不会撞，取决于主站的软限位和轨迹规划——那是下位机的责任，不是这里的。
    所以跳变超过 STEP_HARD_DEG 时只做两件事：仍然削、并且明确告诉人
    "目标突变 X°，将以最大速度前往（约 Y 秒）"。
"""
import math

from config import DEG, Q_LIMIT

# 单关节最大角速度（deg/s）。500mm 臂、末端 400mm 处约 0.63 m/s。
# 这个数等真机确认电机能力后再调；现在取保守值。
MAX_QD_DPS = 90.0

# 一帧最多允许多少度（按 MAX_QD_DPS 和 200 Hz 算：90/200 = 0.45）
SEND_HZ = 200.0
STEP_LIMIT_DEG = MAX_QD_DPS / SEND_HZ

# 一帧跳超过这个角度，就认为"跨度很大"，界面要明确告诉人要走多久。
# 注意：这只是一个"提示阈值"，不是拦截阈值 —— 见文件头的说明。
STEP_HARD_DEG = 15.0


class Verdict:
    """一次检查的结论。用简单对象，方便在界面上直接读。"""

    def __init__(self, ok, reason='', q=None, limited=False):
        self.ok = ok
        self.reason = reason
        self.q = q                 # 真正可以发出去的值（可能被削过）
        self.limited = limited     # True = 这一帧被限速削过

    def __repr__(self):
        return f'Verdict(ok={self.ok}, limited={self.limited}, reason={self.reason!r})'


def _finite6(q):
    try:
        v = [float(x) for x in q]
    except (TypeError, ValueError):
        return None
    if len(v) != 6 or not all(math.isfinite(x) for x in v):
        return None
    return v


def out_of_limit(q_rad):
    """返回第一个超限关节的说明；都合规返回 None。"""
    for i in range(6):
        d = q_rad[i] / DEG
        lo, hi = Q_LIMIT[i]
        if d < lo or d > hi:
            return f'关节{jname(i)}={d:.1f}° 超出软限位 [{lo:.0f}, {hi:.0f}]'
    return None


def clamp_limit(q_rad):
    """把姿态夹进软限位，返回 (夹过的姿态, 是否被夹过)。

    用在"刚连上"的那一刻：如果当前这组解是超限的，直接拿它当首帧目标会触发限位闸，
    而这时的上一帧还什么都不存在（`_sent` 为 None），结果是一帧都发不出去，
    界面永远停在"等主站第一帧"。夹一下就能正常建链。
    """
    v = _finite6(q_rad)
    if v is None:
        return [0.0] * 6, True
    out, changed = [], False
    for i in range(6):
        d = v[i] / DEG
        lo, hi = Q_LIMIT[i]
        dc = min(max(d, lo), hi)
        if dc != d:
            changed = True
        out.append(dc * DEG)
    return out, changed


JNAME = ['1', '2', '3', '4', '5', '6']


def jname(i):
    return JNAME[i]


class Guard:
    """有状态的闸门：它记得"上一次真正发出去的是什么"，才能算跳变。"""

    def __init__(self, step_limit_deg=STEP_LIMIT_DEG, hard_deg=STEP_HARD_DEG):
        self.step_limit = step_limit_deg
        self.hard = hard_deg
        self.last = None            # 上一次真正下发的 6 个 rad
        self.hold_reason = ''       # 为什么现在停着不发

    def reset(self, q0=None):
        # 基准必须自己校验一遍：如果这里进了 NaN，后面每一帧的 jump 都是 NaN，
        # NaN 比不过阈值就会一路走"削"的分支，把 NaN 原样发出去。
        v = None if q0 is None else _finite6(q0)
        self.last = v
        self.hold_reason = ''

    def filter(self, q_target):
        """q_target: 6 个 rad。返回 Verdict。"""
        q = _finite6(q_target)
        if q is None:
            self.hold_reason = '关节角不是 6 个有限数'
            return Verdict(False, self.hold_reason)

        bad = out_of_limit(q)
        if bad:
            self.hold_reason = bad + '，已停止下发'
            return Verdict(False, self.hold_reason)

        if self.last is None:                  # 第一帧：不削，但要记下来
            self.last = list(q)
            self.hold_reason = ''
            return Verdict(True, '', q)

        # 跳变有多大（deg）
        jump = max(abs(q[i] - self.last[i]) / DEG for i in range(6))

        if jump <= self.step_limit:
            self.last = list(q)
            self.hold_reason = ''
            return Verdict(True, '', q)

        # 按上限削：把最大那个关节压到 step_limit，其余按比例
        k = self.step_limit / jump
        lim = [self.last[i] + (q[i] - self.last[i]) * k for i in range(6)]

        # 削完再验一次。k 如果因为浮点意外变成 NaN/inf，这里能拦住，
        # 不至于把坏值当成"正常下发"放出去。
        if _finite6(lim) is None:
            self.hold_reason = '限速计算得到非有限值，已停止下发'
            return Verdict(False, self.hold_reason)

        self.last = list(lim)

        if jump > self.hard:
            secs = jump / (self.step_limit * SEND_HZ)
            self.hold_reason = f'目标还差 {jump:.0f}°，以最大速度前往（约 {secs:.1f} 秒）'
        else:
            self.hold_reason = ''
        return Verdict(True, self.hold_reason, lim, limited=True)
