"""安全层 + 状态机的自测。不需要硬件，纯逻辑。

跑法：python test_safety.py
"""
import math

import _paths  # noqa: F401

from config import DEG, Q_LIMIT
from safety import Guard, out_of_limit, STEP_LIMIT_DEG
from state_machine import (DISCONNECTED, FAULT, HOLDING, LINK_UP, MOVING,
                           READY, Monitor)

n_ok = 0
n_bad = 0


def chk(name, cond, extra=''):
    global n_ok, n_bad
    if cond:
        n_ok += 1
        print(f'  [OK]  {name}')
    else:
        n_bad += 1
        print(f'  [X]   {name}  {extra}')


def rad(*deg):
    return [d * DEG for d in deg]


print('=== 1. 限位闸 ===')
chk('全零在限位内', out_of_limit(rad(0, 0, 0, 0, 0, 0)) is None)
chk('J2 超下限被抓到', out_of_limit(rad(0, -100, 0, 0, 0, 0)) is not None)
chk('J5 超上限被抓到', out_of_limit(rad(0, 0, 0, 0, 130, 0)) is not None)
msg = out_of_limit(rad(0, -100, 0, 0, 0, 0)) or ''
chk('提示里有关节名和范围', '关节2' in msg and '-90' in msg, msg)

g = Guard()
v = g.filter(rad(0, 0, 0, 0, 0, 0))
chk('合规目标放行', v.ok and not v.limited)
v = g.filter(rad(0, -100, 0, 0, 0, 0))
chk('超限目标被拒', not v.ok)
chk('拒收时给了理由', '超出软限位' in v.reason, v.reason)

print()
print('=== 2. 数值闸 ===')
g = Guard()
chk('NaN 被拒', not g.filter([float('nan')] * 6).ok)
chk('inf 被拒', not g.filter([float('inf')] * 6).ok)
chk('只有 5 个被拒', not g.filter([0.0] * 5).ok)
chk('字符串被拒而不是崩', not g.filter(['a'] * 6).ok)

print()
print('=== 3. 速率闸（削，不是拒） ===')
g = Guard()
g.filter(rad(0, 0, 0, 0, 0, 0))
v = g.filter(rad(9, 0, 0, 0, 0, 0))          # 一次 9 度
chk('大跳变被接受（不是拒）', v.ok)
chk('大跳变被削到一帧上限', abs(v.q[0] / DEG - STEP_LIMIT_DEG) < 1e-9,
    f'实际 {v.q[0] / DEG:.3f}° 上限 {STEP_LIMIT_DEG:.3f}°')
chk('被削的帧有 limited 标记', v.limited)
chk('其余关节按同比例削',
    abs(v.q[1] / DEG) < 1e-12)

g = Guard()
g.filter(rad(0, 0, 0, 0, 0, 0))
v = g.filter(rad(0.2, -0.1, 0, 0, 0, 0))     # 小于一帧上限
chk('小步长原样通过', v.ok and not v.limited)
chk('小步长数值没被改', abs(v.q[0] / DEG - 0.2) < 1e-12)

print()
print('=== 4. 速率闸（大跳变被削，不锁死） ===')
g = Guard()
g.filter(rad(0, 0, 0, 0, 0, 0))
v = g.filter(rad(40, 0, 0, 0, 0, 0))         # 一帧 40 度
chk('大跳变仍然发，只是被削', v.ok)
chk('被标记 limited', v.limited)
chk('削到每帧上限内', abs(v.q[0] / DEG - 0.45) < 1e-9, f'{v.q[0] / DEG:.3f}°')
chk('理由里说明要走多久', '秒' in v.reason, v.reason)
v2 = g.filter(rad(40, 0, 0, 0, 0, 0))
chk('下一帧继续朝目标走', v2.ok and v2.q[0] > v.q[0])
g.reset(rad(0, 0, 0, 0, 0, 0))
chk('reset 后小步不削', not g.filter(rad(0.2, 0, 0, 0, 0, 0)).limited)

print()
print('=== 5. 状态机 ===')
m = Monitor(timeout_ms=100)
h = m.feed(None)
chk('没连接 -> DISCONNECTED', h.state == DISCONNECTED)
chk('没连接时不许发', not h.ok_to_send)

snap = {'alive': True, 'state': 'READY', 'seq_echo': 1, 'error': None, 'err': 0}
h = m.feed(snap, now=1000.0)
chk('第一帧 STATE 之后进 READY', h.state == READY, h.state)
chk('READY 允许发', h.ok_to_send)

snap2 = dict(snap, state='MOVING')
h = m.feed(snap2, now=1000.05)
chk('主站 MOVING -> MOVING', h.state == MOVING)
chk('MOVING 允许发', h.ok_to_send)

h = m.feed(snap2, now=1000.06, holding=True, hold_reason='当前这组超限')
chk('主动停发 -> HOLDING', h.state == HOLDING)
chk('HOLDING 不许发', not h.ok_to_send)
chk('HOLDING 带上理由', '超限' in h.reason, h.reason)

h = m.feed(dict(snap2, alive=False, age_ms=150.0), now=1000.5)   # 主站 150 ms 没说话
chk('看门狗超时 -> FAULT', h.state == FAULT, h.state)
chk('FAULT 不许发', not h.ok_to_send)
chk('FAULT 理由是看门狗', '看门狗' in h.reason, h.reason)
chk('age_ms 直接透传（不自己再计时）', h.age_ms == 150.0, h.age_ms)
chk('原因里带上真实毫秒数', '150' in h.reason, h.reason)

m.reset()
snap_err = dict(snap, error='发送线程停止：串口已关闭')
h = m.feed(snap_err, now=2000.0)
chk('线程错误 -> FAULT', h.state == FAULT)
chk('理由引用线程错误', '串口已关闭' in h.reason, h.reason)

m.reset()
snap_f = dict(snap, state='FAULT')
h = m.feed(snap_f, now=3000.0)
chk('主站报故障 -> FAULT', h.state == FAULT)
chk('理由引用主站故障', '主站报 FAULT' in h.reason, h.reason)

m.reset()
h = m.feed({'alive': False, 'state': None, 'seq_echo': None, 'error': None}, now=4000.0)
chk('连着但还没收到帧 -> LINK_UP', h.state == LINK_UP, h.state)
chk('LINK_UP 允许发（主站要靠 CMD 才能动）', h.ok_to_send)

# ---------------- 回归：三个真跑才发现的坑 ----------------
print()
print('--- 回归：连接时的死锁 / NaN 基准 / 闸抛异常 ---')

from safety import clamp_limit          # noqa: E402

q_in, ch = clamp_limit(rad(0, -179.6, 0, 0, 0, 0))
chk('超限姿态会被夹进软限位', ch and q_in[1] / DEG == Q_LIMIT[1][0], f'{q_in[1] / DEG:.1f}')
q_in2, ch2 = clamp_limit(rad(0, 30, 0, 0, 0, 0))
chk('合法姿态原样返回', (not ch2) and q_in2[1] == 30 * DEG)

g4 = Guard()
g4.reset([float('nan')] * 6)            # 基准被污染
v4 = g4.filter(rad(0, 0, 0, 0, 0, 0))
chk('NaN 基准不会把 NaN 漏出去', v4.ok and all(abs(x) < 1e-9 for x in v4.q))

import time                             # noqa: E402

from session import Session             # noqa: E402


def _boom(q):
    raise RuntimeError('闸炸了')


s4 = Session(None, filter_fn=_boom).start(rad(0, 0, 0, 0, 0, 0))
time.sleep(0.25)
sn4 = s4.snapshot()
s4.close()
chk('闸抛异常时发送线程不是静默死', '闸炸了' in (sn4['error'] or ''), sn4['error'])

g5 = Guard()
g5.reset(q_in)
s5 = Session(None, filter_fn=g5.filter).start(q_in)   # 从超限姿态连接
time.sleep(0.3)
sn5 = s5.snapshot()
s5.close()
chk('从超限姿态连接也能建链（不再一帧都发不出）', sn5['sent'] > 10, f"sent={sn5['sent']}")

print()
print('=' * 46)
if n_bad == 0:
    print(f'通过 {n_ok} 项')
    print('[OK] 全部通过')
else:
    print(f'通过 {n_ok} 项，失败 {n_bad} 项')
    print('[X]  有失败')
print('=' * 46)
