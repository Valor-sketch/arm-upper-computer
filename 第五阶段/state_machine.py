"""连接健康状态机 —— 界面顶上那一行字，就是这个状态机的输出。

    DISCONNECTED  没连
    LINK_UP       连上了，但还没收到第一帧 STATE（"它还没开口"）
    READY         收到 STATE，主站站在 IDLE / READY（不动）
    MOVING        收到 STATE，主站在 MOVING（正在跟随）
    HOLDING       链路是好的，但我们主动停发（超限 / 被突变闸锁住 / 手动暂停）
    FAULT         出事了：看门狗超时、收发线程死了、或主站自己报故障

    只有 READY / MOVING / LINK_UP 这三态允许下发。

看门狗（watchdog）到底是什么：
    主站每回一帧 STATE，就说明"我还活着"。
    连续 TIMEOUT 毫秒一帧都没来，就不再认为它活着 —— 立刻停止下发。
    注意：**停车这件事最终仍然是主站自己做的**（它 100ms 收不到 CMD 会减速停）。
    PC 这边停发，是"不要继续往一个可能已经死了的系统里塞目标"。
"""
import time

DISCONNECTED = 'DISCONNECTED'
LINK_UP = 'LINK_UP'
READY = 'READY'
MOVING = 'MOVING'
HOLDING = 'HOLDING'
FAULT = 'FAULT'

SEND_OK = (LINK_UP, READY, MOVING)

MASTER_FAULT = 3          # protocol 里的 FAULT
MASTER_STATE_NAME = {0: 'IDLE', 1: 'READY', 2: 'MOVING', 3: 'FAULT'}


class Health:
    def __init__(self, state, reason='', age_ms=None, master='--'):
        self.state = state
        self.reason = reason
        self.age_ms = age_ms
        self.master = master

    @property
    def ok_to_send(self):
        return self.state in SEND_OK

    @property
    def is_fault(self):
        return self.state == FAULT


class Monitor:
    def __init__(self, timeout_ms=150):
        """timeout_ms：多久没收到 STATE 判掉线。

        150 ms 是配着"主站 50 Hz 回 STATE"定的：连续丢 7~8 帧才报警。
        取 100 ms 的话丢 4 帧就误报，WiFi 偶尔抖一下 50 ms 就够了 —— 看门狗不是越小越好：
        误报一次，用户就会开始无视那个红字。
        """
        self.timeout_ms = timeout_ms
        self.last_ok = None
        self.seen = False          # 有没有收到过第一帧 STATE
        self.state = DISCONNECTED
        self.reason = ''
        self._t0 = time.monotonic()

    def reset(self):
        self.last_ok = None
        self.seen = False
        self.state = DISCONNECTED
        self.reason = ''

    def feed(self, snap, now=None, holding=False, hold_reason=''):
        """snap: session.snapshot() 的返回值；None 表示没连接。"""
        now = time.monotonic() if now is None else now

        if snap is None:
            self.state = DISCONNECTED
            self.reason = ''
            return Health(DISCONNECTED, '未连接')

        # age_ms 直接取传输层算好的值（Transport.last_rx，唯一真相）。
        # 这里**不自己再计时**——否则会和传输层的 100 ms 窗口叠成 200 ms，
        # 主站已经死了却还要多等一倍时间才报。
        age_ms = snap.get('age_ms')
        if age_ms is None and snap.get('alive'):
            age_ms = 0.0
        if age_ms is not None:
            self.seen = True
            self.last_ok = now

        master = snap.get('state') or '--'

        # 1) 收发线程自己死了 —— 最先报告，因为它是根因
        if snap.get('error'):
            self.state = FAULT
            self.reason = snap['error']
            return Health(FAULT, self.reason, age_ms, master)

        # 2) 主站自己报故障
        if master == 'FAULT':
            self.state = FAULT
            self.reason = '主站报 FAULT（err=%s）' % snap.get('err', '?')
            return Health(FAULT, self.reason, age_ms, master)

        # 3) 还没收到过第一帧
        if not self.seen:
            self.state = LINK_UP
            return Health(LINK_UP, '已连接，等主站第一帧', age_ms, master)

        # 4) 看门狗：连续 timeout 没收到 STATE
        if age_ms is None:
            self.state = FAULT
            self.reason = f'看门狗超时：超过 {self.timeout_ms} ms 没收到 STATE'
            return Health(FAULT, self.reason, None, master)
        if age_ms > self.timeout_ms:
            self.state = FAULT
            self.reason = f'看门狗超时：{age_ms:.0f} ms 没收到 STATE'
            return Health(FAULT, self.reason, age_ms, master)

        # 5) 我们主动停发
        if holding:
            self.state = HOLDING
            self.reason = hold_reason or '已暂停下发'
            return Health(HOLDING, self.reason, age_ms, master)

        # 6) 正常
        self.state = MOVING if master == 'MOVING' else READY
        self.reason = ''
        return Health(self.state, '', age_ms, master)
