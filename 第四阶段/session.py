"""一次连接。两种来源：真串口（ESP32 / USB 转串口）或内存假主站。

对界面来说两者没有区别——所以没有硬件也能把界面做完。
发：200 Hz 后台线程；收：Transport 自己的线程。
"""
import math
import threading
import time

import _paths  # noqa: F401  把第二、第三阶段加进路径

import link as L
from fake_master import FakeMaster
from transport import Transport

SEND_HZ = 200
STATE_HZ = 50           # 主站回 STATE 的频率：显示 16 Hz、看门狗 100+ ms，50 Hz 很够
STATE_NAMES = {0: 'IDLE', 1: 'READY', 2: 'MOVING', 3: 'FAULT'}
# 看门狗：50 Hz 下 150 ms = 连续丢 7~8 帧才判掉线。取 100 ms 的话丢 4 帧就误报，
# WiFi 偶尔抖 50 ms 就够了——所以不是越小越好。
ALIVE_MS = 150


class Session:
    def __init__(self, port=None, baud=921600, filter_fn=None):
        self.port = port
        self.baud = baud
        if port is None:                       # 假主站
            pa, pb = L.pipe_pair()
            self.master = FakeMaster(pb, follow_rate_dps=150, state_hz=STATE_HZ).start()
            self.link = pa
        else:                                  # 真串口
            self.master = None
            self.link = L.SerialLink(port, baud)
        self.tp = Transport(self.link)

        self.n_sent = 0
        self._target = None                    # 未设置前一帧都不发
        self._sent = None                      # 上一次真正发出去的值
        self._filter = filter_fn               # 每帧都要过的闸（安全层）
        self.last_verdict = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.tx_error = None
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self, q0_rad=None):
        """q0_rad：第一帧要发的目标。给了才启动发送线程。

        不先设目标就启动，会先发出若干帧"全零关节角"——真机会朝零位全速运动。
        """
        if q0_rad is not None:
            self.set_target(q0_rad)
        elif self._target is None:
            raise ValueError('start() 必须先给 q0_rad，否则首帧目标是零位')
        self._th.start()
        return self

    def set_target(self, q_rad):
        q = [float(v) for v in q_rad]
        if len(q) != 6:
            raise ValueError(f'关节角要有 6 个，收到 {len(q)} 个')
        if not all(math.isfinite(v) for v in q):
            raise ValueError('关节角里有 NaN 或 inf，拒绝下发')
        with self._lock:
            self._target = q

    def freeze_target(self):
        """把目标钉在当前已下发的位置上（故障时用）。

        没有这一步的话，看门狗判了 FAULT，发送线程还在朝"用户最后设的那个目标"
        一步步走过去——机械臂会在出事之后继续动。这里让目标就地停住，
        但**继续发帧**，这样主站不会因为收不到 CMD 而再触发它自己的看门狗。
        """
        with self._lock:
            if self._sent is not None:
                self._target = list(self._sent)

    def _loop(self):
        period = 1.0 / SEND_HZ
        nxt = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                q = self._target
            if q is None:
                time.sleep(period)
                continue

            # 闸必须在这里、按发送节拍跑。放在界面的滑块回调里是错的：
            # 用户不动滑块就不回调，"削一步"只会发生一次，机械臂走到 0.45° 就停住。
            try:
                q_send = q
                if self._filter is not None:
                    v = self._filter(q)
                    self.last_verdict = v
                    if v.ok:
                        q_send = v.q
                    else:                          # 不发新目标，但继续发上一帧（保持心跳）
                        q_send = self._sent
                        if q_send is None:
                            time.sleep(period)
                            continue
                self.tp.send_cmd(q_send)
            except Exception as e:
                # 闸自己抛异常也要算"发送线程死了"，不能静默退出——
                # 否则界面只会看到一个莫名其妙的看门狗超时。
                self.tx_error = f'发送线程停止：{e}'
                break
            self._sent = q_send
            self.n_sent += 1
            nxt += period
            gap = nxt - time.monotonic()
            if gap > 0:
                time.sleep(gap)
            else:
                nxt = time.monotonic()

    def snapshot(self):
        st = self.tp.latest
        v = self.last_verdict
        return {
            'alive': self.tp.is_alive(ALIVE_MS),
            'age_ms': self.tp.rx_age_ms(),          # 唯一真相：距上一帧 STATE 多久
            'sent': self.n_sent,
            'rx': self.tp.n_state,
            'crc': self.tp.parser.n_crc_err,
            'garbage': self.tp.parser.n_garbage,
            'seq_echo': st['seq'] if st else None,
            'state': STATE_NAMES.get(st['state'], '?') if st else '--',
            'err': st['err'] if st else None,
            'q_actual_rad': st['q_rad'] if st else None,
            'error': self.tx_error or self.tp.rx_error,
            'limited': bool(v.limited) if v else False,
            'hold': '' if (v is None or v.ok) else v.reason,
            'notice': v.reason if (v is not None and v.ok) else '',
        }

    def close(self):
        self._stop.set()
        if self._th.ident is not None:         # start() 没调用过就不能 join
            self._th.join(timeout=0.5)
        self.tp.close()
        if self.master:
            self.master.stop()
