"""一次连接。两种来源：真串口（ESP32 / USB 转串口）或内存假主站。

对界面来说两者没有区别——所以没有硬件也能把界面做完。
发：200 Hz 后台线程；收：Transport 自己的线程。
"""
import threading
import time

import _paths  # noqa: F401  把第二、第三阶段加进路径

import link as L
from fake_master import FakeMaster
from transport import Transport

SEND_HZ = 200
STATE_NAMES = {0: 'IDLE', 1: 'READY', 2: 'MOVING', 3: 'FAULT'}


class Session:
    def __init__(self, port=None, baud=921600):
        self.port = port
        self.baud = baud
        if port is None:                       # 假主站
            pa, pb = L.pipe_pair()
            self.master = FakeMaster(pb, follow_rate_dps=150).start()
            self.link = pa
        else:                                  # 真串口
            self.master = None
            self.link = L.SerialLink(port, baud)
        self.tp = Transport(self.link)

        self.n_sent = 0
        self._target = [0.0] * 6
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._th.start()
        return self

    def set_target(self, q_rad):
        with self._lock:
            self._target = list(q_rad)

    def _loop(self):
        period = 1.0 / SEND_HZ
        nxt = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                q = self._target
            try:
                self.tp.send_cmd(q)
            except Exception:
                break
            self.n_sent += 1
            nxt += period
            gap = nxt - time.monotonic()
            if gap > 0:
                time.sleep(gap)
            else:
                nxt = time.monotonic()

    def snapshot(self):
        st = self.tp.latest
        return {
            'alive': self.tp.is_alive(200),
            'sent': self.n_sent,
            'rx': self.tp.n_rx,
            'crc': self.tp.parser.n_crc_err,
            'garbage': self.tp.parser.n_garbage,
            'seq_echo': st['seq'] if st else None,
            'state': STATE_NAMES.get(st['state'], '?') if st else '--',
            'q_actual_rad': st['q_rad'] if st else None,
        }

    def close(self):
        self._stop.set()
        self._th.join(timeout=0.5)
        self.tp.close()
        if self.master:
            self.master.stop()
