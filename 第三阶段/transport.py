"""收发层：后台线程收帧、拆包、维护最新状态与掉线判定。"""
import threading
import time

import protocol as P


class Transport:
    def __init__(self, link, on_state=None, on_event=None):
        self.link = link
        self.on_state = on_state
        self.on_event = on_event

        self.parser = P.FrameParser()
        self.latest = None          # 最新一帧 STATE 解出来的 dict
        self.last_rx = 0.0          # 最后一次收到 STATE 的时刻
        self.n_tx = 0
        self.n_rx = 0
        self.n_state = 0            # 其中真正是 STATE 帧的个数
        self.rx_error = None        # 收线程异常退出时记在这里，界面要显示出来
        self.seq = 0
        self._t0 = time.monotonic()

        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    # ---------- 内部 ----------
    def _run(self):
        while not self._stop.is_set():
            try:
                data = self.link.read(4096)
            except Exception as e:
                self.rx_error = f'收线程停止：{e}'
                break
            if not data:
                continue
            for ftype, payload in self.parser.feed(data):
                self.n_rx += 1
                if ftype == P.TYPE_STATE:
                    try:
                        st = P.unpack_state(payload)
                    except Exception:
                        continue
                    self.n_state += 1
                    self.last_rx = time.monotonic()
                    self.latest = st
                    if self.on_state:
                        self.on_state(st)
                elif ftype == P.TYPE_EVENT and self.on_event:
                    self.on_event(P.unpack_event(payload))

    # ---------- 发送 ----------
    def _now_us(self):
        return int((time.monotonic() - self._t0) * 1e6) & 0xFFFFFFFF

    def send_cmd(self, q_rad, qd_rad_s=None, cur_lim=None, mode=P.MODE_STREAM,
                 flags=0, t_us=None):
        # 注意：不能用 `qd_rad_s or [...]`，传 numpy 数组会抛"truth value ambiguous"
        if qd_rad_s is None:
            qd_rad_s = [0.0] * 6
        if cur_lim is None:
            cur_lim = [3.0] * 6
        self.seq = (self.seq + 1) & 0xFFFF
        frame = P.pack_cmd(q_rad, qd_rad_s, cur_lim, mode=mode, flags=flags,
                           seq=self.seq, t_us=self._now_us() if t_us is None else t_us)
        self.link.write(frame)
        self.n_tx += 1
        return self.seq

    def send_traj(self, pts_rad, dt_us, t0_us=0):
        self.link.write(P.pack_traj(t0_us, dt_us, pts_rad))
        self.n_tx += 1

    # ---------- 状态 ----------
    def is_alive(self, timeout_ms=100):
        return self.last_rx > 0 and (time.monotonic() - self.last_rx) * 1000 < timeout_ms

    def rx_age_ms(self):
        """距上一次收到 STATE 多少毫秒；一帧都没收到过返回 None。"""
        if self.last_rx <= 0:
            return None
        return (time.monotonic() - self.last_rx) * 1000.0

    def close(self):
        self._stop.set()
        self._th.join(timeout=0.5)
        self.link.close()
