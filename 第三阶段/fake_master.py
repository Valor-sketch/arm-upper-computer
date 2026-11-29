"""
假主站：还没有真固件时，用它在 PC 上扮演 H743。
收到 CMD 就回一帧 STATE，并可以故意制造各种故障（丢帧/坏字节/垃圾/延迟/静默）。

真机用法：  python fake_master.py --port COM5 --baud 921600
内存用法：  from fake_master import FakeMaster;  FakeMaster(link).start()
"""
import argparse
import random
import struct
import threading
import time

import link as L
import protocol as P


class FakeMaster:
    def __init__(self, link, drop_every=0, corrupt_every=0, garbage_every=0,
                 latency_ms=0.0, seed=1, follow_rate_dps=0.0, state_hz=0.0):
        self.link = link
        self.drop_every = drop_every
        self.corrupt_every = corrupt_every
        self.garbage_every = garbage_every
        self.latency_ms = latency_ms
        self.follow_rate_dps = follow_rate_dps   # >0 时实际角以这个速度追目标角
        # >0 时 STATE 按这个频率发（和 CMD 节奏解耦）；0 = 收到一帧 CMD 就回一帧
        self.state_hz = state_hz
        self._next_state_t = 0.0
        self.silent = False            # 置 True 模拟掉线
        self.rng = random.Random(seed)

        self.parser = P.FrameParser()
        self.q = [0.0] * 6             # 目标关节角（度）
        self.q_actual = [0.0] * 6      # 实际关节角（度），STATE 回传的是它
        self.qd = [0.0] * 6
        self._last_t = None
        self.mode = P.MODE_IDLE
        self.state = 0x00              # 0=IDLE 1=READY 2=MOVING 3=FAULT
        self.err = 0
        self.n_cmd = 0
        self.n_state = 0
        self.n_traj = 0
        self.traj = None
        self._t0 = time.monotonic()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th_state = None
        self._last_seq = 0

    # ---------- 控制 ----------
    def start(self):
        self._th.start()
        if self.state_hz > 0:
            # STATE 走自己的节拍，不等 CMD —— 这才是真固件该有的样子
            self._th_state = threading.Thread(target=self._state_loop, daemon=True)
            self._th_state.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=0.5)
        if self._th_state is not None:
            self._th_state.join(timeout=0.5)

    def _state_loop(self):
        period = 1.0 / self.state_hz
        nxt = time.monotonic()
        while not self._stop.is_set():
            nxt += period
            sleep = nxt - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            if self._stop.is_set():
                break
            self._reply(self._last_seq)

    # ---------- 主循环 ----------
    def _run(self):
        while not self._stop.is_set():
            try:
                data = self.link.read(4096)
            except Exception:
                break
            if not data:
                continue
            for ftype, payload in self.parser.feed(data):
                if ftype == P.TYPE_CMD:
                    self._on_cmd(payload)
                elif ftype == P.TYPE_TRAJ:
                    self._on_traj(payload)

    def _on_cmd(self, payload):
        d = P.unpack_cmd(payload)
        self.n_cmd += 1
        self.mode = d["mode"]
        self.q = d["q_deg"]
        self.qd = d["qd_deg"]
        self.state = 0x02 if d["mode"] != P.MODE_IDLE else 0x01
        self._follow()
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000.0)
        self._last_seq = d["seq"]
        if self.state_hz <= 0:
            # 老行为：收到一帧回一帧（test_link.py 的 1:1 断言靠它）
            self._reply(d["seq"])

    def _follow(self):
        """实际角按 follow_rate_dps 追目标角；为 0 时瞬间到位（等价旧行为）"""
        now = time.monotonic()
        dt = 0.0 if self._last_t is None else now - self._last_t
        self._last_t = now
        if self.follow_rate_dps <= 0 or dt <= 0:
            self.q_actual = list(self.q)
            return
        step = self.follow_rate_dps * dt
        for i in range(6):
            d = self.q[i] - self.q_actual[i]
            self.q_actual[i] += max(-step, min(step, d))

    def _on_traj(self, payload):
        self.traj = P.unpack_traj(payload)
        self.n_traj += 1

    def _reply(self, seq_echo):
        if self.silent:
            return
        if self.drop_every and self.n_cmd % self.drop_every == 0:
            return

        t_us = int((time.monotonic() - self._t0) * 1e6) & 0xFFFFFFFF
        frame = bytearray(P.pack_state(
            self.state, self.err, seq_echo, t_us,
            [x * 3.141592653589793 / 180.0 for x in self.q_actual],
            [x * 3.141592653589793 / 180.0 for x in self.qd],
            [0.4, 0.5, 0.3, 0.2, 0.2, 0.1], 24.6,
        ))

        if self.corrupt_every and self.n_state % self.corrupt_every == 0:
            frame[12] ^= 0xFF                      # 改一个字节，CRC 必然对不上
        if self.garbage_every and self.n_state % self.garbage_every == 0:
            frame = bytearray(self.rng.randbytes(5)) + frame
        self.n_state += 1
        self.link.write(bytes(frame))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--drop", type=int, default=0)
    ap.add_argument("--corrupt", type=int, default=0)
    ap.add_argument("--garbage", type=int, default=0)
    a = ap.parse_args()

    lk = L.SerialLink(a.port, a.baud)
    m = FakeMaster(lk, a.drop, a.corrupt, a.garbage).start()
    print(f"假主站在 {a.port} @ {a.baud} 上跑起来了，Ctrl+C 退出")
    try:
        while True:
            time.sleep(1.0)
            print(f"  收到 CMD {m.n_cmd}   回复 STATE {m.n_state}   "
                  f"CRC错 {m.parser.n_crc_err}")
    except KeyboardInterrupt:
        m.stop()
        lk.close()


if __name__ == "__main__":
    main()
