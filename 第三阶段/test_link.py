"""端到端自检：PC 端 Transport <-> 假主站，跑内存管道，不需要任何硬件。"""
import time

import link as L
import protocol as P
from fake_master import FakeMaster
from transport import Transport

_passed = 0
_failed = []


def check(name, cond, info=""):
    global _passed
    if cond:
        _passed += 1
    else:
        _failed.append(f"{name}  {info}")


def wait_until(fn, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.005)
    return False


def bench(drop=0, corrupt=0, garbage=0, n=1000):
    """跑一轮，返回 (transport, master, 用时)"""
    pa, pb = L.pipe_pair()
    m = FakeMaster(pb, drop_every=drop, corrupt_every=corrupt,
                   garbage_every=garbage).start()
    tp = Transport(pa)
    t0 = time.monotonic()
    for i in range(n):
        tp.send_cmd([0.001 * (i % 100)] * 6)
    wait_until(lambda: m.n_cmd >= n, 10)
    dt = time.monotonic() - t0
    time.sleep(0.15)          # 等最后一波回帧被消化
    return tp, m, dt


# ---------- 1. 干净的 1000 帧回环 ----------
tp, m, dt = bench()
check("1000 帧全部到达主站", m.n_cmd == 1000, m.n_cmd)
check("1000 帧全部回传", tp.n_rx >= 1000, tp.n_rx)
check("CRC 错 0 次", tp.parser.n_crc_err == 0, tp.parser.n_crc_err)
check("垃圾字节 0 个", tp.parser.n_garbage == 0, tp.parser.n_garbage)
check("乱序/丢帧 0 次", not tp.seq or tp.latest["seq"] == tp.seq,
      (tp.seq, tp.latest and tp.latest["seq"]))
check("回传角度正确", abs(tp.latest["q_rad"][0] - 0.099) < 1e-4,
      tp.latest["q_rad"][0])
check("帧里存的是度", abs(tp.latest["q_deg"][0] - 5.6723) < 1e-2,
      tp.latest["q_deg"][0])
check("链路活着", tp.is_alive(2000))
print(f"  1000 帧用时 {dt * 1000:.0f} ms  ->  {1000 / dt:.0f} 帧/秒")
tp.close(); m.stop()

# ---------- 2. 每 10 帧丢 1 帧 ----------
tp, m, dt = bench(drop=10)
check("丢帧后仍收到 ~900 帧", 850 <= tp.n_rx <= 950, tp.n_rx)
check("丢帧不影响拆包", tp.parser.n_crc_err == 0, tp.parser.n_crc_err)
check("丢帧时链路仍判活", tp.is_alive(2000))
tp.close(); m.stop()

# ---------- 3. 每 50 帧坏 1 个字节 ----------
tp, m, dt = bench(corrupt=50)
check("坏帧被 CRC 拦住", tp.parser.n_crc_err >= 15, tp.parser.n_crc_err)
check("坏帧后仍能继续收好帧", tp.n_rx >= 950, tp.n_rx)
check("好帧内容未串位", abs(tp.latest["q_deg"][0]) < 200, tp.latest["q_deg"][0])
tp.close(); m.stop()

# ---------- 4. 每 30 帧前面塞 5 个垃圾字节 ----------
tp, m, dt = bench(garbage=30)
check("垃圾字节被识别", tp.parser.n_garbage >= 100, tp.parser.n_garbage)
check("垃圾不影响后续帧", tp.n_rx >= 900, tp.n_rx)
tp.close(); m.stop()

# ---------- 5. 掉线检测 ----------
pa, pb = L.pipe_pair()
m = FakeMaster(pb).start()
tp = Transport(pa)
for _ in range(5):
    tp.send_cmd([0.0] * 6)
check("掉线前判活", wait_until(lambda: tp.is_alive(100), 2))
m.silent = True
time.sleep(0.2)
check("静默 200ms 后判掉线", not tp.is_alive(100))
check("超时阈值可调", not tp.is_alive(50))
tp.close(); m.stop()

# ---------- 6. TRAJ 下发 ----------
pa, pb = L.pipe_pair()
m = FakeMaster(pb).start()
tp = Transport(pa)
tp.send_traj([[0.01 * i] * 6 for i in range(10)], dt_us=5000)
check("主站收到 TRAJ", wait_until(lambda: m.n_traj == 1, 2))
check("TRAJ 点数正确", m.traj and m.traj["n"] == 10, m.traj and m.traj["n"])
tp.close(); m.stop()

# ---------- 7. 端口枚举 ----------
ports = L.list_ports()
print(f"  本机串口: {ports if ports else '（无）'}")
check("端口枚举不报错", isinstance(ports, list))

# ---------- 8. STATE 与 CMD 解耦（主站按自己的节拍回）----------
pa, pb = L.pipe_pair()
m2 = FakeMaster(pb, state_hz=50).start()
tp2 = Transport(pa)
t0 = time.monotonic()
for i in range(1000):
    tp2.send_cmd([0.0] * 6)
    time.sleep(0.005)                       # 约 200 Hz 发 1 秒
dt2 = time.monotonic() - t0
time.sleep(0.1)
hz_state = m2.n_state / dt2
hz_cmd = m2.n_cmd / dt2
check("STATE 频率 ≈ 50 Hz（40~60）", 40 <= hz_state <= 60, f"{hz_state:.1f} Hz")
check("CMD 频率 ≈ 200 Hz（150~250）", 150 <= hz_cmd <= 250, f"{hz_cmd:.1f} Hz")
check("STATE 帧数明显少于 CMD 帧数", m2.n_state < m2.n_cmd / 2,
      f"CMD {m2.n_cmd} / STATE {m2.n_state} 用时 {dt2:.2f}s")
tp2.close(); m2.stop()

# ---------- 汇总 ----------
print(f"\n通过 {_passed} 项")
if _failed:
    print(f"失败 {len(_failed)} 项：")
    for x in _failed:
        print("  [X]", x)
    raise SystemExit(1)
print("[OK] 全部通过")
