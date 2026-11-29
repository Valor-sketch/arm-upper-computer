"""看它跑：PC 端以 200 Hz 发 CMD，假主站回 STATE，每秒打一行统计。"""
import argparse
import time

import link as L
from fake_master import FakeMaster
from transport import Transport


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--hz", type=float, default=200.0)
    ap.add_argument("--corrupt", type=int, default=0, help="每 N 帧坏一个字节")
    ap.add_argument("--garbage", type=int, default=0, help="每 N 帧前塞垃圾字节")
    ap.add_argument("--drop", type=int, default=0, help="每 N 帧丢一帧")
    ap.add_argument("--silent-at", type=float, default=0, help="第几秒开始静默")
    a = ap.parse_args()

    pa, pb = L.pipe_pair()
    m = FakeMaster(pb, drop_every=a.drop, corrupt_every=a.corrupt,
                   garbage_every=a.garbage).start()
    tp = Transport(pa)

    print(f"跑 {a.seconds:g} 秒 @ {a.hz:g} Hz")
    if a.corrupt or a.garbage or a.drop:
        print(f"故障注入: 坏帧每{a.corrupt or '-'}帧 / 垃圾每{a.garbage or '-'}帧 / 丢帧每{a.drop or '-'}帧")

    period = 1.0 / a.hz
    t_start = time.monotonic()
    next_tick = t_start
    last = dict(tx=0, rx=0, crc=0, gar=0)
    i = 0

    while True:
        now = time.monotonic()
        if now - t_start >= a.seconds:
            break
        if a.silent_at and now - t_start >= a.silent_at:
            m.silent = True

        q = [0.5 * i * period] * 6           # 缓慢转动的假指令（弧度）
        tp.send_cmd(q)
        i += 1

        next_tick += period
        sleep = next_tick - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
        else:
            next_tick = time.monotonic()

        if i % int(a.hz) == 0:
            tx, rx = tp.n_tx - last["tx"], tp.n_rx - last["rx"]
            crc = tp.parser.n_crc_err - last["crc"]
            gar = tp.parser.n_garbage - last["gar"]
            last = dict(tx=tp.n_tx, rx=tp.n_rx,
                        crc=tp.parser.n_crc_err, gar=tp.parser.n_garbage)
            alive = "在线" if tp.is_alive(100) else "掉线"
            q0 = f"{tp.latest['q_deg'][0]:7.2f}" if tp.latest else "   --- "
            print(f"  {now - t_start:4.1f}s  发{tx:4d} 收{rx:4d}  "
                  f"CRC错{crc:3d}  垃圾{gar:4d}  {alive}  J1={q0}°")

    print(f"\n累计: 发 {tp.n_tx}  收 {tp.n_rx}  CRC错 {tp.parser.n_crc_err}  "
          f"垃圾字节 {tp.parser.n_garbage}")
    print("最终链路状态:", "在线" if tp.is_alive(100) else "掉线")
    tp.close()
    m.stop()


if __name__ == "__main__":
    main()
