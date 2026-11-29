"""协议层自检：不依赖 pytest，直接 python test_protocol.py"""
import math
import struct

import protocol as P

_passed = 0
_failed = []


def check(name, cond, info=""):
    global _passed
    if cond:
        _passed += 1
    else:
        _failed.append(f"{name}  {info}")


def close(a, b, tol=1e-4):
    return abs(a - b) <= tol


# ---------- 1. CRC 标准测试向量 ----------
check("CRC 空数据 = 0xFFFF", P.crc16(b"") == 0xFFFF, hex(P.crc16(b"")))
check("CRC '123456789' = 0x29B1", P.crc16(b"123456789") == 0x29B1,
      hex(P.crc16(b"123456789")))
check("CRC 单字节 0x00 = 0xE1F0", P.crc16(b"\x00") == 0xE1F0, hex(P.crc16(b"\x00")))

# ---------- 2. 结构体大小 ----------
check("CMD payload = 88 字节", P._CMD.size == 88, P._CMD.size)
check("STATE payload = 85 字节", P._STATE.size == 85, P._STATE.size)

# ---------- 3. 帧头布局 ----------
q = [0.0, 0.5, -1.0, 0.2, 0.3, 0.0]
qd = [0.0] * 6
cl = [3.0] * 6
f = P.pack_cmd(q, qd, cl)
check("帧长 = 6+88+2", len(f) == 96, len(f))
check("SOF", f[0] == 0xA5 and f[1] == 0x5A, f[:2].hex())
check("ver", f[2] == 0x01, f[2])
check("type=CMD", f[3] == 0x01, f[3])
check("len=88 小端", struct.unpack_from("<H", f, 4)[0] == 88,
      struct.unpack_from("<H", f, 4)[0])

# CRC 覆盖 ver..payload
body = f[2:6 + 88]
check("CRC 字段 = 重算值", struct.unpack_from("<H", f, 94)[0] == P.crc16(body))

# ---------- 4. CMD 往返 ----------
d = P.unpack_cmd(f[6:94])
check("CMD mode", d["mode"] == P.MODE_STREAM, d["mode"])
check("CMD seq", d["seq"] == 0, d["seq"])
check("CMD q 往返", all(close(a, b) for a, b in zip(d["q_rad"], q)))
check("CMD 帧里是度", close(d["q_deg"][1], math.degrees(0.5)),
      d["q_deg"][1])
check("CMD cur_lim 往返", all(close(a, b) for a, b in zip(d["cur_lim"], cl)))

# ---------- 5. STATE 往返 ----------
s = P.pack_state(3, 0, 1234, 500000, q, qd, [1.23, -2.5, 0, 0, 0, 0.5], 24.56)
check("STATE 帧长 = 6+85+2", len(s) == 93, len(s))
ds = P.unpack_state(s[6:91])
check("STATE state", ds["state"] == 3, ds["state"])
check("STATE seq", ds["seq"] == 1234, ds["seq"])
check("STATE t_us", ds["t_us"] == 500000, ds["t_us"])
check("STATE q 往返", all(close(a, b) for a, b in zip(ds["q_rad"], q)))
check("STATE cur 定标 0.01A", close(ds["cur"][0], 1.23), ds["cur"][0])
check("STATE cur 负值", close(ds["cur"][1], -2.5), ds["cur"][1])
check("STATE vbus 定标 0.01V", close(ds["vbus"], 24.56), ds["vbus"])

# ---------- 6. TRAJ ----------
pts = [[i * 0.01] * 6 for i in range(10)]
t = P.pack_traj(0, 5000, pts)
check("TRAJ 10 点 payload = 10+240", len(t) == 6 + 250 + 2, len(t))
dt_ = P.unpack_traj(t[6:256])
check("TRAJ n", dt_["n"] == 10, dt_["n"])
check("TRAJ 点往返", all(close(a, b) for a, b in zip(dt_["pts_rad"][3], pts[3])))

# ---------- 7. 解析器：逐字节喂 ----------
p = P.FrameParser()
got = []
for byte in f:
    got += p.feed(bytes([byte]))
check("逐字节能解出 1 帧", len(got) == 1, len(got))

# ---------- 8. 解析器：前面有垃圾 + 两帧粘连 ----------
p = P.FrameParser()
got = p.feed(b"\x01\x02\x03" + f + s)
check("垃圾后解出 2 帧", len(got) == 2, len(got))
check("类型正确", got[0][0] == P.TYPE_CMD and got[1][0] == P.TYPE_STATE)
check("垃圾计数", p.n_garbage >= 3, p.n_garbage)

# ---------- 9. 解析器：CRC 错要丢弃并能恢复 ----------
bad = bytearray(f)
bad[20] ^= 0xFF
p = P.FrameParser()
got = p.feed(bytes(bad) + f)
check("坏帧被丢", p.n_crc_err >= 1, p.n_crc_err)
check("坏帧后仍能解出好帧", len(got) >= 1, len(got))

# ---------- 10. 解析器：半包 ----------
p = P.FrameParser()
a = p.feed(f[:40])
b = p.feed(f[40:])
check("半包不提前吐帧", len(a) == 0)
check("补齐后吐帧", len(b) == 1, len(b))

# ---------- 11. 解析器：伪帧头（长度字段超限）要能跳出 ----------
p = P.FrameParser()
fake = b"\xa5\x5a\x01\x01\xff\xff"   # len 声称 65535，超过上限
got = p.feed(fake + f)
check("伪帧头不卡死", len(got) == 1, len(got))

# ---------- 12. 度/弧度一致性 ----------
check("90 度 -> 1.5708 rad", close(math.degrees(math.pi / 2), 90.0))
f90 = P.pack_cmd([math.pi / 2] * 6, qd, cl)
d90 = P.unpack_cmd(f90[6:94])
check("pi/2 往返成 90 度", all(close(x, math.pi / 2) for x in d90["q_rad"]))

# ---------- 13. EVENT ----------
e = P.pack_event(0x0102, 7)
de = P.unpack_event(e[6:10])
check("EVENT code", de["code"] == 0x0102, de["code"])
check("EVENT arg", de["arg"] == 7, de["arg"])

# ---------- 汇总 ----------
print(f"\n通过 {_passed} 项")
if _failed:
    print(f"失败 {len(_failed)} 项：")
    for x in _failed:
        print("  [X]", x)
    raise SystemExit(1)
print("[OK] 全部通过")
