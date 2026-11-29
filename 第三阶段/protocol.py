"""
帧协议：[A5 5A] [ver=01] [type] [len:u16] [payload] [crc16:u16]   全小端

CRC = CRC-16/CCITT-FALSE（poly 0x1021 / init 0xFFFF / 不反转 / 不异或）
CRC 覆盖范围：从 ver 到 payload 末尾（不含两个 SOF 字节）

单位约定：帧里用【度】，程序内部一律【弧度】。
本文件是唯一做 deg<->rad 转换的地方，别处不要再转。
"""
import math
import struct

# ---------- 常量 ----------
SOF1 = 0xA5
SOF2 = 0x5A
VER = 0x01

TYPE_CMD = 0x01
TYPE_STATE = 0x02
TYPE_TRAJ = 0x03
TYPE_EVENT = 0x04

TYPE_NAMES = {0: "UNKNOWN", TYPE_CMD: "CMD", TYPE_STATE: "STATE",
              TYPE_TRAJ: "TRAJ", TYPE_EVENT: "EVENT"}

MODE_IDLE = 0x00
MODE_STREAM = 0x03
MODE_TRAJ = 0x04
MODE_POSE = 0x05

MAX_PAYLOAD = 1024

_CMD = struct.Struct("<BBHI6f6f6f8x")   # 88 字节
_STATE = struct.Struct("<BBHI6f6f6hH15x")  # 85 字节
_TRAJ_HEAD = struct.Struct("<IIH")
_HDR = struct.Struct("<BBH")             # ver, type, len

_KNOWN_TYPES = frozenset({0x01, 0x02, 0x03, 0x04})   # CMD / STATE / TRAJ / EVENT


# ---------- CRC-16/CCITT-FALSE ----------
def _make_table():
    tbl = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
        tbl.append(c)
    return tbl


_TBL = _make_table()


def crc16(data, crc=0xFFFF):
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _TBL[((crc >> 8) ^ b) & 0xFF]
    return crc


# ---------- 组帧 / 拆帧 ----------
def build_frame(ftype, payload):
    if len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload 太长: {len(payload)}")
    body = _HDR.pack(VER, ftype, len(payload)) + bytes(payload)
    return bytes([SOF1, SOF2]) + body + struct.pack("<H", crc16(body))


class FrameParser:
    """字节流 -> 帧。处理半包、粘包、垃圾字节、CRC 错。"""

    def __init__(self):
        self.buf = bytearray()
        self.n_ok = 0
        self.n_crc_err = 0
        self.n_garbage = 0

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(b"\xa5\x5a")
            if i < 0:
                if len(self.buf) > 1:
                    self.n_garbage += len(self.buf) - 1
                    del self.buf[:-1]
                break
            if i > 0:
                self.n_garbage += i
                del self.buf[:i]
            if len(self.buf) < 6:
                break
            ver, ftype, ln = _HDR.unpack_from(self.buf, 2)
            # ftype 白名单把"payload 里恰好出现 A5 5A"的伪帧头再过滤掉大半
            if ver != VER or ftype not in _KNOWN_TYPES or ln > MAX_PAYLOAD:
                self.n_garbage += 1
                del self.buf[0]
                continue
            total = 6 + ln + 2
            if len(self.buf) < total:
                break
            body = bytes(self.buf[2:6 + ln])
            crc_rx = struct.unpack_from("<H", self.buf, 6 + ln)[0]
            if crc16(body) != crc_rx:
                self.n_crc_err += 1
                del self.buf[0]          # 只丢一个字节，重新找帧头
                continue
            out.append((ftype, bytes(self.buf[6:6 + ln])))
            self.n_ok += 1
            del self.buf[:total]
        return out


# ---------- CMD (PC -> 主站) ----------
def pack_cmd(q_rad, qd_rad_s, cur_lim_a, mode=MODE_STREAM, flags=0, seq=0, t_us=0):
    payload = _CMD.pack(
        mode & 0xFF, flags & 0xFF, seq & 0xFFFF, t_us & 0xFFFFFFFF,
        *[math.degrees(v) for v in q_rad],
        *[math.degrees(v) for v in qd_rad_s],
        *cur_lim_a,
    )
    return build_frame(TYPE_CMD, payload)


def unpack_cmd(payload):
    v = _CMD.unpack(payload)
    q_deg = list(v[4:10])
    qd_deg = list(v[10:16])
    return {
        "mode": v[0], "flags": v[1], "seq": v[2], "t_us": v[3],
        "q_deg": q_deg, "qd_deg": qd_deg, "cur_lim": list(v[16:22]),
        "q_rad": [math.radians(x) for x in q_deg],
        "qd_rad_s": [math.radians(x) for x in qd_deg],
    }


# ---------- STATE (主站 -> PC) ----------
def _clamp_int(v, lo, hi):
    return max(lo, min(hi, int(round(v))))


def pack_state(state, err, seq_echo, t_us, q_rad, qd_rad_s, cur_a, vbus_v):
    payload = _STATE.pack(
        state & 0xFF, err & 0xFF, seq_echo & 0xFFFF, t_us & 0xFFFFFFFF,
        *[math.degrees(v) for v in q_rad],
        *[math.degrees(v) for v in qd_rad_s],
        # int16 是 ±327.67 A，u16 是 0~655.35 V；夹住而不是 struct.error
        *[_clamp_int(c * 100, -32768, 32767) for c in cur_a],
        _clamp_int(vbus_v * 100, 0, 65535),
    )
    return build_frame(TYPE_STATE, payload)


def unpack_state(payload):
    v = _STATE.unpack(payload)
    q_deg = list(v[4:10])
    qd_deg = list(v[10:16])
    return {
        "state": v[0], "err": v[1], "seq": v[2], "t_us": v[3],
        "q_deg": q_deg, "qd_deg": qd_deg,
        "cur": [c * 0.01 for c in v[16:22]],
        "vbus": v[22] * 0.01,
        "q_rad": [math.radians(x) for x in q_deg],
        "qd_rad_s": [math.radians(x) for x in qd_deg],
    }


# ---------- TRAJ (一段轨迹) ----------
def pack_traj(t0_us, dt_us, pts_rad):
    n = len(pts_rad)
    body = bytearray(_TRAJ_HEAD.pack(t0_us & 0xFFFFFFFF, dt_us & 0xFFFFFFFF, n))
    for p in pts_rad:
        body += struct.pack("<6f", *[math.degrees(x) for x in p])
    return build_frame(TYPE_TRAJ, bytes(body))


def unpack_traj(payload):
    t0, dt, n = _TRAJ_HEAD.unpack_from(payload, 0)
    if len(payload) != _TRAJ_HEAD.size + 24 * n:
        raise ValueError(f"TRAJ 长度不符: n={n} 实际={len(payload)}")
    pts = []
    off = _TRAJ_HEAD.size
    for _ in range(n):
        deg = struct.unpack_from("<6f", payload, off)
        pts.append([math.radians(x) for x in deg])
        off += 24
    return {"t0_us": t0, "dt_us": dt, "n": n, "pts_rad": pts}


# ---------- EVENT ----------
_EVENT = struct.Struct("<HH")


def pack_event(code, arg=0):
    return build_frame(TYPE_EVENT, _EVENT.pack(code & 0xFFFF, arg & 0xFFFF))


def unpack_event(payload):
    code, arg = _EVENT.unpack(payload)
    return {"code": code, "arg": arg}


def payload_size(ftype):
    """定长帧的 payload 字节数；TRAJ 是变长的，返回 None。"""
    return {TYPE_CMD: 88, TYPE_STATE: 85, TYPE_EVENT: 4}.get(ftype)
