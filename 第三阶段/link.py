"""链路层：抽象出"能读能写"的东西。真机是串口，测试是内存管道。"""
import threading

try:
    import serial
except ImportError:          # 没装 pyserial 也能跑内存管道测试
    serial = None


class Link:
    def read(self, n=4096, timeout=0.02):
        raise NotImplementedError

    def write(self, data):
        raise NotImplementedError

    def close(self):
        pass

    @property
    def is_open(self):
        return True


class SerialLink(Link):
    def __init__(self, port, baud=921600, read_timeout=0.02):
        if serial is None:
            raise RuntimeError("没装 pyserial：pip install pyserial")
        self.ser = serial.Serial(port, baud, timeout=read_timeout)
        self.port = port
        self.baud = baud

    def read(self, n=4096, timeout=0.02):
        if not self.ser.is_open:
            return b""
        self.ser.timeout = timeout
        k = self.ser.in_waiting or 1
        return self.ser.read(min(n, k))

    def write(self, data):
        return self.ser.write(data)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    @property
    def is_open(self):
        return bool(self.ser.is_open)


class _Buffer:
    """线程安全的字节缓冲，模拟串口的字节流"""

    def __init__(self):
        self._buf = bytearray()
        self._cv = threading.Condition()
        self.closed = False

    def put(self, data):
        with self._cv:
            self._buf += data
            self._cv.notify_all()

    def get(self, n, timeout):
        with self._cv:
            if not self._buf and not self.closed:
                self._cv.wait(timeout)
            if not self._buf:
                return b""
            take = bytes(self._buf[:n])
            del self._buf[:n]
            return take

    def close(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()


class PipeLink(Link):
    """内存管道：inbox 收、outbox 发"""

    def __init__(self, inbox, outbox):
        self.inbox = inbox
        self.outbox = outbox

    def read(self, n=4096, timeout=0.02):
        return self.inbox.get(n, timeout)

    def write(self, data):
        self.outbox.put(data)
        return len(data)

    def close(self):
        self.inbox.close()


def pipe_pair():
    """返回一对互相连通的 Link（A 写的 B 能读到）"""
    ab = _Buffer()
    ba = _Buffer()
    return PipeLink(ab, ba), PipeLink(ba, ab)


def list_ports():
    if serial is None:
        return []
    from serial.tools import list_ports as lp
    return [(p.device, p.description) for p in lp.comports()]
