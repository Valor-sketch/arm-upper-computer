"""把第二阶段（数学）、第三阶段（协议）、第四阶段（界面/连接）加进 sys.path。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in ('第二阶段', '第三阶段', '第四阶段'):
    _s = str(ROOT / _p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
