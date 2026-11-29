"""把第二、第三阶段加进 import 路径，省得每个文件都写一遍 sys.path。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _sub in ('第二阶段', '第三阶段'):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
