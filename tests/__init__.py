"""在仓库根目录运行 python -m unittest。不联网，不用密钥，不花钱。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ('src', 'results'):
    sys.path.insert(0, str(ROOT / folder))
