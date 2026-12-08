# -*- coding: utf-8 -*-
"""较大 L 上的 cache_end 暴力复核:pytest 里已在小 L(≤2048)逐规则验证,
这里再在 L=16384 上把 t' 枚举到 L-1+2L,确认解析式在参数不再小的时候仍成立。"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rules import PTE, SWA, LogSparse, Strided, Fixed, BF1   # noqa: E402

L = 16384
rng = np.random.default_rng(0)
ids = rng.integers(0, 512, L, dtype=np.int32)
rules = [PTE(ids, 512), SWA(L, 5000), SWA(L, 512), LogSparse(L), LogSparse(L, 512),
         Strided(L, 3000), Strided(L, 256), Fixed(L, 2500, 32), BF1(L, 64)]
print("L=%d  t' 枚举 %d..%d" % (L, L - 1, L - 1 + 2 * L))
bad = 0
for r in rules:
    t0 = time.time()
    a = int(r.cache_end())
    b = int(r.cache_end_brute())
    ok = a == b
    bad += (not ok)
    print("  %-18s %-24s analytic=%-8d brute=%-8d %s  %.1fs"
          % (r.name, str(r.params), a, b, "OK" if ok else "MISMATCH", time.time() - t0))
print("CACHE_BIG_CHECK", "PASS" if bad == 0 else "FAIL(%d)" % bad)
sys.exit(0 if bad == 0 else 1)
