# -*- coding: utf-8 -*-
"""对 anchors_v3_raw.csv 跑 build_pool.py 的去重逻辑，写回 dedup_keep。

不覆盖 v1 的 strata / split / pilot——输出到 v3 专属路径。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "extract"))

import build_pool as bp  # noqa: E402

bp.ANCHORS = ROOT / "data" / "anchors" / "anchors_v3_raw.csv"
bp.POOL_STRATA = ROOT / "data" / "sampling" / "strata_v3.csv"
bp.SPLIT = ROOT / "data" / "splits" / "split_dsgroup_v3.csv"
bp.PILOT = ROOT / "data" / "annotations" / "pilot_samples_v3.csv"

if __name__ == "__main__":
    sys.exit(bp.main())
