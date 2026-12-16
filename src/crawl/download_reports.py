# -*- coding: utf-8 -*-
"""A任务1 步骤1：从 WTO 官网下载 25 份报告并生成 manifest.csv。

用法：
    python code/data/download_reports.py

来源：https://www.wto.org/english/tratop_e/dispu_e/{ds}abr_e.pdf （上诉机构）
      https://www.wto.org/english/tratop_e/dispu_e/{ds}r_e.pdf   （专家组）
均为 WTO 官网官方公开英文版 PDF。

网络说明：本机对 wto.org 官方 DNS 解析出的两个 Cloudflare 边缘 IP 无法建立
HTTPS 连接（超时），经测试通过 curl --resolve 固定到可连通的 Cloudflare
anycast 边缘 IP 后能正常取得官方文件。TLS SNI / Host 均保持 wto.org 官方
域名不变，下载内容逐份与文号核对，来源与校验值记录在 manifest.csv。
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import fitz  # PyMuPDF

from selection_v1 import SELECTED, EXCLUDED

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CANDIDATES = ROOT / "data" / "_sources" / "manifest_candidates_v1.csv"
LOG_DIR = ROOT / "results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 实测可连通的 Cloudflare 边缘 IP（按优先级尝试；--resolve 不改域名与SNI）
RESOLVE_IPS = ["104.16.0.0", "104.16.132.229", "104.18.41.190", "172.64.146.66"]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def url_of(pool_row: dict) -> str:
    ds = pool_row["ds_number"].replace("DS", "")
    if pool_row["doc_type"] == "AB":
        if pool_row["proceeding"] == "compliance_21.5":
            return f"https://www.wto.org/english/tratop_e/dispu_e/{ds}abrw_e.pdf"
        return f"https://www.wto.org/english/tratop_e/dispu_e/{ds}abr_e.pdf"
    if pool_row["proceeding"] == "compliance_21.5":
        return f"https://www.wto.org/english/tratop_e/dispu_e/{ds}rw_e.pdf"
    return f"https://www.wto.org/english/tratop_e/dispu_e/{ds}r_e.pdf"


def url_candidates(pool_row: dict) -> list[str]:
    """同一文件在 wto.org 上的两种历史命名（老报告无 _e 后缀），按序尝试。"""
    main = url_of(pool_row)
    return [main, main.replace("_e.pdf", ".pdf")] if main.endswith("_e.pdf") else [main]


def curl_download(url: str, dest: Path) -> tuple[int, str]:
    """Try each resolve IP in order with backoff; return (http_code, error)."""
    last_err = ""
    for attempt in range(4):
        for ip in RESOLVE_IPS:
            cmd = [
                "curl", "-sS", "-L",
                "--resolve", f"www.wto.org:443:{ip}",
                "-A", UA,
                "-e", "https://www.wto.org/english/tratop_e/dispu_e/dispu_e.htm",
                "--connect-timeout", "12",
                "--max-time", "240",
                "-o", str(dest),
                "-w", "%{http_code} %{content_type} %{size_download}",
                url,
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=330)
            except subprocess.TimeoutExpired:
                last_err = "timeout"
                continue
            import re as _re
            m = _re.match(r"^(\d+)\s+(.*?)\s+(\d+)$", proc.stdout.strip())
            if not m:
                last_err = f"ip={ip} unexpected curl output: {proc.stdout[:80]!r}"
                if dest.exists():
                    dest.unlink()
                continue
            code, ctype, size = m.group(1), m.group(2), int(m.group(3))
            if code == "200" and "pdf" in ctype and size > 50_000:
                return 200, ""
            last_err = f"ip={ip} code={code} type={ctype} size={size}"
            if dest.exists():
                dest.unlink()
        if attempt < 3:
            time.sleep(3 + attempt * 4)
    return -1, last_err


def verify_pdf(path: Path, expect_symbol: str, expect_short: str) -> tuple[bool, str, int]:
    """打开 PDF，核对首页含文号或案件简称；返回 (ok, 首页片段, 页数)。"""
    try:
        doc = fitz.open(str(path))
    except Exception as e:
        return False, f"fitz open failed: {e}", 0
    head = ""
    for page in doc[:2]:
        head += page.get_text()[:1500]
    sym = expect_symbol.split("/", 1)[1] if "/" in expect_symbol else expect_symbol
    ok = (sym in head) or (expect_short.split(" - ")[-1][:20] in head)
    return ok, " ".join(head.split())[:200], doc.page_count


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    pool = {r["doc_id"]: r for r in csv.DictReader(open(CANDIDATES, encoding="utf-8"))}
    missing = [d for d in SELECTED if d not in pool]
    if missing:
        print("候选池缺少:", missing)
        return 1

    log_rows, manifest_rows = [], []
    ok = 0
    for doc_id in SELECTED:
        row = pool[doc_id]
        fname = f"{doc_id}.pdf"
        dest = RAW / fname
        url, code, err = "", 0, ""
        if dest.exists() and dest.stat().st_size > 50_000:
            code = 200
        else:
            for url in url_candidates(row):
                code, err = curl_download(url, dest)
                if code == 200:
                    break
        time.sleep(2)  # 避免触发 Cloudflare 限流
        if code != 200:
            print(f"[FAIL] {doc_id} {url} -> {err}")
            log_rows.append({"doc_id": doc_id, "url": url, "ok": False, "error": err})
            continue
        vok, head, pages = verify_pdf(dest, row["symbol"], row["case_short"])
        if not vok:
            print(f"[MISMATCH] {doc_id} head: {head[:120]}")
            log_rows.append({"doc_id": doc_id, "url": url, "ok": False,
                             "error": f"content mismatch, head={head[:150]}"})
            continue
        sha = sha256_of(dest)
        size = dest.stat().st_size
        print(f"[OK] {doc_id} pages={pages} size={size//1024}KB sha256={sha[:12]}...")
        ok += 1
        note = ""
        if row["status"] != "adopted":
            note = (f"note:报告于{row['report_date']}散发但未获通过({row['status']});"
                    f"立题预实验语料之一,仍纳入")
        if row["proceeding"] == "compliance_21.5":
            note = (note + "; " if note else "") + "note:21.5执行之诉报告"
        manifest_rows.append({
            "doc_id": row["doc_id"], "ds_number": row["ds_number"],
            "doc_type": row["doc_type"], "agreement_area": row["agreement_area_wto"],
            "complainant": row["complainant"], "respondent": row["respondent"],
            "report_year": int(row["report_date"][:4]), "url": url,
            "sha256": sha, "file_name": f"data/raw/{fname}",
            "included": "true", "note": note,
        })
        log_rows.append({"doc_id": doc_id, "url": url, "ok": True,
                         "pages": pages, "bytes": size, "sha256": sha})

    # 排除项（included=false，来源与理由见 selection_v1.py）
    for doc_id, reason in EXCLUDED:
        row = pool.get(doc_id)
        if not row:
            print("[WARN] 排除项不在候选池:", doc_id)
            continue
        manifest_rows.append({
            "doc_id": row["doc_id"], "ds_number": row["ds_number"],
            "doc_type": row["doc_type"], "agreement_area": row["agreement_area_wto"],
            "complainant": row["complainant"], "respondent": row["respondent"],
            "report_year": int(row["report_date"][:4]),
            "url": url_of(row), "sha256": "", "file_name": "",
            "included": "false", "note": reason,
        })

    fieldnames = ["doc_id", "ds_number", "doc_type", "agreement_area",
                  "complainant", "respondent", "report_year", "url",
                  "sha256", "file_name", "included", "note"]
    out = ROOT / "data" / "manifest.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"manifest.csv 写入 {len(manifest_rows)} 行 (included=true {ok} 行) -> {out}")

    logf = LOG_DIR / "download_v1.csv"
    with open(logf, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "url", "ok", "pages", "bytes",
                                          "sha256", "error"])
        w.writeheader()
        w.writerows(log_rows)
    print(f"下载日志 -> {logf}")
    return 0 if ok == len(SELECTED) else 1


if __name__ == "__main__":
    sys.exit(main())
