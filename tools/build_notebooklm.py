#!/usr/bin/env python3
"""NotebookLM ソース用のmarkdownを、リポジトリ内のマニュアルから自動生成する。

従来手でやっていた「for_myGPTs用まとめ」の機械実行版。
ソースファイルのボイラープレート（☆★バナー・目次セクション・
ファイル間相互リンク・相対画像参照）を除去し、NotebookLMに
そのままアップロードできる .md を for_notebooklm/ に出力する。

使い方:
    python3 tools/build_notebooklm.py           # 生成
    python3 tools/build_notebooklm.py --check   # 生成物が最新か検証（差分があれば exit 1）
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "tools" / "notebooklm_sources.toml"
REPO_BLOB_BASE = "https://github.com/Minatojima-ICU/EICU-manual/blob/main/"

# --- 除去対象のパターン -------------------------------------------------------
BANNER_RE = re.compile(r"^\s*[★☆].*[★☆]\s*$")        # 「☆★適宜、必要に応じて…★☆」行（☆★の並び順は問わない）
TOC_HEADING_RE = re.compile(r"^#{1,6}\s*目次\s*$")     # 「## 目次」見出し
HEADING_RE = re.compile(r"^#{1,6}\s+\S")              # いかなる見出しも
CROSS_LINK_LINE_RE = re.compile(                       # 「〜は[こちら](xxx.md)」形式のリンク1行
    r"^\s*[*+-]\s+.+は\s*\[こちら\]\([^)]+\)\s*$"
)
IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
# 相対パスのファイルリンク（.md/.pdf/.docx）。同じファイル内アンカー(#…)・
# 外部リンク(http, mailto)は対象外
FILE_LINK_RE = re.compile(r"\[([^\]]+)\]\((?!#|https?://|mailto:)([^)]+\.(?:md|pdf|docx))(?:#[^)]*)?\)")


def clean(text: str) -> str:
    """ボイラープレートを除去した本文を返す。"""
    out: list[str] = []
    in_toc = False
    for line in text.splitlines():
        if in_toc:
            # 目次セクションは次の見出し（同レベル以上でなくても）までスキップ
            if HEADING_RE.match(line):
                in_toc = False
            else:
                continue
        if TOC_HEADING_RE.match(line):
            in_toc = True
            continue
        if BANNER_RE.match(line):
            continue
        if CROSS_LINK_LINE_RE.match(line):
            continue
        line = IMAGE_LINK_RE.sub(lambda m: f"（参考画像: {m.group(1)}）", line)
        line = FILE_LINK_RE.sub(_replace_file_link, line)
        out.append(line)
    return "\n".join(out).strip()


def _replace_file_link(m: re.Match) -> str:
    label, target = m.group(1), m.group(2)
    if target.endswith(".md"):
        return label
    return f"{label}（書類: {target.rsplit('/', 1)[-1]}）"


def footer(rel_path: str) -> str:
    return (
        "\n\n---\n"
        f"※この文書は[EICU-manualリポジトリ]({REPO_BLOB_BASE}{rel_path})"
        "から自動生成された最新版です。"
        "この文書に基づくAIの回答は要約であり、公式見解・医療アドバイスではありません。"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="NotebookLMソースの自動生成")
    parser.add_argument("--check", action="store_true",
                        help="生成物を書き換えず、最新でなければ exit 1")
    args = parser.parse_args()

    with open(CONFIG, "rb") as f:
        config = tomllib.load(f)

    out_dir = ROOT / config.get("output_dir", "for_notebooklm")
    if not args.check:
        out_dir.mkdir(parents=True, exist_ok=True)

    stale: list[str] = []
    for entry in config.get("source", []):
        rel = entry["path"]
        src = ROOT / rel
        if not src.is_file():
            print(f"⚠️ ソースが見つかりません: {rel}", file=sys.stderr)
            return 1
        generated = clean(src.read_text(encoding="utf-8")) + footer(rel) + "\n"
        dest = out_dir / entry.get("name", src.name)
        current = dest.read_text(encoding="utf-8") if dest.is_file() else None
        if args.check:
            if current != generated:
                stale.append(str(dest.relative_to(ROOT)))
        else:
            dest.write_text(generated, encoding="utf-8")
            if current is None:
                print(f"新規生成: {dest.relative_to(ROOT)}")
            elif current == generated:
                print(f"変更なし: {dest.relative_to(ROOT)}")
            else:
                print(f"更新: {dest.relative_to(ROOT)}  ← NotebookLMで再登録")

    if args.check:
        if stale:
            print("生成物が古いです: " + ", ".join(stale), file=sys.stderr)
            return 1
        print("生成物は最新です。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
