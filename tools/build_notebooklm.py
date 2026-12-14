#!/usr/bin/env python3
"""NotebookLM ソース用のmarkdownをリポジトリ内のマニュアルから自動生成し、
「NotebookLMに登録済み」の状態も管理する。

従来手でやっていた「for_myGPTs用まとめ」の機械実行版。
ソースファイルのボイラープレート（☆★バナー・目次セクション・
ファイル間相互リンク・相対画像参照）を除去し、NotebookLMに
そのままアップロードできる .md を生成する。

for_notebooklm/ の構成（すべて Git に載せない）:
    latest/      最新の生成物すべて
    registered/  NotebookLMに登録済みのソースの控え（NotebookLM上の名前のまま）
    upload/      今回のドラッグ&ドロップ用（新規・変更分だけ）
    更新手順.md   削除するソース名・追加するファイルの一覧（--doで消える）

使い方:
    python3 tools/build_notebooklm.py                # 生成 + upload/バッチ準備
    python3 tools/build_notebooklm.py --do           # NotebookLMへの再登録が完了した後に実行
    python3 tools/build_notebooklm.py --redo-upload  # 最新の変更を反映してバッチを作り直す
    python3 tools/build_notebooklm.py --check        # latest/ が最新かだけ確認（古ければ exit 1）

バッチ（upload/ と 更新手順.md）は --do するまで保持される。
登録済みの内容と比べて変わったファイルだけ、
「ベース名_日付_vN.md」形式の新しい名前で生成される（内部比較は内容ハッシュ）。
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tomllib
from datetime import date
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

# 版付きファイル名「ベース名_2026-12-14_v2.md」
VERSION_RE = re.compile(r"^(?P<base>.+)_(?P<ymd>\d{4}-\d{2}-\d{2})_v(?P<n>\d+)$")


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


# --- 登録状態の判定 -----------------------------------------------------------

def split_version(stem: str) -> tuple[str, int]:
    """ファイル名 stem を (ベース名, 版) に分割。版なしは v1 扱い。"""
    m = VERSION_RE.match(stem)
    if m:
        return m.group("base"), int(m.group("n"))
    return stem, 1


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_sources(entries: list[dict]) -> list[dict]:
    """TOMLのエントリから生成物を計算する。"""
    rendered = []
    for entry in entries:
        rel = entry["path"]
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(rel)
        content = clean(src.read_text(encoding="utf-8")) + footer(rel) + "\n"
        name = entry.get("name", src.name)
        rendered.append({
            "rel": rel,
            "name": name,
            "content": content,
            "base": split_version(Path(name).stem)[0],
        })
    return rendered


def build_plan(rendered: list[dict], reg_dir: Path, ymd: str) -> tuple[list[dict], list[Path]]:
    """登録済み(registered/)と突き合わせ、各ソースの
    (使うファイル名, 状態) を決める。
    状態: 同期 / 変更 / 新規。return: (plan, 削除すべき登録済みファイル)"""
    reg_files: dict[str, Path] = {}
    for f in reg_dir.glob("*.md"):
        base, n = split_version(f.stem)
        if base not in reg_files or n > split_version(reg_files[base].stem)[1]:
            reg_files[base] = f

    used = {f.name for f in reg_files.values()}
    plan: list[dict] = []
    for src in rendered:
        base = src["base"]
        reg = reg_files.get(base)
        if reg is not None and sha256(reg.read_text(encoding="utf-8")) == sha256(src["content"]):
            status, name = "同期", reg.name
        elif reg is not None:
            n = split_version(reg.stem)[1] + 1
            while (name := f"{base}_{ymd}_v{n}.md") in used:
                n += 1
            status = "変更"
        else:
            status, name = "新規", src["name"]
        used.add(name)
        plan.append({**src, "name": name, "status": status, "reg": reg})

    bases = {p["base"] for p in plan}
    orphans = sorted(
        (f for f in reg_dir.glob("*.md") if split_version(f.stem)[0] not in bases),
        key=lambda f: f.name,
    )
    return plan, orphans


# --- 出力 ----------------------------------------------------------------------

def write_steps(steps: Path, changed: list[dict], new: list[dict],
                orphans: list[Path]) -> None:
    lines = [
        "# NotebookLM 更新手順",
        "",
        f"生成日時: {date.today().isoformat()}",
        "この手順を全部終えたら `python3 tools/build_notebooklm.py --do` を実行する。",
        "",
    ]
    num = 1
    if changed or orphans:
        lines += [f"## {num}. NotebookLMで削除するソース", ""]
        for p in changed:
            lines.append(f"- {p['reg'].name}")
        for f in orphans:
            lines.append(f"- {f.name}")
        lines += ["", "（NotebookLMのソース一覧に同じ名前が表示される。検索欄で名前を入れると見つけやすい）", ""]
        num += 1
    if changed or new:
        lines += [f"## {num}. NotebookLMへ一括ドラッグ&ドロップするファイル", "",
                  "（`for_notebooklm/upload/` を Finder で開き、以下を全選択してドロップ）", ""]
        for p in changed + new:
            lines.append(f"- {p['name']}")
        lines.append("")
    lines += [
        "---",
        "",
        "注意: `--do` するまで `upload/` とこのファイルは再実行でも上書きされない。",
        "その間にマニュアルを更新した場合は `python3 tools/build_notebooklm.py --redo-upload`",
        "でバッチを作り直すと変更を取り込める。",
        "",
    ]
    steps.write_text("\n".join(lines), encoding="utf-8")


# --- main ----------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="NotebookLMソースの自動生成と登録状態の管理",
    )
    parser.add_argument("--check", action="store_true",
                        help="書き換えず、latest/ が最新でなければ exit 1")
    parser.add_argument("--do", action="store_true",
                        help="NotebookLMへの再登録完了の申告。upload/をregistered/へ反映")
    parser.add_argument("--redo-upload", action="store_true",
                        help="保留中のバッチを捨てて、最新の変更で作り直す")
    args = parser.parse_args()

    with open(CONFIG, "rb") as f:
        config = tomllib.load(f)

    out_dir = ROOT / config.get("output_dir", "for_notebooklm")
    latest_dir = out_dir / "latest"
    reg_dir = out_dir / "registered"
    up_dir = out_dir / "upload"
    steps = out_dir / "更新手順.md"
    for d in (out_dir, latest_dir, reg_dir, up_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        rendered = render_sources(config.get("source", []))
    except FileNotFoundError as e:
        print(f"⚠️ ソースが見つかりません: {e}", file=sys.stderr)
        return 1

    plan, orphans = build_plan(rendered, reg_dir, date.today().isoformat())

    # --- --check: latest/ の鮮度だけ見る ---
    if args.check:
        problems: list[str] = []
        expected = {p["name"] for p in plan}
        for p in plan:
            dest = latest_dir / p["name"]
            if not dest.is_file() or dest.read_text(encoding="utf-8") != p["content"]:
                problems.append(f"古い/不足: {p['name']}")
        for f in latest_dir.glob("*.md"):
            if f.name not in expected:
                problems.append(f"余分: {f.name}")
        if problems:
            print("latest/ が古いです:", file=sys.stderr)
            for msg in problems:
                print(f"  {msg}", file=sys.stderr)
            return 1
        print("生成物は最新です。")
        return 0

    # --- --do: 「登録した」申告 → registered/ を更新 ---
    if args.do:
        batch = sorted(up_dir.glob("*.md"), key=lambda f: f.name)
        if not batch and not steps.exists():
            print("保留中のバッチはありません（すでに同期済み）。")
            return 0
        promoted: list[str] = []
        for f in batch:
            base, _ = split_version(f.stem)
            for old in reg_dir.glob("*.md"):
                if split_version(old.stem)[0] == base:
                    old.unlink()
            shutil.copy2(f, reg_dir / f.name)
            f.unlink()
            promoted.append(f.name)
        removed: list[str] = []
        bases = {p["base"] for p in plan}
        for f in reg_dir.glob("*.md"):
            if split_version(f.stem)[0] not in bases:
                f.unlink()
                removed.append(f.name)
        if steps.exists():
            steps.unlink()
        print(f"registered/ を更新しました（登録確認: {len(promoted)}個"
              + (f"、削除: {len(removed)}個" if removed else "") + "）。")
        print("次回変更時は通常どおり `python3 tools/build_notebooklm.py` を実行してください。")
        return 0

    # --- 通常実行 / --redo-upload: latest/ を常に更新 ---
    expected_names = {p["name"] for p in plan}
    for f in latest_dir.glob("*.md"):
        if f.name not in expected_names:
            f.unlink()
    for p in plan:
        (latest_dir / p["name"]).write_text(p["content"], encoding="utf-8")

    # バッチが保留中の間は upload/ と 更新手順.md を固定する
    if steps.exists() and not args.redo_upload:
        print(f"バッチが保留中です（{steps.relative_to(ROOT)} を参照）。")
        for p in plan:
            if p["status"] == "変更":
                print(f"  変更（未反映）: {p['reg'].name} → {p['name']}")
            elif p["status"] == "新規":
                print(f"  新規（未反映）: {p['name']}")
        for f in orphans:
            print(f"  削除（未反映）: {f.name}")
        print("バッチにこれらの変更を取り込むには: python3 tools/build_notebooklm.py --redo-upload")
        print("既存バッチで登録する: 更新手順.md の手順 → 完了後 --do")
        return 0

    for f in up_dir.glob("*.md"):
        f.unlink()
    if steps.exists():
        steps.unlink()

    changed = [p for p in plan if p["status"] == "変更"]
    new = [p for p in plan if p["status"] == "新規"]
    for p in changed:
        print(f"変更: {p['reg'].name} → {p['name']}")
    for p in new:
        print(f"新規: {p['name']}")
    for f in orphans:
        print(f"削除（NotebookLMから）: {f.name}")

    if not changed and not new and not orphans:
        print("NotebookLMは最新版と同期しています。再登録は不要です。")
        return 0

    for p in changed + new:
        shutil.copy2(latest_dir / p["name"], up_dir / p["name"])
    write_steps(steps, changed, new, orphans)
    print(f"\nupload/ に {len(changed) + len(new)}個 を用意しました。")
    print("更新手順.md の手順（旧ソース削除 → upload/ を一括ドラッグ&ドロップ）を")
    print("終えたら: python3 tools/build_notebooklm.py --do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
