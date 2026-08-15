# -*- coding: utf-8 -*-
"""
加数字前缀，使万卷语料和 SFT 文件按字典序均匀交替排列。

策略：185 个万卷文件 + 9 个 SFT 文件 ≈ 每 20 个万卷插 1 个 SFT

用法：
  直接右键运行（使用 BUILTIN 配置，默认 dry_run 预览）
  python 4_文件前缀交替排序.py --no-dry-run    # 实际执行改名
  python 4_文件前缀交替排序.py --undo            # 恢复原名
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =========================
# BUILTIN 配置
# =========================
BUILTIN_TARGET_DIR = r"..\..\AI_dataset\dataset\wanjuan\split_files_all_content_extract\score_22"
BUILTIN_DRY_RUN = True


def classify_files(directory: Path) -> Tuple[List[str], List[str]]:
    """返回 (wanjuan_list, sft_list)，各自按文件名排序。"""
    wanjuan: List[str] = []
    sft: List[str] = []
    for f in sorted(directory.iterdir()):
        if not f.is_file() or not f.name.endswith(".txt"):
            continue
        if f.name.startswith("wanjuan") or re.match(r"^\d+_wanjuan", f.name):
            wanjuan.append(f.name)
        elif f.name.startswith("distill") or re.match(r"^\d+_sft_", f.name):
            sft.append(f.name)
    return wanjuan, sft


def interleave(wanjuan: List[str], sft: List[str]) -> List[str]:
    """
    将 SFT 文件均匀插入万卷文件中。
    返回排序后的文件名列表（保持原名，不含前缀）。
    """
    if not sft:
        return wanjuan[:]
    if not wanjuan:
        return sft[:]

    w_count = len(wanjuan)
    s_count = len(sft)

    # 计算插入位置（等间隔）
    positions: List[int] = []
    for i in range(1, s_count + 1):
        pos = int(round(i * w_count / s_count))
        positions.append(pos)
    # 去重保序
    seen = set()
    unique_positions: List[int] = []
    for p in positions:
        if p not in seen:
            seen.add(p)
            unique_positions.append(p)
    positions = unique_positions[:s_count]

    result: List[str] = []
    sft_idx = 0
    for i in range(1, w_count + 1):
        result.append(wanjuan[i - 1])
        if sft_idx < len(positions) and i == positions[sft_idx]:
            result.append(sft[sft_idx])
            sft_idx += 1
    # 如果有多余 SFT 没插完，追加到末尾
    while sft_idx < s_count:
        result.append(sft[sft_idx])
        sft_idx += 1

    return result


def strip_prefix(name: str) -> str:
    """去掉已有的数字前缀（如 0001_wanjuan_... → wanjuan_...）。"""
    return re.sub(r"^\d+_(wanjuan_|sft_)?", "", name, count=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="加数字前缀，使万卷与 SFT 文件按字典序均匀交替。"
    )
    parser.add_argument(
        "--dir",
        default=BUILTIN_TARGET_DIR,
        help="目标目录，默认 score_22",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=BUILTIN_DRY_RUN,
        help="预览模式，不改名（默认开启）",
    )
    parser.add_argument(
        "--undo",
        action="store_true",
        help="恢复原名（去掉数字前缀）",
    )
    args = parser.parse_args()

    directory = Path(args.dir)
    if not directory.is_dir():
        print(f"错误: 目录不存在: {directory}", file=sys.stderr)
        return

    wanjuan, sft = classify_files(directory)
    print(f"万卷文件: {len(wanjuan)} 个")
    print(f"SFT 文件: {len(sft)} 个")

    if not wanjuan and not sft:
        print("目录下没有可识别的文件。")
        return

    if args.undo:
        # 恢复模式：去掉所有数字前缀
        renamed = 0
        print(f"\n{'=' * 50}")
        print("恢复原名模式:")
        print(f"{'=' * 50}")
        for fname in sorted(directory.iterdir()):
            if not fname.is_file():
                continue
            old = fname.name
            # 去掉 0001_ 或 0001_sft_ 或 0001_wanjuan_ 前缀
            new = re.sub(r"^\d+_(?:sft_|wanjuan_)?", "", old, count=1)
            if new == old or new.startswith("wanjuan") or new.startswith("distill"):
                # 已经是原名或恢复后不对，跳过
                if new == old:
                    continue
            if args.dry_run:
                print(f"  [预览] {old}  →  {new}")
                renamed += 1
            else:
                old_path = directory / old
                new_path = directory / new
                if new_path.exists():
                    print(f"  [跳过] 目标已存在: {new}")
                    continue
                old_path.rename(new_path)
                renamed += 1
                print(f"  [恢复] {old}  →  {new}")
        print(f"\n{'=' * 50}")
        print(f"{'DRY RUN - ' if args.dry_run else ''}恢复完成: {renamed} 个文件")
        print(f"{'=' * 50}")
        return

    # 正常模式：加前缀交替排序
    # 1. 先恢复原名（去掉之前加过的前缀）
    clean_wanjuan: List[str] = []
    clean_sft: List[str] = []
    for f in sorted(directory.iterdir()):
        if not f.is_file() or not f.name.endswith(".txt"):
            continue
        base = strip_prefix(f.name)
        if f.name.startswith("wanjuan") or (re.match(r"^\d+_wanjuan", f.name)):
            clean_wanjuan.append(f.name)
        elif f.name.startswith("distill") or (re.match(r"^\d+_sft_", f.name)):
            clean_sft.append(f.name)
        elif base.startswith("wanjuan"):
            clean_wanjuan.append(f.name)
        elif base.startswith("distill"):
            clean_sft.append(f.name)

    # 重新分类（基于去掉前缀后的原始名）
    raw_wanjuan: List[str] = []
    raw_sft: List[str] = []
    for f in sorted(directory.iterdir()):
        if not f.is_file() or not f.name.endswith(".txt"):
            continue
        base = strip_prefix(f.name)
        if base.startswith("wanjuan"):
            raw_wanjuan.append(f.name)
        elif base.startswith("distill"):
            raw_sft.append(f.name)

    # 按原始名排序（这样不管当前有无前缀，顺序一致）
    raw_wanjuan.sort(key=lambda x: strip_prefix(x))
    raw_sft.sort(key=lambda x: strip_prefix(x))

    print(f"\n万卷文件(去前缀后): {len(raw_wanjuan)} 个")
    print(f"SFT 文件(去前缀后): {len(raw_sft)} 个")

    if not raw_wanjuan:
        print("没有找到万卷文件，跳过。")
        return

    # 生成交替顺序
    ordered = interleave(raw_wanjuan, raw_sft)
    total = len(ordered)
    print(f"交替后总文件数: {total}")
    print()

    # 执行重命名
    digits = len(str(total))
    renamed = 0
    skipped = 0

    for idx, fname in enumerate(ordered, start=1):
        prefix = f"{idx:0{digits}d}"
        old_path = directory / fname
        if not old_path.exists():
            print(f"  [警告] 文件不存在: {fname}")
            continue

        # 新文件名：前缀_原始名
        base = strip_prefix(fname)
        new_name = f"{prefix}_{base}"
        new_path = directory / new_name

        if old_path == new_path:
            skipped += 1
            continue

        if new_path.exists():
            print(f"  [跳过] 目标已存在: {new_name}")
            skipped += 1
            continue

        if args.dry_run:
            tag = "SFT" if fname in raw_sft else "万卷"
            print(f"  [预览] [{tag}] {fname:70s} → {new_name}")
            renamed += 1
        else:
            tag = "SFT" if fname in raw_sft else "万卷"
            old_path.rename(new_path)
            renamed += 1
            print(f"  [改名] [{tag}] {fname:70s} → {new_name}")

    print(f"\n{'=' * 50}")
    if args.dry_run:
        print(f"DRY RUN - 未实际修改")
    else:
        print("改名完成:")
    print(f"  重命名: {renamed} 个文件")
    if skipped:
        print(f"  跳过:   {skipped} 个文件")
    print(f"  交替序列: 万卷≈每 {len(raw_wanjuan) // max(1, len(raw_sft))} 个插 1 个 SFT")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
