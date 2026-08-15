# -*- coding: utf-8 -*-
"""
按 token 长度对单文件逐行分桶，输出到原文件所在目录。

桶边界：128 / 256 / 384 / 512 / 768 / 1024 / 1536 / 2048 / over_2048
输出文件名格式：{原文件名_token_128.txt}

用法：
  直接右键运行（使用 BUILTIN 配置）
  或命令行传参：
    python 按token长度分桶SFT文件.py --no-dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =========================
# BUILTIN 配置（按需修改）
# =========================
BUILTIN_INPUT_FILE = r"..\..\AI_dataset\dataset\wiki\simplified_all_chinese\distill_r1_110k_sft_format.txt"
BUILTIN_DRY_RUN = False

# FanTokenizer
BUILTIN_TOKENIZER_PY = r"..\fan-llm-tokenizer"
BUILTIN_TOKENIZER_VOCAB = r"..\fan-llm\vocab_files\final_vocab_wanjuan_cn_40000.json"

# 并发
BUILTIN_WORKERS = 4

# 分桶边界（沿用万卷方案）
BUCKET_SPECS: List[Tuple[str, int, Optional[int]]] = [
    ("128", 1, 128),
    ("256", 129, 256),
    ("384", 257, 384),
    ("512", 385, 512),
    ("768", 513, 768),
    ("1024", 769, 1024),
    ("1536", 1025, 1536),
    ("2048", 1537, 2048),
    ("over_2048", 2049, None),
]


def token_bucket(token_count: int) -> str:
    if token_count <= 0:
        return "128"
    for name, low, high in BUCKET_SPECS:
        if high is None:
            if token_count >= low:
                return name
        elif low <= token_count <= high:
            return name
    return "over_2048"


# =================
# 子进程：只做计算
# =================
_TOK = None


def _init_worker(tokenizer_py: str, vocab_path: str) -> None:
    global _TOK
    tok_dir = tokenizer_py if os.path.isdir(tokenizer_py) else os.path.dirname(tokenizer_py)
    if tok_dir not in sys.path:
        sys.path.insert(0, tok_dir)
    from tk.tokenizer import FanTokenizer  # type: ignore

    _TOK = FanTokenizer(vocab_file_path=vocab_path)


def _worker_one(args: Tuple[int, str]) -> Tuple[int, str]:
    idx, line = args
    global _TOK
    try:
        token_count = len(_TOK.text_to_ids(line.rstrip("\n"))) if _TOK is not None else len(line)
    except Exception:
        token_count = 0
    bucket = token_bucket(token_count)
    return idx, bucket


def bucket_file(
    input_path: Path,
    workers: int = 4,
    dry_run: bool = True,
) -> Dict[str, int]:
    """
    逐行读取 input_path，计算 token 长度并分桶。
    返回 {桶标签: 行数} 统计。
    """
    # 读取所有行，过滤掉空行（原始文件奇偶行交错有空行）
    with open(input_path, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = [line.rstrip("\n") for line in f]
    total_raw = len(raw_lines)
    lines = [l for l in raw_lines if l.strip()]
    skipped_empty = total_raw - len(lines)
    print(f"总行数(含空行): {total_raw}，有效行: {len(lines)}，跳过空行: {skipped_empty}")
    total = len(lines)
    if total == 0:
        return {}
    # 分桶统计
    bucket_counts: Dict[str, int] = {name: 0 for name, _, _ in BUCKET_SPECS}
    # 桶文件名写入句柄
    output_dir = input_path.parent
    stem = input_path.stem  # distill_r1_110k_sft_format
    writers: Dict[str, object] = {}

    try:
        # 打开各桶输出文件（追加模式，支持中断续写）
        for name, _, _ in BUCKET_SPECS:
            out_path = output_dir / f"{stem}_token_{name}.txt"
            if dry_run:
                writers[name] = None
            else:
                writers[name] = open(out_path, "a", encoding="utf-8")

        # 多进程计算 token 长度
        tasks = [(i, lines[i]) for i in range(total)]
        batch_size = max(1, min(5000, total // (workers * 4) + 1))
        processed = 0

        with ProcessPoolExecutor(
            max_workers=max(1, workers),
            initializer=_init_worker,
            initargs=(BUILTIN_TOKENIZER_PY, BUILTIN_TOKENIZER_VOCAB),
        ) as ex:
            # 分批提交，避免一次性提交 110k 个 future 占用过多内存
            for batch_start in range(0, total, batch_size):
                batch_end = min(batch_start + batch_size, total)
                batch_tasks = tasks[batch_start:batch_end]
                futures = {ex.submit(_worker_one, t): t[0] for t in batch_tasks}

                for fut in as_completed(futures):
                    idx, bucket = fut.result()
                    bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

                    if not dry_run:
                        w = writers.get(bucket)
                        if w is not None:
                            # type: ignore[union-attr]
                            w.write(lines[idx] + "\n")

                    processed += 1

                # 每批完成后刷盘
                if not dry_run:
                    for w in writers.values():
                        if w is not None:
                            w.flush()  # type: ignore[union-attr]

                pct = processed / total * 100
                print(f"  进度: {processed}/{total} ({pct:.1f}%)")

    finally:
        if not dry_run:
            for w in writers.values():
                if w is not None:
                    w.close()  # type: ignore[union-attr]

    return bucket_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="按 token 长度对单文件逐行分桶，输出到原文件所在目录。"
    )
    parser.add_argument(
        "--input-file",
        default=BUILTIN_INPUT_FILE,
        help="输入文件路径，默认使用 BUILTIN_INPUT_FILE",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=BUILTIN_WORKERS,
        help="并行进程数，默认 4",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=BUILTIN_DRY_RUN,
        help="预览模式，不实际写入（默认开启）",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.is_file():
        print(f"错误: 文件不存在: {input_path}", file=sys.stderr)
        return

    output_dir = input_path.parent
    stem = input_path.stem

    print(f"输入文件: {input_path}")
    print(f"输出目录: {output_dir}")
    print(f"输出格式: {stem}_token_{{桶标签}}.txt")
    print(f"workers:  {args.workers}")
    print(f"dry_run:  {args.dry_run}")
    print(f"桶边界:   {', '.join(name for name, _, _ in BUCKET_SPECS)}")
    print()

    start_ts = time.time()
    bucket_counts = bucket_file(
        input_path=input_path,
        workers=args.workers,
        dry_run=args.dry_run,
    )
    elapsed = time.time() - start_ts

    if not bucket_counts:
        print("文件为空，无输出。")
        return

    total_lines = sum(bucket_counts.values())

    # 预览各桶文件路径
    print(f"\n{'=' * 50}")
    if args.dry_run:
        print("DRY RUN 统计（未实际写入）:")
    else:
        print("分桶完成:")
    print(f"  总行数: {total_lines}")
    print(f"  耗时: {elapsed:.1f} 秒")
    print()

    for name, _, _ in BUCKET_SPECS:
        count = bucket_counts.get(name, 0)
        out_path = output_dir / f"{stem}_token_{name}.txt"
        if args.dry_run:
            print(f"  token_{name}: {count:>6} 行 → {out_path.name}")
        else:
            size = out_path.stat().st_size if out_path.exists() else 0
            print(f"  token_{name}: {count:>6} 行 → {out_path.name} ({size / 1024:.1f} KB)")

    print(f"\n{'=' * 50}")


if __name__ == "__main__":
    main()
