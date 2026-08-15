# -*- coding: utf-8 -*-
"""
按 token 长度逐行分桶（多进程版本）：
1) 子进程按“文件列表分片”并行处理，先写各自临时目录
2) 主进程统一把临时文件合并到正式桶分片
3) 不做中断恢复，不删除源文件
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import queue
import re
import shutil
import sys
import tempfile
import time
from multiprocessing import Manager, Pool, cpu_count
from pathlib import Path
from typing import Callable

from tqdm import tqdm


DEFAULT_INPUT_DIR = r"..\..\AI_dataset\dataset\wanjuan\split_files_all_content"
DEFAULT_OUTPUT_ROOT = r"..\..\AI_dataset\dataset\wanjuan"
DEFAULT_BUCKETS = [128, 256, 384, 512, 768, 1024, 1536, 2048]
DEFAULT_GLOB = "*.txt"
DEFAULT_ENCODING = "utf-8"
DEFAULT_VOCAB = r"..\fan-llm\vocab_files\final_vocab_wanjuan_cn_40000.json"
DEFAULT_TOKENIZER_DIR = r"..\fan-llm-tokenizer"
DEFAULT_DRY_RUN = True
DEFAULT_MAX_LINES_PER_NEW_FILE = 20000
DEFAULT_NUM_PROCESSES = max(1, min(32, cpu_count()))
TMP_ROOT_NAME = ".tmp_bucket_split_mp"


def _build_token_len_fn(vocab_path: str, tokenizer_dir: str) -> tuple[Callable[[str], int], str]:
    try:
        tok_dir = Path(tokenizer_dir)
        if tok_dir.is_dir():
            s = str(tok_dir)
            if s not in sys.path:
                sys.path.insert(0, s)
        from tk.tokenizer import FanTokenizer  # type: ignore

        tokenizer = FanTokenizer(vocab_file_path=vocab_path)

        def _token_len(text: str) -> int:
            return len(tokenizer.text_to_ids(text.rstrip("\n")))

        return _token_len, "fan_tokenizer"
    except Exception:
        def _char_len(text: str) -> int:
            return len(text.rstrip("\n"))

        return _char_len, "char_fallback"


def _pick_bucket(value: int, buckets: list[int]) -> str:
    for b in buckets:
        if value <= b:
            return f"{b}桶"
    return f"over_{buckets[-1]}"


def _iter_files(input_dir: Path, pattern: str) -> list[Path]:
    return sorted([Path(p) for p in glob.glob(str(input_dir / pattern)) if Path(p).is_file()])


def _count_lines(fp: Path) -> int:
    n = 0
    with open(fp, "r", encoding="utf-8", errors="replace") as f:
        for _ in f:
            n += 1
    return n


def _list_bucket_parts(bucket_dir: Path, bucket_name: str) -> list[Path]:
    pat = re.compile(rf"^{re.escape(bucket_name)}_part_(\d+)\.txt$")
    pairs: list[tuple[int, Path]] = []
    for p in bucket_dir.glob("*.txt"):
        m = pat.match(p.name)
        if m:
            pairs.append((int(m.group(1)), p))
    pairs.sort(key=lambda x: x[0])
    return [x[1] for x in pairs]


def _append_temp_to_bucket_parts(
    temp_file: Path,
    bucket_dir: Path,
    bucket_name: str,
    max_lines_per_file: int,
) -> int:
    bucket_dir.mkdir(parents=True, exist_ok=True)
    parts = _list_bucket_parts(bucket_dir, bucket_name)
    if parts:
        current = parts[-1]
        current_idx = int(current.stem.split("_part_")[-1])
        current_count = _count_lines(current)
    else:
        current = None
        current_idx = 0
        current_count = max_lines_per_file

    out_f = None
    written = 0
    try:
        with open(temp_file, "r", encoding="utf-8", errors="replace") as src:
            for line in src:
                if current_count >= max_lines_per_file:
                    if out_f:
                        out_f.close()
                        out_f = None
                    current_idx += 1
                    current = bucket_dir / f"{bucket_name}_part_{current_idx:06d}.txt"
                    current_count = _count_lines(current) if current.exists() else 0
                if out_f is None:
                    out_f = open(current, "a", encoding="utf-8")
                out_f.write(line.rstrip("\n") + "\n")
                current_count += 1
                written += 1
    finally:
        if out_f:
            out_f.close()
    return written


def _split_file_list_for_workers(file_list: list[Path], n: int) -> list[list[Path]]:
    if n <= 0:
        n = 1
    total = len(file_list)
    if total == 0:
        return [[] for _ in range(n)]
    base, extra = divmod(total, n)
    out: list[list[Path]] = []
    idx = 0
    for i in range(n):
        take = base + (1 if i < extra else 0)
        out.append(file_list[idx: idx + take])
        idx += take
    return out


def _worker_process_assigned_files(args: tuple) -> dict:
    (
        worker_id,
        file_paths,
        worker_tmp_dir_str,
        buckets,
        encoding,
        vocab_file,
        tokenizer_dir,
        dry_run,
        progress_queue,
    ) = args

    worker_tmp_dir = Path(worker_tmp_dir_str)
    token_len_fn, mode = _build_token_len_fn(vocab_file, tokenizer_dir)
    stats = {
        "worker_id": worker_id,
        "token_mode": mode,
        "processed_files": 0,
        "failed_files": 0,
        "total_in": 0,
        "total_valid": 0,
        "bucket_counts": {},
        "error_files": [],
    }
    writers: dict[str, object] = {}
    try:
        if not dry_run:
            worker_tmp_dir.mkdir(parents=True, exist_ok=True)
        for fp in file_paths:
            try:
                file_in = 0
                file_valid = 0
                with open(fp, "r", encoding=encoding, errors="replace") as f:
                    for line in f:
                        file_in += 1
                        raw = line.rstrip("\n")
                        if not raw.strip():
                            continue
                        bucket = _pick_bucket(token_len_fn(raw), buckets)
                        if not dry_run:
                            if bucket not in writers:
                                writers[bucket] = open(worker_tmp_dir / f"{bucket}.tmp", "a", encoding="utf-8")
                            writers[bucket].write(raw + "\n")
                        stats["bucket_counts"][bucket] = stats["bucket_counts"].get(bucket, 0) + 1
                        file_valid += 1
                stats["processed_files"] += 1
                stats["total_in"] += file_in
                stats["total_valid"] += file_valid
                progress_queue.put(("file_done", 1))
                progress_queue.put(("line_done", file_in))
            except Exception as e:
                stats["failed_files"] += 1
                stats["error_files"].append(f"{fp.name}: {e}")
                progress_queue.put(("file_done", 1))
    finally:
        for w in writers.values():
            w.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="按 token 长度逐行分桶并写新文件（多进程版本）")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR, help="输入目录（混合长度样本目录）")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="输出根目录（创建 *桶 目录和分片文件）")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help="文件匹配模式，默认 *.txt")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING, help="文件编码，默认 utf-8")
    parser.add_argument("--buckets", default=",".join(str(x) for x in DEFAULT_BUCKETS), help="桶边界，如 128,256,512,1024")
    parser.add_argument("--vocab-file", default=DEFAULT_VOCAB, help="FanTokenizer 词表路径")
    parser.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR, help="fan_tokenizer.py 所在目录")
    parser.add_argument("--max-lines-per-file", type=int, default=DEFAULT_MAX_LINES_PER_NEW_FILE, help="每个新分片文件最多行数")
    parser.add_argument("--num-processes", type=int, default=DEFAULT_NUM_PROCESSES, help="并行进程数")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=DEFAULT_DRY_RUN, help="仅统计，不落盘")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    output_root.mkdir(parents=True, exist_ok=True)

    buckets = sorted({int(x.strip()) for x in args.buckets.split(",") if x.strip()})
    if not buckets:
        raise ValueError("buckets 不能为空")

    files = _iter_files(input_dir, args.glob)
    if not files:
        print(f"未匹配到文件: {input_dir} | pattern={args.glob}")
        return

    num_processes = max(1, min(args.num_processes, len(files)))
    file_shards = _split_file_list_for_workers(files, num_processes)

    print(f"输入目录: {input_dir}")
    print(f"输出根目录: {output_root}")
    print(f"分桶边界: {buckets}")
    print(f"每个新文件最大行数: {args.max_lines_per_file}")
    print(f"并行进程数: {num_processes}")
    print(f"dry_run: {args.dry_run}")
    print(f"匹配文件数: {len(files)}")
    print("说明: 本脚本不会删除任何源文件。")

    tmp_root = Path(tempfile.mkdtemp(prefix=TMP_ROOT_NAME + "_", dir=str(output_root)))
    started_at = time.time()
    manager = Manager()
    progress_queue = manager.Queue()

    worker_args = []
    worker_tmp_dirs: list[Path] = []
    for i, shard in enumerate(file_shards):
        w_tmp = tmp_root / f"worker_{i:03d}"
        worker_tmp_dirs.append(w_tmp)
        worker_args.append(
            (
                i,
                shard,
                str(w_tmp),
                buckets,
                args.encoding,
                args.vocab_file,
                args.tokenizer_dir,
                args.dry_run,
                progress_queue,
            )
        )

    results = []
    total_lines_seen = 0
    try:
        with (
            Pool(processes=num_processes) as pool,
            tqdm(
                total=len(files),
                desc="并行处理(按文件)",
                unit="文件",
                dynamic_ncols=True,
                mininterval=0.2,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            ) as pbar,
        ):
            async_results = [pool.apply_async(_worker_process_assigned_files, (wa,)) for wa in worker_args]
            while not all(t.ready() for t in async_results):
                try:
                    kind, val = progress_queue.get(timeout=0.15)
                    if kind == "file_done":
                        pbar.update(int(val))
                    elif kind == "line_done":
                        total_lines_seen += int(val)
                except queue.Empty:
                    pass
            while True:
                try:
                    kind, val = progress_queue.get_nowait()
                    if kind == "file_done":
                        pbar.update(int(val))
                    elif kind == "line_done":
                        total_lines_seen += int(val)
                except queue.Empty:
                    break

            results = [t.get() for t in async_results]

        total_in = sum(int(r["total_in"]) for r in results)
        total_valid = sum(int(r["total_valid"]) for r in results)
        failed_files = sum(int(r["failed_files"]) for r in results)
        processed_files = sum(int(r["processed_files"]) for r in results)
        merged_bucket_counts: dict[str, int] = {}
        for r in results:
            bc = r.get("bucket_counts", {})
            for k, v in bc.items():
                merged_bucket_counts[k] = merged_bucket_counts.get(k, 0) + int(v)

        if not args.dry_run:
            print("\n开始合并 worker 临时文件到最终桶目录...")
            committed_total = 0
            for bucket in sorted(merged_bucket_counts.keys()):
                bucket_dir = output_root / bucket / input_dir.name
                for wtmp in worker_tmp_dirs:
                    temp_file = wtmp / f"{bucket}.tmp"
                    if not temp_file.exists():
                        continue
                    committed_total += _append_temp_to_bucket_parts(
                        temp_file=temp_file,
                        bucket_dir=bucket_dir,
                        bucket_name=bucket,
                        max_lines_per_file=args.max_lines_per_file,
                    )
            if committed_total != total_valid:
                raise RuntimeError(f"合并行数不一致: committed={committed_total}, total_valid={total_valid}")

        print("\n==== 完成 ====")
        print(f"处理文件: {len(files)}")
        print(f"成功文件: {processed_files}")
        print(f"失败文件: {failed_files}")
        print(f"源文件总行数: {total_in}")
        print(f"有效行数: {total_valid}")
        print(f"进度队列累计行数: {total_lines_seen}")
        print("全局分桶统计:")
        for k, v in sorted(merged_bucket_counts.items()):
            print(f"  {k}: {v}")
        print(f"总耗时: {time.time() - started_at:.2f}s")
        print("源文件删除: 关闭（始终保留源文件）")

        all_errors = []
        for r in results:
            all_errors.extend(r.get("error_files", []))
        if all_errors:
            print("失败详情:")
            for msg in all_errors[:50]:
                print(f"  - {msg}")
            if len(all_errors) > 50:
                print(f"  ... 其余 {len(all_errors) - 50} 条已省略")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()

