# -*- coding: utf-8 -*-
"""
按 token 长度“逐行”分桶写新文件（每新文件最多 N 行），并支持中断后重跑。

事务语义（单源文件级）：
1) 先把该源文件按桶写到临时目录
2) 源文件全部处理成功后，再一次性并入正式分片文件（续写未满分片）
3) 并入成功后删除源文件与该临时目录

中断重跑策略：
- 若发现某源文件对应临时目录残留，会先删除该临时目录，然后重头处理该源文件。
- 因为源文件仅在“提交成功后”才删除，所以不会丢数据，也不会重复提交。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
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
DEFAULT_DRY_RUN = True  # 默认先看效果，不落盘
DEFAULT_MAX_LINES_PER_NEW_FILE = 100000
TMP_ROOT_NAME = ".tmp_bucket_split"
LOCK_FILE_NAME = ".bucket_split_commit_lock.json"
FLUSH_CHECKPOINT_EVERY = 1000
PROGRESS_UPDATE_EVERY_LINES = 200
PROGRESS_MIN_INTERVAL_SEC = 0.5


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
    return sorted([p for p in input_dir.glob(pattern) if p.is_file()])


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


def _write_lock(lock_file: Path, source_file: Path, temp_dir: Path, status: str) -> None:
    payload = {
        "status": status,
        "source_file": str(source_file),
        "temp_dir": str(temp_dir),
    }
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _update_lock(lock_file: Path, patch: dict) -> None:
    state = {}
    if lock_file.exists():
        try:
            with open(lock_file, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = {}
    state.update(patch)
    with open(lock_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _set_bucket_line_checkpoint(lock_file: Path, bucket: str, line_no: int) -> None:
    state = {}
    if lock_file.exists():
        with open(lock_file, "r", encoding="utf-8") as f:
            state = json.load(f)
    bp = state.get("buckets_progress") or {}
    row = bp.get(bucket) or {"done": False, "current_temp_line": 0}
    row["current_temp_line"] = int(line_no)
    bp[bucket] = row
    state["buckets_progress"] = bp
    with open(lock_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _set_bucket_done(lock_file: Path, bucket: str) -> None:
    state = {}
    if lock_file.exists():
        with open(lock_file, "r", encoding="utf-8") as f:
            state = json.load(f)
    bp = state.get("buckets_progress") or {}
    row = bp.get(bucket) or {"done": False, "current_temp_line": 0}
    row["done"] = True
    bp[bucket] = row
    state["buckets_progress"] = bp
    with open(lock_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _clear_lock(lock_file: Path) -> None:
    if lock_file.exists():
        lock_file.unlink()


def _recover_from_lock(lock_file: Path) -> None:
    """
    状态机恢复策略：
    - building_tmp: 删除临时目录，保留源文件，重做该源文件
    - flushing_tmp: 删除临时目录，保留源文件，重做该源文件（允许极小重复）
    - cleanup_done:
      * source 已删 temp 未删 -> 删 temp
      * source 未删 temp 已删 -> 删 source
      * source 与 temp 都在 -> 都删
    恢复完成后删除锁文件。
    """
    if not lock_file.exists():
        return
    try:
        with open(lock_file, "r", encoding="utf-8") as f:
            state = json.load(f)
        status = str(state.get("status", "")).strip()
        source = Path(str(state.get("source_file", "")))
        temp_dir = Path(str(state.get("temp_dir", "")))
        source_exists = source.exists()
        temp_exists = temp_dir.exists()
        print(f"[恢复] 检测到锁文件: status={status}, source_exists={source_exists}, temp_exists={temp_exists}")

        if status == "building_tmp":
            if temp_exists:
                shutil.rmtree(temp_dir, ignore_errors=True)
                print(f"[恢复] 已删除临时目录（building_tmp）: {temp_dir}")
            print(f"[恢复] 保留源文件重做: {source}")
            _clear_lock(lock_file)
            print("[恢复] 锁文件已清除")
        elif status == "flushing_tmp":
            # flushing_tmp 需要保留临时文件用于断点续写，不在此处清锁
            print("[恢复] 检测到 flushing_tmp，保留锁与临时目录，后续将按断点继续合并")
            return
        elif status == "cleanup_done":
            if source_exists and not temp_exists:
                source.unlink()
                print(f"[恢复] 已删除源文件: {source}")
            elif (not source_exists) and temp_exists:
                shutil.rmtree(temp_dir, ignore_errors=True)
                print(f"[恢复] 已删除临时目录: {temp_dir}")
            elif source_exists and temp_exists:
                source.unlink()
                shutil.rmtree(temp_dir, ignore_errors=True)
                print(f"[恢复] 已删除源文件与临时目录: {source} | {temp_dir}")
        else:
            print(f"[恢复] 未知状态，清理临时并保留源文件: {status}")
            if temp_exists:
                shutil.rmtree(temp_dir, ignore_errors=True)
            _clear_lock(lock_file)
            print("[恢复] 锁文件已清除")
    except Exception as e:
        print(f"[恢复] 锁恢复失败，保留锁文件: {e}")


def _append_temp_to_bucket_parts(
    temp_file: Path,
    bucket_dir: Path,
    bucket_name: str,
    max_lines_per_file: int,
) -> int:
    """
    续写规则：
    - 优先续写最后一个未满分片
    - 满了自动新建下一个分片
    返回实际写入行数
    """
    bucket_dir.mkdir(parents=True, exist_ok=True)
    parts = _list_bucket_parts(bucket_dir, bucket_name)

    if parts:
        current = parts[-1]
        current_idx = int(current.stem.split("_part_")[-1])
        current_count = _count_lines(current)
    else:
        current = None
        current_idx = 0
        current_count = max_lines_per_file  # 触发创建新分片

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


def _tail_lines(path: Path, n: int) -> list[str]:
    if not path.exists() or n <= 0:
        return []
    lines: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            lines.append(line.rstrip("\n"))
            if len(lines) > n:
                lines.pop(0)
    return lines


def _read_temp_slice(path: Path, start_line: int, max_lines: int) -> list[str]:
    out: list[str] = []
    if max_lines <= 0:
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if idx < start_line:
                continue
            out.append(line.rstrip("\n"))
            if len(out) >= max_lines:
                break
    return out


def _truncate_last_line(path: Path) -> None:
    if not path.exists():
        return
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size <= 0:
            return
        pos = size - 1
        # 跳过末尾换行
        while pos >= 0:
            f.seek(pos)
            if f.read(1) not in (b"\n", b"\r"):
                break
            pos -= 1
        if pos < 0:
            f.truncate(0)
            return
        # 找上一行分隔
        while pos >= 0:
            f.seek(pos)
            if f.read(1) in (b"\n", b"\r"):
                f.truncate(pos + 1)
                return
            pos -= 1
        f.truncate(0)


def _longest_overlap(tail: list[str], head: list[str], limit: int = 1000) -> int:
    m = min(len(tail), len(head), limit)
    for k in range(m, 0, -1):
        if tail[-k:] == head[:k]:
            return k
    return 0


def _append_temp_to_bucket_parts_resume(
    temp_file: Path,
    bucket_dir: Path,
    bucket_name: str,
    max_lines_per_file: int,
    start_line: int,
    checkpoint_cb=None,
) -> int:
    """
    断点续写版本：
    - 每 1000 行更新 current_temp_line
    - 基于目标文件尾部 1000 行与 temp 待写段做重叠检测，减少重复
    - 写入前删除目标文件最后一行，并从重复行重写
    """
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

    # overlap 检测
    if current is not None and current.exists():
        tail = _tail_lines(current, 1000)
        head = _read_temp_slice(temp_file, start_line, 1000)
        overlap = _longest_overlap(tail, head, limit=1000)
        if overlap > 0:
            start_line = start_line + overlap
            _truncate_last_line(current)
            current_count = _count_lines(current)
            start_line = max(0, start_line - 1)

    out_f = None
    written = 0
    line_no = 0
    try:
        with open(temp_file, "r", encoding="utf-8", errors="replace") as src:
            for line in src:
                if line_no < start_line:
                    line_no += 1
                    continue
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
                line_no += 1
                if written % FLUSH_CHECKPOINT_EVERY == 0 and checkpoint_cb is not None:
                    checkpoint_cb(line_no)
    finally:
        if out_f:
            out_f.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="按 token 长度逐行分桶并写新文件（支持中断重跑）")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR, help="输入目录（混合长度样本目录）")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="输出根目录（创建 *桶 目录和分片文件）")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help="文件匹配模式，默认 *.txt")
    parser.add_argument("--encoding", default=DEFAULT_ENCODING, help="文件编码，默认 utf-8")
    parser.add_argument("--buckets", default=",".join(str(x) for x in DEFAULT_BUCKETS), help="桶边界，如 128,256,512,1024")
    parser.add_argument("--vocab-file", default=DEFAULT_VOCAB, help="FanTokenizer 词表路径")
    parser.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR, help="fan_tokenizer.py 所在目录")
    parser.add_argument("--max-lines-per-file", type=int, default=DEFAULT_MAX_LINES_PER_NEW_FILE, help="每个新分片文件最多行数")
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=DEFAULT_DRY_RUN, help="仅打印，不写盘、不删源文件")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    output_root.mkdir(parents=True, exist_ok=True)

    buckets = sorted({int(x.strip()) for x in args.buckets.split(",") if x.strip()})
    if not buckets:
        raise ValueError("buckets 不能为空")

    token_len_fn, mode = _build_token_len_fn(args.vocab_file, args.tokenizer_dir)
    files = _iter_files(input_dir, args.glob)

    print(f"token长度模式: {mode}")
    print(f"输入目录: {input_dir}")
    print(f"输出根目录: {output_root}")
    print(f"分桶边界: {buckets}")
    print(f"每个新文件最大行数: {args.max_lines_per_file}")
    print(f"dry_run: {args.dry_run}")
    print(f"匹配文件数: {len(files)}")
    if not files:
        return

    tmp_root = output_root / TMP_ROOT_NAME
    lock_file = output_root / LOCK_FILE_NAME
    if not args.dry_run:
        tmp_root.mkdir(parents=True, exist_ok=True)
        _recover_from_lock(lock_file)
        # 若上次中断在 flushing_tmp，先按断点续写并完成清理，再进入常规遍历
        if lock_file.exists():
            try:
                with open(lock_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                if state.get("status") == "flushing_tmp":
                    source = Path(state.get("source_file", ""))
                    temp_dir = Path(state.get("temp_dir", ""))
                    bp = state.get("buckets_progress") or {}
                    if source.exists() and temp_dir.exists() and bp:
                        pending = [b for b, meta in bp.items() if not bool(meta.get("done", False))]
                        for bucket in sorted(pending):
                            start_line = int((bp.get(bucket) or {}).get("current_temp_line", 0))
                            temp_file = temp_dir / f"{bucket}.tmp"
                            bucket_dir = output_root / bucket / input_dir.name
                            _append_temp_to_bucket_parts_resume(
                                temp_file=temp_file,
                                bucket_dir=bucket_dir,
                                bucket_name=bucket,
                                max_lines_per_file=args.max_lines_per_file,
                                start_line=start_line,
                                checkpoint_cb=lambda ln, b=bucket: _set_bucket_line_checkpoint(lock_file, b, ln),
                            )
                            _set_bucket_done(lock_file, bucket)
                        _write_lock(lock_file, source, temp_dir, "cleanup_done")
                        if source.exists():
                            source.unlink()
                        if temp_dir.exists():
                            shutil.rmtree(temp_dir, ignore_errors=True)
                        _clear_lock(lock_file)
            except Exception as e:
                print(f"[恢复] flushing_tmp 续写失败，保留锁等待下次恢复: {e}")

    skipped = failed = deleted = total_in = total_valid = 0
    total_bucket_counts: dict[str, int] = {}

    total_files = len(files)

    for i, fp in enumerate(files, start=1):
        try:
            file_tag = hashlib.md5(str(fp.resolve()).encode("utf-8")).hexdigest()[:16]
            file_tmp_dir = tmp_root / file_tag
            file_in = file_valid = 0
            file_bucket_counts: dict[str, int] = {}

            if not args.dry_run:
                _write_lock(lock_file, fp, file_tmp_dir, "building_tmp")
                if file_tmp_dir.exists():
                    shutil.rmtree(file_tmp_dir, ignore_errors=True)
                file_tmp_dir.mkdir(parents=True, exist_ok=True)

            tmp_writers = {}
            total_lines_in_file = _count_lines(fp)
            line_bar = tqdm(
                total=total_lines_in_file,
                desc=f"当前文件[{i}/{total_files}]",
                unit="行",
                ncols=110,
                leave=True,
                position=0,
                mininterval=PROGRESS_MIN_INTERVAL_SEC,
                dynamic_ncols=True,
            )
            start_ts = time.time()
            last_progress_update_ts = start_ts
            with open(fp, "r", encoding=args.encoding, errors="replace") as f:
                for line in f:
                    file_in += 1
                    raw = line.rstrip("\n")
                    if not raw.strip():
                        line_bar.update(1)
                        continue
                    bucket = _pick_bucket(token_len_fn(raw), buckets)
                    file_bucket_counts[bucket] = file_bucket_counts.get(bucket, 0) + 1
                    total_bucket_counts[bucket] = total_bucket_counts.get(bucket, 0) + 1
                    if not args.dry_run:
                        if bucket not in tmp_writers:
                            tmp_writers[bucket] = open(file_tmp_dir / f"{bucket}.tmp", "a", encoding="utf-8")
                        tmp_writers[bucket].write(raw + "\n")
                    file_valid += 1
                    line_bar.update(1)
                    now_ts = time.time()
                    if (
                        file_in % PROGRESS_UPDATE_EVERY_LINES == 0
                        or (now_ts - last_progress_update_ts) >= PROGRESS_MIN_INTERVAL_SEC
                        or file_in == total_lines_in_file
                    ):
                        last_progress_update_ts = now_ts
            for w in tmp_writers.values():
                w.close()
            line_bar.close()

            total_in += file_in
            total_valid += file_valid

            if file_valid == 0:
                print(f"[{i}/{len(files)}] 跳过空内容文件: {fp.name}")
                skipped += 1
                continue

            bucket_summary = ", ".join(f"{k}:{v}" for k, v in sorted(file_bucket_counts.items()))
            print(f"[{i}/{len(files)}] {fp.name} | 总行={file_in}, 有效行={file_valid} | 分桶={bucket_summary}")

            if not args.dry_run:
                _write_lock(lock_file, fp, file_tmp_dir, "flushing_tmp")
                buckets_sorted = sorted(file_bucket_counts.keys())
                buckets_progress = {b: {"done": False, "current_temp_line": 0} for b in buckets_sorted}
                _update_lock(lock_file, {"buckets_progress": buckets_progress})
                committed = 0
                for bucket in buckets_sorted:
                    temp_file = file_tmp_dir / f"{bucket}.tmp"
                    bucket_dir = output_root / bucket / input_dir.name
                    committed += _append_temp_to_bucket_parts_resume(
                        temp_file=temp_file,
                        bucket_dir=bucket_dir,
                        bucket_name=bucket,
                        max_lines_per_file=args.max_lines_per_file,
                        start_line=0,
                        checkpoint_cb=lambda ln, b=bucket: _set_bucket_line_checkpoint(lock_file, b, ln),
                    )
                    _set_bucket_done(lock_file, bucket)
                if committed != file_valid:
                    raise RuntimeError(f"提交行数不一致: committed={committed}, file_valid={file_valid}")
                _write_lock(lock_file, fp, file_tmp_dir, "cleanup_done")
                if fp.exists():
                    fp.unlink()
                if file_tmp_dir.exists():
                    shutil.rmtree(file_tmp_dir, ignore_errors=True)
                _clear_lock(lock_file)
                deleted += 1

        except Exception as e:
            print(f"[{i}/{len(files)}] 失败: {fp.name} | {e}")
            failed += 1

    print("\n==== 完成 ====")
    print(f"处理文件: {len(files)}")
    print(f"源文件总行数: {total_in}")
    print(f"有效行数: {total_valid}")
    print(f"已删除源文件: {deleted} (dry_run=False 时生效)")
    print(f"跳过: {skipped}")
    print(f"失败: {failed}")
    print("全局分桶统计:")
    for k, v in sorted(total_bucket_counts.items()):
        print(f"  {k}: {v}")



if __name__ == "__main__":
    main()

