# -*- coding: utf-8 -*-
"""
语料整理：将「空格分隔的句子」转为「标点分隔」，并过滤不连贯/低质量行。
- 多个连续空格 → 句号。
- 中文片段之间的单空格（两侧均为中文且长度足够）→ 句号。
- 过滤过短、中文比例过低、过于碎片化的行。
"""
import re
import os
import argparse
from tqdm import tqdm

# 默认路径
DEFAULT_INPUT = r"..\..\AI_dataset\dataset\wiki\simplified_all_chinese"
DEFAULT_OUTPUT = r"..\..\AI_dataset\dataset\wiki\simplified_all_chinese\wiki_corpus_cleaned.txt"

# 中文汉字、常见中文标点（用于判断「中文片段」）
CJK_RANGE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+")
# 至少看起来像句子的最小长度（字符数）
MIN_SEGMENT_LEN = 2
# 用于替换空格为句号时，两侧中文片段的最小长度
MIN_SIDE_LEN = 2


def chinese_ratio(text: str) -> float:
    """计算中文（含 CJK 标点）占比。"""
    if not text:
        return 0.0
    chinese_chars = len(CJK_RANGE.findall(text))
    total = len(text.strip())
    return chinese_chars / total if total else 0.0


def normalize_space_to_punctuation(line: str) -> str:
    """
    将不当空格转为句号。
    - 多个连续空格 → 一个句号。
    - 单空格：若两侧都是「中文片段」（长度 >= MIN_SIDE_LEN），则改为句号；否则保留一个空格。
    """
    if not line or not line.strip():
        return ""

    text = line.strip()

    # 1. 多个连续空格 → 句号（先归一为一种占位，避免和单空格规则冲突）
    text = re.sub(r"[ \t\u3000]+", "\u200b", text)  # 暂用零宽空格代替
    # 2. 「中文片段 + \u200b + 中文片段」且两侧长度均>=2 → 中间改为句号（句子边界）
    text = re.sub(
        r"([\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]{2,})(\u200b+)([\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]{2,})",
        lambda m: m.group(1) + "。" + m.group(3),
        text,
    )
    # 3. 剩余 \u200b：原为多空格的改为句号，原为单空格的保留一个空格（避免「北 京」变成「北。京」）
    text = re.sub(r"\u200b+", lambda m: "。" if len(m.group(0)) > 1 else " ", text)
    # 4. 归一化句号：多个句号合并为一个，去掉首尾多余句号
    text = re.sub(r"。+", "。", text)
    text = text.strip("。")
    # 5. 空格归一：多个空格变一个
    text = re.sub(r" +", " ", text).strip()
    return text


def is_too_fragmented(text: str, max_fragments: int = 50, fragment_sep: str = "。") -> bool:
    """若句号过多、碎片化严重，视为不连贯。"""
    parts = [p.strip() for p in text.split(fragment_sep) if p.strip()]
    return len(parts) > max_fragments


def process_file(
    input_path: str,
    output_path: str,
    min_length: int = 15,
    max_length: int = 0,
    min_chinese_ratio: float = 0.5,
    skip_fragmented: bool = True,
    max_fragments: int = 50,
    encoding: str = "utf-8",
) -> dict:
    """
    处理单个文件：逐行整理并写回。
    min_length: 保留行的最小字符数。
    max_length: 超过则截断或跳过（0 表示不限制）。
    min_chinese_ratio: 保留行的最小中文比例。
    skip_fragmented: 是否跳过过于碎片化的行。
    """
    stats = {"read": 0, "written": 0, "dropped_short": 0, "dropped_ratio": 0, "dropped_fragmented": 0}

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    with open(input_path, "r", encoding=encoding, errors="replace") as f:
        lines = f.readlines()

    stats["read"] = len(lines)
    cleaned = []

    for line in tqdm(lines, desc="整理行", unit="行", ncols=80):
        # 兼容行内字面量 \n（如 wiki 导出）
        raw = line.replace("\\n", "\n").strip()
        if not raw:
            continue

        s = normalize_space_to_punctuation(raw)
        if not s:
            continue

        if len(s) < min_length:
            stats["dropped_short"] += 1
            continue
        if chinese_ratio(s) < min_chinese_ratio:
            stats["dropped_ratio"] += 1
            continue
        if skip_fragmented and is_too_fragmented(s, max_fragments=max_fragments):
            stats["dropped_fragmented"] += 1
            continue
        if max_length and len(s) > max_length:
            s = s[:max_length].rstrip()

        cleaned.append(s)

    stats["written"] = len(cleaned)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in cleaned:
            # 若希望和原格式一致，可把换行再转回 \n 存成一行
            f.write(s + "\n")

    return stats


def process_directory(
    input_dir: str,
    output_path: str,
    pattern: str = "*.txt",
    **kwargs,
) -> dict:
    """处理目录下匹配的文本文件，合并写入一个输出文件。"""
    import glob
    files = sorted(glob.glob(os.path.join(input_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"目录下未找到匹配文件: {os.path.join(input_dir, pattern)}")

    total_stats = {"read": 0, "written": 0, "dropped_short": 0, "dropped_ratio": 0, "dropped_fragmented": 0}
    all_lines = []
    encoding = kwargs.get("encoding", "utf-8")
    min_len = kwargs.get("min_length", 15)
    max_len = kwargs.get("max_length", 0)
    min_ratio = kwargs.get("min_chinese_ratio", 0.5)
    skip_frag = kwargs.get("skip_fragmented", True)
    max_frag = kwargs.get("max_fragments", 50)

    for fp in tqdm(files, desc="文件", unit="个", ncols=80):
        if not os.path.isfile(fp):
            continue
        with open(fp, "r", encoding=encoding, errors="replace") as f:
            lines = f.readlines()
        total_stats["read"] += len(lines)
        for line in lines:
            raw = line.replace("\\n", "\n").strip()
            if not raw:
                continue
            s = normalize_space_to_punctuation(raw)
            if not s:
                continue
            min_len = kwargs.get("min_length", 15)
            if len(s) < min_len:
                total_stats["dropped_short"] += 1
                continue
            if chinese_ratio(s) < min_ratio:
                total_stats["dropped_ratio"] += 1
                continue
            if skip_frag and is_too_fragmented(s, max_fragments=max_frag):
                total_stats["dropped_fragmented"] += 1
                continue
            if max_len and len(s) > max_len:
                s = s[:max_len].rstrip()
            all_lines.append(s)

    total_stats["written"] = len(all_lines)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for s in all_lines:
            f.write(s + "\n")

    return total_stats


def main():
    parser = argparse.ArgumentParser(description="语料整理：空格转标点 + 过滤不连贯行")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="输入文件或目录")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="输出文件路径")
    parser.add_argument("--dir", action="store_true", help="输入为目录，合并目录下所有 .txt 后输出")
    parser.add_argument("--min-length", type=int, default=15, help="保留行的最小字符数")
    parser.add_argument("--max-length", type=int, default=0, help="超过则截断（0 不限制）")
    parser.add_argument("--min-chinese-ratio", type=float, default=0.5, help="最小中文比例")
    parser.add_argument("--no-skip-fragmented", action="store_true", help="不跳过碎片化行")
    parser.add_argument("--max-fragments", type=int, default=50, help="超过该句号数视为碎片化")
    parser.add_argument("--encoding", default="utf-8", help="输入文件编码")
    args = parser.parse_args()

    if args.dir or os.path.isdir(args.input):
        stats = process_directory(
            args.input if os.path.isdir(args.input) else os.path.dirname(args.input),
            args.output,
            min_length=args.min_length,
            max_length=args.max_length or None,
            min_chinese_ratio=args.min_chinese_ratio,
            skip_fragmented=not args.no_skip_fragmented,
            max_fragments=args.max_fragments,
            encoding=args.encoding,
        )
    else:
        stats = process_file(
            args.input,
            args.output,
            min_length=args.min_length,
            max_length=args.max_length,
            min_chinese_ratio=args.min_chinese_ratio,
            skip_fragmented=not args.no_skip_fragmented,
            max_fragments=args.max_fragments,
            encoding=args.encoding,
        )

    print(f"读取行数: {stats['read']}")
    print(f"写出行数: {stats['written']}")
    print(f"丢弃(过短): {stats['dropped_short']}, (中文比过低): {stats['dropped_ratio']}, (碎片化): {stats['dropped_fragmented']}")
    print(f"输出: {args.output}")


if __name__ == "__main__":
    main()
