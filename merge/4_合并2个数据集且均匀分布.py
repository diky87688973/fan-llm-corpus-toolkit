"""
合并两个语料文件，使小文件均匀分布在大文件中（每 1 行小文件 + interval 行大文件，循环）。
当大文件超过约 300MB 时自动用流式合并，仅将小文件读入内存，适合 2G 维基 + QA 语料。
"""
import argparse
import os
from typing import Generator, List

# 大文件超过此字节数时使用流式合并（只把小文件读入内存）
STREAMING_SIZE_THRESHOLD = 300 * 1024 * 1024  # 300MB


def _count_lines(path: str) -> int:
    n = 0
    with open(path, 'r', encoding='utf-8') as f:
        for _ in f:
            n += 1
    return n


def alternate_datasets(
        dataset1_path: str,
        dataset2_path: str,
        output_path: str,
        ratio: float = 0.5
) -> None:
    """
    将两个数据集按行融合，小数据集均匀插入大数据集（每 1 行小 + interval 行大）。

    Args:
        dataset1_path: 第一个数据集文件路径
        dataset2_path: 第二个数据集文件路径
        output_path: 输出文件路径
        ratio: 预留参数(0-1)，当前未使用
    """
    if not os.path.exists(dataset1_path):
        raise FileNotFoundError(f"数据集1不存在: {dataset1_path}")
    if not os.path.exists(dataset2_path):
        raise FileNotFoundError(f"数据集2不存在: {dataset2_path}")
    if not 0 <= ratio <= 1:
        raise ValueError("比例必须在0和1之间")

    size1 = os.path.getsize(dataset1_path)
    size2 = os.path.getsize(dataset2_path)
    use_streaming = max(size1, size2) > STREAMING_SIZE_THRESHOLD

    if use_streaming:
        if size1 <= size2:
            small_path, large_path = dataset1_path, dataset2_path
        else:
            small_path, large_path = dataset2_path, dataset1_path
        with open(small_path, 'r', encoding='utf-8') as f:
            small_lines = [line.rstrip('\n') for line in f]
        print("大文件采用流式处理，正在统计大文件行数...")
        n_large = _count_lines(large_path)
        n_small = len(small_lines)
        interval = max(1, n_large // n_small)
        _write_streaming(small_lines, large_path, n_large, interval, output_path)
        print(f"融合完成(流式)! 约 {n_small + n_large} 行. 小: {n_small} 行, 大: {n_large} 行, 间隔: {interval}")
    else:
        with open(dataset1_path, 'r', encoding='utf-8') as f:
            dataset1 = [line.rstrip('\n') for line in f]
        with open(dataset2_path, 'r', encoding='utf-8') as f:
            dataset2 = [line.rstrip('\n') for line in f]
        if len(dataset1) >= len(dataset2):
            larger, smaller = dataset1, dataset2
        else:
            larger, smaller = dataset2, dataset1
        interval = max(1, len(larger) // len(smaller))
        _write_in_memory(smaller, larger, output_path)
        total = len(dataset1) + len(dataset2)
        print(f"融合完成! 总共 {total} 行, 间隔: 每 {interval} 行大文件后 1 行小文件")
    print(f"输出: {output_path}")


def _write_in_memory(smaller: List[str], larger: List[str], output_path: str) -> None:
    interval = max(1, len(larger) // len(smaller))

    def gen() -> Generator[str, None, None]:
        si, li = 0, 0
        while si < len(smaller) or li < len(larger):
            if si < len(smaller):
                yield smaller[si]
                si += 1
            end = min(li + interval, len(larger))
            while li < end:
                yield larger[li]
                li += 1

    with open(output_path, 'w', encoding='utf-8') as f:
        first = True
        for line in gen():
            if not first:
                f.write('\n')
            f.write(line)
            first = False


def _write_streaming(
        small_lines: List[str], large_path: str, n_large: int, interval: int, output_path: str
) -> None:
    n_small = len(small_lines)

    def gen() -> Generator[str, None, None]:
        si = 0
        with open(large_path, 'r', encoding='utf-8') as f:
            it = iter(f)
            try:
                cur = next(it).rstrip('\n')
            except StopIteration:
                cur = None
            while si < n_small or cur is not None:
                if si < n_small:
                    yield small_lines[si]
                    si += 1
                take = interval
                while take > 0 and cur is not None:
                    yield cur
                    take -= 1
                    try:
                        cur = next(it).rstrip('\n')
                    except StopIteration:
                        cur = None
            while cur is not None:
                yield cur
                try:
                    cur = next(it).rstrip('\n')
                except StopIteration:
                    break

    with open(output_path, 'w', encoding='utf-8') as f:
        first = True
        for line in gen():
            if not first:
                f.write('\n')
            f.write(line)
            first = False


def main():
    parser = argparse.ArgumentParser(description="合并两个语料文件，小文件均匀插入大文件")
    parser.add_argument("--d1", default=None, help="数据集1路径（默认见下）")
    parser.add_argument("--d2", default=None, help="数据集2路径")
    parser.add_argument("--out", default=None, help="输出路径")
    args = parser.parse_args()

    dataset1_path = args.d1 or "../../AI_dataset/dataset/wiki/simplified_all_chinese/wiki_corpus.txt"
    dataset2_path = args.d2 or "../../AI_dataset/dataset/wiki/simplified_all_chinese/distill_r1_110k_sft_format.txt"
    output_path = args.out or "../../AI_dataset/dataset/wiki/simplified_all_chinese/wiki_and_kbqa_corpus.txt"

    try:
        alternate_datasets(dataset1_path, dataset2_path, output_path, 0.5)
    except Exception as e:
        print(f"错误: {e}")
        exit(1)


if __name__ == "__main__":
    main()
