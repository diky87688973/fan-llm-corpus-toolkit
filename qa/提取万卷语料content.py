import argparse
import json
from multiprocessing import Pool, cpu_count
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # 无 tqdm 时退化为简单打印
    def tqdm(iterable, total=None, desc=None, **kwargs):
        return iterable


# 右键运行默认配置（可直接修改后运行）
BUILTIN_INPUT_DIR = r"..\..\AI_dataset\dataset\wanjuan\split_files_all"
BUILTIN_OUTPUT_DIR = r"..\..\AI_dataset\dataset\wanjuan\split_files_all_content"
BUILTIN_PATTERN = "*.txt"
# 并行进程数；<=0 表示自动：max(1, CPU核心数-1)
BUILTIN_NUM_WORKERS = 0


def encode_content_one_physical_line(content: str) -> str:
    """仅转义换行，保证一条样本一行；不额外转义引号等字符。"""
    return content.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def decode_content_one_physical_line(line: str) -> str:
    """与 encode_content_one_physical_line 互逆：把 \\n 还原回真实换行。"""
    return line.rstrip("\n\r").replace("\\n", "\n")


def process_file(input_path: Path, output_path: Path) -> tuple[int, int, int]:
    """
    逐行读取 JSONL/TXT，每行提取 content。
    写出时每条样本独占一行物理行：用 json.dumps 的字符串体（去掉外层引号）转义换行等，避免一条样本被拆成多行且无整行首尾引号。
    返回: (输入行数, 输出样本条数, 解析失败输入行数)
    """
    total = 0
    kept = 0
    failed = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            raw = line.strip()
            if not raw:
                continue

            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                failed += 1
                continue

            content = obj.get("content", "")
            if not isinstance(content, str) or not content.strip():
                continue

            content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
            if content:
                fout.write(encode_content_one_physical_line(content) + "\n")
                kept += 1

    return total, kept, failed


def _worker_process_one(paths: tuple[str, str]) -> tuple[str, int, int, int]:
    """子进程入口：必须顶层函数以便 Windows spawn 可 pickle。"""
    input_path, output_path = paths
    p_in, p_out = Path(input_path), Path(output_path)
    total, kept, failed = process_file(p_in, p_out)
    return p_in.name, total, kept, failed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "遍历目录下语料文件：提取 JSON 的 content 字段（不做 Markdown 清洗；多进程按文件并行）。"
            "输出每行为一条样本文本，仅将换行转义为 \\n，避免一条样本被拆成多行。"
        )
    )
    parser.add_argument(
        "--input_dir",
        default=BUILTIN_INPUT_DIR,
        help="输入目录（默认使用 BUILTIN_INPUT_DIR）",
    )
    parser.add_argument(
        "--output_dir",
        default=BUILTIN_OUTPUT_DIR,
        help="输出目录（默认使用 BUILTIN_OUTPUT_DIR）",
    )
    parser.add_argument(
        "--pattern",
        default=BUILTIN_PATTERN,
        help="匹配文件模式（默认使用 BUILTIN_PATTERN）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=BUILTIN_NUM_WORKERS,
        help="并行进程数；<=0 为自动（默认 BUILTIN_NUM_WORKERS）",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    files = sorted(input_dir.glob(args.pattern))
    if not files:
        print(f"未匹配到文件: {input_dir} / {args.pattern}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    n_workers = args.workers
    if n_workers <= 0:
        n_workers = max(1, (cpu_count() or 4) - 1)

    tasks = [(str(f), str(output_dir / f.name)) for f in files]

    grand_total = 0
    grand_kept = 0
    grand_failed = 0

    print(f"开始处理: {len(files)} 个文件 | 进程数={n_workers}")

    with Pool(processes=n_workers) as pool:
        it = pool.imap_unordered(_worker_process_one, tasks, chunksize=1)
        for _name, total, kept, failed in tqdm(it, total=len(tasks), desc="提取万卷 content"):
            grand_total += total
            grand_kept += kept
            grand_failed += failed

    print("\n=== 汇总 ===")
    print(f"文件数: {len(files)}")
    print(f"输入行数(条): {grand_total}")
    print(f"输出样本数(条, 每物理行一条): {grand_kept}")
    print(f"解析失败输入行: {grand_failed}")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
