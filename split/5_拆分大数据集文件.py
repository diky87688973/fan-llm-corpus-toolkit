import os
import math
import errno
import shutil


def _need_bytes_for_split(source_size):
    # 拆成多文件后总字节量与源文件同量级，预留少量文件系统与换行差异
    return int(source_size * 1.05) + 4 * 1024 * 1024


def split_large_file(input_file_path, output_dir, num_files=10):
    """
    将大型文本文件拆分为多个小文件

    参数:
        input_file_path: 输入文件路径
        output_dir: 输出目录
        num_files: 要拆分的文件数量
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取文件基本信息
    file_name = os.path.basename(input_file_path)
    file_size = os.path.getsize(input_file_path)
    file_size_mb = file_size / (1024 * 1024)

    print(f"开始处理文件: {input_file_path}")
    print(f"文件大小: {file_size_mb:.2f} MB")

    need = _need_bytes_for_split(file_size)
    du = shutil.disk_usage(output_dir)
    free = du.free
    if free < need:
        need_gb = need / (1024 ** 3)
        free_gb = free / (1024 ** 3)
        print(
            f"错误: 目标盘（含「{output_dir}」所在分区）可用空间约 {free_gb:.2f} GiB，"
            f"小于拆分所需约 {need_gb:.2f} GiB（与源文件大小同量级，拆块不会压缩体积）。\n"
            f"请清理该盘空间、删去旧拆分结果、将输出改到有足够空间的盘，或先移走/删除源文件之一再运行。"
        )
        return

    # 统计总行数
    print("正在统计行数...")
    total_lines = 0
    with open(input_file_path, 'r', encoding='utf-8') as f:
        for _ in f:
            total_lines += 1

    print(f"总行数: {total_lines}")

    # 计算每个文件应包含的行数
    lines_per_file = math.ceil(total_lines / num_files)
    print(f"每个文件将包含约 {lines_per_file} 行")

    # 拆分文件
    file_count = 1
    current_line = 0
    current_file = None
    output_file_path = None

    print("开始拆分文件...")
    try:
        with open(input_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 每处理lines_per_file行，创建新文件
                if current_line % lines_per_file == 0:
                    if current_file:
                        current_file.close()
                        print(f"已创建文件: {output_file_path}")

                    # 创建新文件
                    output_file_name = f"{os.path.splitext(file_name)[0]}_part{file_count}.txt"
                    output_file_path = os.path.join(output_dir, output_file_name)
                    current_file = open(output_file_path, 'w', encoding='utf-8')
                    file_count += 1

                # 写入当前行
                try:
                    current_file.write(line)
                except OSError as e:
                    if e.errno in (errno.ENOSPC, 28):
                        print(
                            f"\n错误: 写入失败，磁盘空间不足 (errno={e.errno})。\n"
                            f"已写入: {output_file_path}\n"
                            f"已生成约 {file_count - 1} 个分片。请清理本盘或更换 output_dir 后重试，必要时删除本次不完整输出。"
                        )
                    raise
                current_line += 1

                # 显示进度
                if current_line % 10000 == 0:
                    progress = current_line / total_lines * 100
                    print(f"进度: {progress:.1f}% ({current_line}/{total_lines})", end='\r')

    finally:
        if current_file and not current_file.closed:
            current_file.close()
            if output_file_path:
                print(f"已创建文件: {output_file_path}")

    print(f"\n文件拆分完成! 共创建 {file_count - 1} 个文件")


if __name__ == "__main__":
    # 配置参数
    #input_file_path = r"..\..\AI_dataset\dataset\wanjuan/part-000122-a894b46e.jsonl.txt"  # 替换为您的文件路径
    input_file_path = r"..\..\AI_dataset\dataset\wanjuan\part-002169-a894b46e.jsonl.txt"
    output_dir = r"..\..\AI_dataset\dataset\wanjuan\split_files_all"  # 替换为输出目录
    num_files = 100  # 要拆分的文件数量

    # 执行拆分
    split_large_file(input_file_path, output_dir, num_files)