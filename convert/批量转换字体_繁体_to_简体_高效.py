import os
import time
import sys
import multiprocessing
from opencc import OpenCC
import mmap
import numpy as np


def convert_file_high_speed(input_path, output_path):
    """极速文件转换 - 使用内存映射和多进程"""
    start_time = time.time()

    try:
        # 获取文件大小
        file_size = os.path.getsize(input_path)
        print(f"开始转换: {os.path.basename(input_path)} ({file_size / (1024 * 1024):.2f}MB)")

        # 使用内存映射读取文件
        with open(input_path, 'r+b') as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

            # 创建OpenCC实例
            cc = OpenCC('t2s')

            # 分割文件为块
            chunk_size = 1024 * 1024 * 100  # 100MB大块
            chunks = []
            for offset in range(0, file_size, chunk_size):
                end = min(offset + chunk_size, file_size)
                chunks.append(mm[offset:end].decode('utf-8', 'ignore'))

            # 使用多进程并行转换
            with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
                converted_chunks = pool.map(cc.convert, chunks)

            # 写入文件
            with open(output_path, 'w', encoding='utf-8') as f_out:
                for chunk in converted_chunks:
                    f_out.write(chunk)

        # 计算性能
        elapsed = time.time() - start_time
        speed = (file_size / (1024 * 1024)) / elapsed if elapsed > 0 else 0
        print(f"转换完成! 耗时: {elapsed:.2f}s | 速度: {speed:.2f}MB/s")
        return True

    except Exception as e:
        print(f"转换失败: {str(e)}")
        return False


def convert_directory_high_speed(input_dir, output_dir):
    """目录转换 - 最大化速度"""
    os.makedirs(output_dir, exist_ok=True)

    # 获取文件列表
    files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    if not files:
        print("没有找到可处理的文件")
        return

    print(f"开始转换目录: {input_dir}")
    print(f"文件数量: {len(files)}")

    # 处理每个文件
    success_count = 0
    for filename in files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        if convert_file_high_speed(input_path, output_path):
            success_count += 1

    print(f"\n转换完成! 成功: {success_count}/{len(files)} 个文件")


# 使用示例
if __name__ == "__main__":
    # 设置多进程启动方法
    multiprocessing.set_start_method('spawn')

    convert_directory_high_speed(
        #input_dir=r"..\..\PycharmProjects\AI\数据集\Chinese-DeepSeek-R1-Distill-data-110k-SFT\Chinese-DeepSeek-R1-Distill-data-110k-SFT",
        input_dir="../../AI_dataset/dataset/wiki/extracted_all_chinese/a",
        output_dir="../../AI_dataset/dataset/wiki/simplified_all_chinese"
    )