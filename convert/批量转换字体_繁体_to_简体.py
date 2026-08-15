import os
import time
import sys
from opencc import OpenCC


def convert_wiki_corpus_high_precision(input_dir, output_dir):
    """
    高精度进度显示版繁简转换
    """
    cc0 = OpenCC('t2s')
    cc1 = OpenCC('t2s')
    cc2 = OpenCC('t2s')
    cc3 = OpenCC('t2s')
    cc4 = OpenCC('t2s')
    cc5 = OpenCC('t2s')
    cc6 = OpenCC('t2s')
    cc7 = OpenCC('t2s')
    cc8 = OpenCC('t2s')
    cc9 = OpenCC('t2s')
    ccs = [cc0, cc1, cc2, cc3, cc4, cc5, cc6, cc7, cc8, cc9]
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有文件列表
    all_files = [f for f in os.listdir(input_dir) if f.endswith(".txt")]
    if not all_files:
        print("没有找到可处理的文件")
        return

    # 计算总大小
    total_size = 0
    file_sizes = {}
    for filename in all_files:
        file_path = os.path.join(input_dir, filename)
        size = os.path.getsize(file_path)
        file_sizes[filename] = size
        total_size += size

    total_mb = total_size / (1024 * 1024)
    print(f"开始转换目录: {input_dir}")
    print(f"文件数量: {len(all_files)}")
    print(f"总大小: {total_mb:.4f} MB")
    print("\n文件列表:")
    for i, filename in enumerate(all_files):
        size_mb = file_sizes[filename] / (1024 * 1024)
        print(f"  [{i + 1}] {filename} ({size_mb:.4f} MB)")

    print("\n转换进度:")
    processed_size = 0
    start_time = time.time()

    # 创建状态表头
    print("文件名".ljust(20) + "状态".ljust(10) + "进度".ljust(15) + "速度".ljust(12))
    print("-" * 60)

    # 处理每个文件
    for filename in all_files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        file_size = file_sizes[filename]
        file_start_time = time.time()

        # 初始化文件状态
        file_processed = 0
        status = "处理中"

        # 显示初始状态
        sys.stdout.write(f"{filename[:18].ljust(20)}")
        sys.stdout.write(f"{status.ljust(10)}")
        sys.stdout.write(f"0.0000%".ljust(15))  # 4位小数
        sys.stdout.write(f"-".ljust(12))
        sys.stdout.flush()

        last_percent = 0.0

        try:
            cc_idx = 0
            with open(input_path, 'r', encoding='utf-8', errors='ignore') as f_in:
                with open(output_path, 'w', encoding='utf-8') as f_out:
                    chunk_size = 1024 * 1024 * 1  # 一次读取的块
                    last_update_time = time.time()

                    while True:
                        chunk = f_in.read(chunk_size)
                        if not chunk:
                            break
                        cc_idx += 1

                        # 转换并写入
                        converted = ccs[cc_idx % 10].convert(chunk)
                        f_out.write(converted)

                        # 更新进度
                        bytes_processed = len(chunk.encode('utf-8'))
                        file_processed += bytes_processed
                        processed_size += bytes_processed

                        # 计算高精度进度
                        current_percent = min(100.0, file_processed / file_size * 100.0)

                        # 每0.1秒或每次进度变化更新
                        current_time = time.time()
                        if current_time - last_update_time > 0.1 or current_percent > last_percent:
                            # 计算速度
                            file_elapsed = current_time - file_start_time
                            file_speed = (file_processed / (1024 * 1024)) / file_elapsed if file_elapsed > 0 else 0

                            # 更新当前行
                            sys.stdout.write('\r')
                            sys.stdout.write(f"{filename[:18].ljust(20)}")
                            sys.stdout.write(f"{status.ljust(10)}")
                            sys.stdout.write(f"{current_percent:.4f}%".ljust(15))  # 4位小数
                            sys.stdout.write(f"{file_speed:.4f}MB/s".ljust(12))
                            sys.stdout.flush()

                            last_update_time = current_time
                            last_percent = current_percent

            # 文件完成
            status = "完成"
            file_elapsed = time.time() - file_start_time
            sys.stdout.write('\r')
            sys.stdout.write(f"{filename[:18].ljust(20)}")
            sys.stdout.write(f"{status.ljust(10)}")
            sys.stdout.write(f"100.0000%".ljust(15))
            sys.stdout.write(f"{file_speed:.4f}MB/s".ljust(12))
            sys.stdout.write(f" 耗时: {file_elapsed:.4f}s")
            sys.stdout.write('\n')
            sys.stdout.flush()

        except Exception as e:
            # 文件失败
            status = "失败"
            sys.stdout.write('\r')
            sys.stdout.write(f"{filename[:18].ljust(20)}")
            sys.stdout.write(f"{status.ljust(10)}")
            sys.stdout.write(f"错误: {str(e)[:20]}...")
            sys.stdout.write('\n')
            sys.stdout.flush()

    # 最终统计
    total_elapsed = time.time() - start_time
    print("\n转换完成!")
    print(f"总文件数: {len(all_files)}")
    print(f"已处理: {processed_size / (1024 * 1024):.4f}MB / {total_mb:.4f}MB")
    print(f"总耗时: {total_elapsed:.4f}秒")
    if total_elapsed > 0:
        print(f"平均速度: {total_mb / total_elapsed:.4f} MB/s")


# 使用示例
if __name__ == "__main__":
    convert_wiki_corpus_high_precision(
        input_dir="../../AI_dataset/dataset/wiki/extracted/a",
        output_dir="../../AI_dataset/dataset/wiki/simplified"
    )