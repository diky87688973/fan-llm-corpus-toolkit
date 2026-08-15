import bz2
import os

from tqdm import tqdm


def decompress_bz2_simple(input_file, output_file=None):
    """
    使用简单方法解压.bz2文件

    Args:
        input_file: 输入的.bz2文件路径
        output_file: 输出的解压文件路径（可选）
    """
    if not output_file:
        output_file = os.path.splitext(input_file)[0]

    print(f"开始解压: {input_file}")
    print(f"输出文件: {output_file}")

    # 获取文件大小
    input_size = os.path.getsize(input_file)

    # 使用bz2.open读取压缩文件
    with bz2.open(input_file, 'rb') as f_in:
        # 打开输出文件
        with open(output_file, 'wb') as f_out:
            # 使用进度条
            with tqdm(total=input_size, unit='B', unit_scale=True, desc="解压进度") as pbar:
                while True:
                    # 读取数据块
                    chunk = f_in.read(1024 * 1024)
                    if not chunk:
                        break

                    # 写入解压数据
                    f_out.write(chunk)

                    # 更新进度条
                    pbar.update(len(chunk))

    print(f"解压完成! 文件大小: {os.path.getsize(output_file) / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    input_file = "../../AI_dataset/dataset/wiki/zhwiki-latest-pages-articles-multistream.xml.bz2"
    output_file = "../../AI_dataset/dataset/wiki/zhwiki-latest-pages-articles-multistream.xml"
    decompress_bz2_simple(input_file, output_file)