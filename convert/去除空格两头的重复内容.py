import re
import os
from tqdm import tqdm


def remove_duplicates_with_tqdm(input_file, output_file):
    """
    使用tqdm进度条处理文件
    """
    try:
        # 首先计算总行数，以便显示准确的进度
        print("正在计算文件行数...")
        with open(input_file, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        print(f"文件 '{input_file}' 共有 {total_lines} 行")

        # 读取并处理文件
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        processed_lines = []

        # 使用tqdm创建进度条
        print("\n正在处理文件...")
        for line in tqdm(lines, desc="处理进度", unit="行", ncols=80):
            # 处理重复文本
            text = re.sub(r'([^ \n]+)\s+\1', r'\1', line)
            text = re.sub(r'([^ \n]{2,})\s*\1', r'\1', text)
            text = re.sub(r"《[\s,，;；。、:：!！?？]*》", '', text)
            text = re.sub(r"“[\s,，;；。、:：!！?？]*”", '', text)
            text = re.sub(r"[,，;；。、:：!！?？]+）", '', text)
            text = re.sub(r"^\d+\s", '', text)
            text = re.sub(r"\s+", ' ', text)
            text = re.sub(r" *([,，;；。、:：!！?？])+ *", r'\1', text)
            processed_lines.append(text + '\n')

        # 写入新文件
        with open(output_file, 'w', encoding='utf-8') as f:
            f.writelines(processed_lines)

        print(f"\n处理完成！")
        print(f"✓ 原文件: {input_file} ({total_lines} 行)")
        print(f"✓ 输出文件: {output_file}")
        print(f"✓ 文件大小: {os.path.getsize(output_file)} 字节")

    except FileNotFoundError:
        print(f"错误：找不到文件 '{input_file}'")
    except Exception as e:
        print(f"处理过程中出现错误: {e}")


def main():
    input_file = '../../AI_dataset/dataset/wiki/simplified_all_chinese/wiki_corpus.txt'  # 输入文件名
    output_file = '../../AI_dataset/dataset/wiki/simplified_all_chinese/wiki_corpus_1.txt'  # 输出文件名

    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：输入文件 '{input_file}' 不存在")
        print("请确保输入文件与脚本在同一目录下")
        return

    remove_duplicates_with_tqdm(input_file, output_file)


if __name__ == "__main__":
    main()