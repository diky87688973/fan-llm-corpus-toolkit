import json

def merge_and_sort_vocabularies(file1, file2, output_file):
    """
    从两个JSON文件读取词汇表，按长度和字典序排序后重置索引并输出

    参数:
    file1: 第一个词汇表文件路径
    file2: 第二个词汇表文件路径
    output_file: 输出文件路径
    """
    # 定义特殊词汇及其固定顺序
    special_tokens = ['<pad>', '<unk>', '<s>', '</s>', 'USER', 'AI', '\n']

    try:
        # 读取第一个词汇表文件
        with open(file1, 'r', encoding='utf-8') as f:
            vocab1 = json.load(f)

        # 读取第二个词汇表文件
        with open(file2, 'r', encoding='utf-8') as f:
            vocab2 = json.load(f)

        # 创建结果词汇表
        merged_vocab = {}
        current_index = 0

        # 第一步：添加特殊词汇（确保顺序且不重复）
        for token in special_tokens:
            merged_vocab[token] = current_index
            current_index += 1

        # 第二步：收集所有非特殊词汇
        all_words = set(vocab1.keys()) | set(vocab2.keys())
        non_special_words = [word for word in all_words if word not in special_tokens]

        # 第三步：按长度排序，长度相同按字典序排序
        non_special_words.sort(key=lambda word: (len(word), word))

        # 第四步：添加排序后的非特殊词汇
        for word in non_special_words:
            merged_vocab[word] = current_index
            current_index += 1

        # 将合并后的词汇表写入输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_vocab, f, ensure_ascii=False, indent=2)

        print(f"词汇表已成功合并并保存到: {output_file}")
        print(f"总词汇量: {current_index}")
        return True

    except Exception as e:
        print(f"处理过程中出错: {str(e)}")
        return False


# 示例用法
if __name__ == "__main__":
    # 输入文件路径
    file1_path = "final_vocab2.json"  # 替换为您的第一个词汇表文件路径
    file2_path = "final_vocab.json"  # 替换为您的第二个词汇表文件路径
    output_path = "merged_vocab.json"  # 替换为您想要的输出文件路径

    # 执行合并
    merge_and_sort_vocabularies(file1_path, file2_path, output_path)