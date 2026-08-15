import json
import os
from datetime import datetime

# ("[\u4e00-\u9fff]+")[\s\S]+\1  查找重复词汇正则
def safe_update_vocabulary(original_vocab_file, common_words_file):
    # 生成带时间戳的新文件名，避免覆盖原始文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.basename(original_vocab_file)
    new_vocab_file = os.path.join(
        os.path.dirname(original_vocab_file),
        f"{base_name.replace('.json', '')}_updated_{timestamp}.json"
    )

    print(f"加载原始词汇表: {original_vocab_file}")
    with open(original_vocab_file, 'r', encoding='utf-8') as f:
        original_vocab = json.load(f)

    print(f"加载常用词汇表: {common_words_file}")
    with open(common_words_file, 'r', encoding='utf-8') as f:  # 修复这里
        common_words_dict = json.load(f)

    # 获取常用词汇集合（假设文件是{词: ID}格式）
    common_words = set(common_words_dict.keys())

    # 找出缺失的常用词汇
    existing_words = set(original_vocab.keys())
    missing_words = [word for word in common_words if word not in existing_words]
    print(f"找到 {len(missing_words)} 个缺失的常用词汇")

    if len(missing_words) == 0:
        return None

    # 创建新词汇表（保留原始词汇表不变）
    new_vocab = {}

    # 1. 添加特殊标记（前4个词）
    special_tokens = {0: "<pad>", 1: "<unk>", 2: "<s>", 3: "</s>"}
    for id_val, token in special_tokens.items():
        new_vocab[token] = id_val

    # 2. 插入缺失的常用词汇（从ID=4开始）
    next_id = 4
    for word in missing_words:
        new_vocab[word] = next_id
        next_id += 1

    print(f"插入了 {len(missing_words)} 个新词汇")

    # 3. 添加原始词汇表中除特殊标记外的其他词汇
    # 先按ID排序原始词汇（除了特殊标记）
    sorted_original = sorted(
        [(word, id_val) for word, id_val in original_vocab.items() if id_val >= 4],
        key=lambda x: x[1]
    )

    # 添加直到填满50000个位置
    for word, _ in sorted_original:
        if len(new_vocab) >= 50000:
            break

        if word not in new_vocab:
            new_vocab[word] = next_id
            next_id += 1

    # 4. 如果超过50000，移除多余词汇
    if len(new_vocab) > 50000:
        # 按ID排序并保留前50000个
        sorted_new = sorted(new_vocab.items(), key=lambda x: x[1])
        new_vocab = {word: id_val for word, id_val in sorted_new[:50000]}

    # 保存到新文件
    print(f"保存新词汇表到: {new_vocab_file}")
    with open(new_vocab_file, 'w', encoding='utf-8') as f:
        json.dump(new_vocab, f, ensure_ascii=False, indent=2)

    print(f"新词汇表大小: {len(new_vocab)}")
    removed_count = len(original_vocab) - (len(new_vocab) - len(missing_words))
    print(f"移除了 {removed_count} 个最不常用的词汇")

    return new_vocab_file


# 使用实际文件路径
if __name__ == "__main__":
    # 词汇表
    vocab_file = "preprocessed_data_256/vocab_50000.json"
    # 常用词汇表
    common_words_file = "preprocessed_data/vocab_常用词汇.txt"

    print("=" * 50)
    print("安全词汇表更新工具")
    print("=" * 50)
    print(f"原始词汇表: {vocab_file}")
    print(f"常用词汇表: {common_words_file}")

    try:
        new_file = safe_update_vocabulary(vocab_file, common_words_file)
        if new_file:
            print("=" * 50)
            print("操作成功完成!")
            print(f"原始文件 {vocab_file} 未被修改")
            print(f"新创建的词汇表文件: {new_file}")
        else:
            print("无需修改!")
    except Exception as e:
        print("=" * 50)
        print("操作失败!")
        print(f"错误信息: {str(e)}")
        print("原始文件未被修改")