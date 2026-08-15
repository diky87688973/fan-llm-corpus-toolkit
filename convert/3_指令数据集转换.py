import json

input_dataset_path = '../../AI语料/dataset/BAAI-OpenLabel-Chinese Conversations Dataset (OL-CC)/qa_final.json'
output_dataset_path = '../../AI语料/dataset/BAAI-OpenLabel-Chinese Conversations Dataset (OL-CC)/qa_final.txt'

# 加载指令数据集
with open(input_dataset_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 转换为纯文本格式
with open(output_dataset_path, 'w', encoding='utf-8') as f_out:
    for item in data:
        # 提取用户指令和AI响应
        q_text = item['turns'][0]['text']
        a_text = item['turns'][1]['text'] if len(item['turns']) > 1 else ""

        # 构建对话文本
        full_text = f"<q>{q_text}\n<a>{a_text}"

        # 转义换行符（用于单行存储）
        escaped_text = full_text.replace('\n', '\\n')
        # escaped_text = full_text.replace('\n', ' ')
        f_out.write(escaped_text + '\n')  # 每个样本一行

print(f"已成功转换数据集并保存到: {output_dataset_path}")
print(f"总样本数: {len(data)}")