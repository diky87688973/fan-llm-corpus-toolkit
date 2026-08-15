# fan-llm-corpus-toolkit

**LLM 训练语料的获取、清洗、转换、分桶工具箱——从原始语料到可直接训练的格式。**

为从零训练 LLM（见 `fan-llm`）准备语料：下载 → 解压 → 清洗（维基百科等）→ 指令数据集转换 → 合并/拆分 → 繁体转简体 → token 长度分桶 → QA 提取。配合 `fan-llm-corpus-scoring`（质量评分筛选）使用。

## 目录结构（按功能分组）

```
download/    一键下载语料.py                 语料下载
extract/     1_解压bz2文件.py                解压语料压缩包
wiki/        2_维基百科_语料清洗.py          维基百科清洗（入口）
             wiki_extractor3.py             WikiExtractor 提取器（被清洗脚本引用）
             wiki.py                       gensim WikiCorpus 版提取器（对照）
convert/     3_指令数据集转换.py              通用语料 → 指令（SFT）格式
             批量转换字体_繁体_to_简体.py / _高效.py   繁转简（进度显示版 / 内存映射多进程版）
             语料整理_空格转标点与过滤.py / 去除空格两头的重复内容.py
merge/       4_合并2个数据集且均匀分布.py / 4_文件前缀交替排序.py   跨数据集混合
             合并vocab.py / 词汇表_填充_常用词汇.py             词表工具
split/       5_拆分大数据集文件.py            大文件拆分
             按token长度分桶SFT文件.py / 按token长度分桶移动文件.py / _多进程版本.py
qa/          提取QA_from_ollama_api.py / 提取QA_from_qwen_api.py   LLM 提取 QA 对
             qwen_qa_api_server.py          QA 提取 API 服务
             提取万卷语料content.py          万卷语料正文提取
```

## 典型流程

```bash
# 1. 获取与解压
python download/一键下载语料.py
python extract/1_解压bz2文件.py

# 2. 清洗（以维基为例）
python wiki/2_维基百科_语料清洗.py

# 3. 可选：繁转简 / 格式整理
python convert/批量转换字体_繁体_to_简体_高效.py
python convert/语料整理_空格转标点与过滤.py

# 4. 指令集转换 / 合并 / 拆分
python convert/3_指令数据集转换.py
python merge/4_合并2个数据集且均匀分布.py
python split/5_拆分大数据集文件.py

# 5. 质量筛选（交给 fan-llm-corpus-scoring）→ token 分桶
python split/按token长度分桶SFT文件.py
```

## 与其它仓库的关系

```
本工具（获取/清洗/转换）→ fan-llm-corpus-scoring（质量筛选/分桶）→ fan-llm（训练）
```

## 注意事项

- **语料文件不提交**：`*.txt`、日志、`output/` 等产物已 `.gitignore`；语料数据体积大，请自行保管。
- 脚本多为一次性工具，`BUILTIN_*` 常量在文件顶部配置（路径/参数），按需修改后运行。
