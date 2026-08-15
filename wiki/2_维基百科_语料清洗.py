from wiki_extractor3 import WikiExtractor

# 创建提取器实例
extractor = WikiExtractor(
    input_file="../../AI_dataset/dataset/wiki/zhwiki-latest-pages-articles-multistream.xml",
    output_dir="../../AI_dataset/dataset/wiki/extracted_all_chinese",
    max_pages=-1,      # 处理前1000页，-1表示无限制
    verbose=False       # 显示详细日志
)

# 执行提取
result = extractor.extract()
