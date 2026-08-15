# fetch_train_data.py
# =========================================================
# 一键语料拉取脚本
# 右键运行 | 参数写死 | 不使用命令行
# =========================================================

import os
from datasets import load_dataset
from tqdm import tqdm

# =========================================================
# 工具函数
# =========================================================

def write_jsonl(path, iterable, total=None, desc="writing"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in tqdm(iterable, total=total, desc=desc):
            f.write(item.replace("\n", "\\n") + "\n")

# =========================================================
# 各数据源拉取函数
# =========================================================

def fetch_wiki_zh(out_dir, max_samples):
    print(">>> 开始拉取 Wikipedia 中文")
    ds = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train")

    def gen():
        for i, row in enumerate(ds):
            if max_samples > 0 and i >= max_samples:
                break
            text = row.get("text", "").strip()
            if text:
                yield text

    write_jsonl(
        os.path.join(out_dir, "wiki_zh.jsonl"),
        gen(),
        total=min(len(ds), max_samples) if max_samples > 0 else len(ds),
        desc="wiki_zh"
    )

def fetch_wiki_en(out_dir, max_samples):
    print(">>> 开始拉取 Wikipedia 英文")
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")

    def gen():
        for i, row in enumerate(ds):
            if max_samples > 0 and i >= max_samples:
                break
            text = row.get("text", "").strip()
            if text:
                yield text

    write_jsonl(
        os.path.join(out_dir, "wiki_en.jsonl"),
        gen(),
        total=min(len(ds), max_samples) if max_samples > 0 else len(ds),
        desc="wiki_en"
    )

def fetch_openwebtext(out_dir, max_samples):
    print(">>> 开始拉取 OpenWebText")
    ds = load_dataset("openwebtext", split="train")

    def gen():
        for i, row in enumerate(ds):
            if max_samples > 0 and i >= max_samples:
                break
            text = row.get("text", "").strip()
            if text:
                yield text

    write_jsonl(
        os.path.join(out_dir, "openwebtext.jsonl"),
        gen(),
        total=min(len(ds), max_samples) if max_samples > 0 else len(ds),
        desc="openwebtext"
    )

def fetch_code(out_dir, max_samples):
    print(">>> 开始拉取 CodeSearchNet (Python)")
    ds = load_dataset("code_search_net", "python", split="train")

    def gen():
        for i, row in enumerate(ds):
            if max_samples > 0 and i >= max_samples:
                break
            code = row.get("code", "").strip()
            if code:
                yield code

    write_jsonl(
        os.path.join(out_dir, "code_python.jsonl"),
        gen(),
        total=min(len(ds), max_samples) if max_samples > 0 else len(ds),
        desc="code_python"
    )

def fetch_dolly(out_dir, max_samples):
    print(">>> 开始拉取 Dolly-15k")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")

    def gen():
        for i, row in enumerate(ds):
            if max_samples > 0 and i >= max_samples:
                break
            text = row.get("instruction", "") + "\n" + row.get("response", "")
            text = text.strip()
            if text:
                yield text

    write_jsonl(
        os.path.join(out_dir, "dolly.jsonl"),
        gen(),
        total=min(len(ds), max_samples) if max_samples > 0 else len(ds),
        desc="dolly"
    )

# =========================================================
# main —— 参数全部写死在这里
# =========================================================

def main():
    # =========================
    # 写死参数区
    # =========================
    out_dir = r"..\..\AI_dataset\raw_corpus"

    enable_wiki_zh = False
    enable_wiki_en = False
    enable_openwebtext = False
    enable_code = True
    enable_dolly = True

    max_wiki_zh = 200_000
    max_wiki_en = 200_000
    max_openwebtext = 500_000
    max_code = 300_000
    max_dolly = 50_000
    # =========================

    os.makedirs(out_dir, exist_ok=True)

    print("===================================")
    print(" 一键语料拉取开始 ")
    print(" 输出目录:", out_dir)
    print("===================================")

    if enable_wiki_zh:
        fetch_wiki_zh(out_dir, max_wiki_zh)

    if enable_wiki_en:
        fetch_wiki_en(out_dir, max_wiki_en)

    if enable_openwebtext:
        fetch_openwebtext(out_dir, max_openwebtext)

    if enable_code:
        fetch_code(out_dir, max_code)

    if enable_dolly:
        fetch_dolly(out_dir, max_dolly)

    print("\n✅ 全部语料拉取完成")

# =========================================================

if __name__ == "__main__":
    main()