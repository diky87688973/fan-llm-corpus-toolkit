# -*- coding: utf-8 -*-
"""
从语料中按固定间隔抽样，调用本地 Qwen HTTP 服务提取 QA，
并将有效 QA（长度 > 100）插入到对应原样本之后。
依赖：pip install requests tqdm
"""
import os
import time
import argparse
import json
import re
from typing import Optional

import requests
from tqdm import tqdm

# 默认配置
DEFAULT_QA_API_URL = "http://127.0.0.1:8777/qa/extract"
# 原始语料
DEFAULT_INPUT = r"..\..\AI_dataset\dataset\wanjuan\split_files_all_content\part-000036-a894b46e.jsonl_part15.txt"
# 输出混合语料
DEFAULT_OUTPUT = r"..\..\AI_dataset\dataset\wanjuan\qa\part-000036-a894b46e.jsonl_part15_and_qa.txt"
# 单独提出的QA语料
DEFAULT_QA_OUTPUT = r"..\..\AI_dataset\dataset\wanjuan\only_qa\part-000036-a894b46e.jsonl_part15_only_qa.txt"

REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
MAX_SAMPLE_CHARS = 1800
DEFAULT_SAMPLE_STEP = 20
MIN_VALID_QA_LEN = 100
MIN_SAMPLE_LEN = 200


def normalize_qa_for_write(text: str) -> str:
    """写入前统一换行：\\r\\n/\\r/\\n 都转为字面量 \\n。"""
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def _strip_code_fence(text: str) -> str:
    """移除可能出现的 ```json ... ``` 包裹。"""
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _to_qa_line(q: str, a: str) -> str:
    """将 q/a 组装成目标标签格式。"""
    return f"<AI_question>{q}</AI_question><AI_context></AI_context><AI_answer>{a}</AI_answer>"


def parse_qa_json_to_lines(text: str) -> list[str]:
    """
    解析模型 JSON 输出并拼接为目标 QA 标签格式。
    仅支持列表格式：
    [{"q":"...","a":"..."}, ...]
    """
    raw = _strip_code_fence(text)
    if not raw:
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    if not isinstance(data, list):
        return []

    lines: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("q", "")).strip()
        a = str(item.get("a", "")).strip()
        if q and a:
            lines.append(_to_qa_line(q, a))
    return lines


def call_qa_api_extract(
    text: str,
    url: str = DEFAULT_QA_API_URL,
    timeout: int = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> Optional[list[str]]:
    """调用本地 QA API 服务提取 QA，返回标签格式列表；失败返回 None。"""
    if not text or not text.strip():
        return []

    if len(text) > MAX_SAMPLE_CHARS:
        text = text[:MAX_SAMPLE_CHARS].rstrip()

    payload = {"sample": text}

    for attempt in range(max_retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            qa_json = data.get("qa_json")
            if isinstance(qa_json, list):
                lines: list[str] = []
                for item in qa_json:
                    if not isinstance(item, dict):
                        continue
                    q = str(item.get("q", "")).strip()
                    a = str(item.get("a", "")).strip()
                    if q and a:
                        lines.append(_to_qa_line(q, a))
                return lines
            return []
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                time.sleep(1)
                continue
            return None
        except (requests.exceptions.RequestException, KeyError, json.JSONDecodeError):
            if attempt < max_retries:
                time.sleep(1)
                continue
            return None
    return None


def run(
    input_path: str,
    output_path: str,
    qa_output_path: str,
    url: str = DEFAULT_QA_API_URL,
    timeout: int = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
    sample_step: int = DEFAULT_SAMPLE_STEP,
    min_valid_qa_len: int = MIN_VALID_QA_LEN,
    min_sample_len: int = MIN_SAMPLE_LEN,
    limit: Optional[int] = None,
    encoding: str = "utf-8",
) -> dict:
    """读取语料并将有效 QA 插入到对应样本后，写入输出文件。"""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    if sample_step <= 0:
        raise ValueError("sample_step 必须大于 0")
    if min_sample_len < 0:
        raise ValueError("min_sample_len 不能小于 0")

    with open(input_path, "r", encoding=encoding, errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f.readlines()]

    if limit is not None and limit > 0:
        lines = lines[:limit]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(qa_output_path) or ".", exist_ok=True)

    stats = {
        "total_lines": len(lines),
        "sampled_lines": 0,
        "qa_inserted": 0,
        "qa_too_short": 0,
        "api_failed": 0,
        "empty_sample": 0,
        "fallback_next_line": 0,
    }

    with open(output_path, "w", encoding="utf-8") as out_f, open(qa_output_path, "w", encoding="utf-8") as qa_f:
        for idx, line in enumerate(tqdm(lines, desc="提取QA并插入", unit="行", ncols=80)):
            out_f.write(line + "\n")

            # 每 sample_step 行抽取 1 行样本：第 1, 1+step, 1+2*step ...
            if idx % sample_step != 0:
                continue

            sample = line.strip()
            if len(sample) <= min_sample_len and idx + 1 < len(lines):
                sample = lines[idx + 1].strip()
                stats["fallback_next_line"] += 1

            stats["sampled_lines"] += 1
            if not sample:
                stats["empty_sample"] += 1
                continue

            qa_blocks = call_qa_api_extract(sample, url=url, timeout=timeout, max_retries=max_retries)
            if qa_blocks is None:
                stats["api_failed"] += 1
                continue

            valid_count = 0
            for block in qa_blocks:
                if len(block) <= min_valid_qa_len:
                    continue
                qa_for_write = normalize_qa_for_write(block)
                out_f.write(qa_for_write + "\n")
                qa_f.write(qa_for_write + "\n")
                valid_count += 1

            if valid_count > 0:
                stats["qa_inserted"] += valid_count
            else:
                stats["qa_too_short"] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(description="从语料抽样提取 QA，并将有效 QA 插入原样本后")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="输入语料文件路径")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="输出语料文件路径")
    parser.add_argument("--qa-output", default=DEFAULT_QA_OUTPUT, help="仅保存有效 QA 的输出文件路径")
    parser.add_argument("--url", default=DEFAULT_QA_API_URL, help="QA API 地址（例如 http://127.0.0.1:8777/qa/extract）")
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT, help="单条请求超时(秒)")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="请求失败重试次数")
    parser.add_argument("--sample-step", type=int, default=DEFAULT_SAMPLE_STEP, help="每隔多少行抽 1 行样本，默认 20")
    parser.add_argument("--min-qa-len", type=int, default=MIN_VALID_QA_LEN, help="QA 最小有效长度，默认 100")
    parser.add_argument("--min-sample-len", type=int, default=MIN_SAMPLE_LEN, help="抽样样本最小长度，<=该值则改用下一行，默认 200")
    parser.add_argument("-n", "--limit", type=int, default=None, help="最多处理条数（用于试跑）")
    parser.add_argument("--encoding", default="utf-8", help="输入文件编码")
    args = parser.parse_args()

    stats = run(
        input_path=args.input,
        output_path=args.output,
        qa_output_path=args.qa_output,
        url=args.url,
        timeout=args.timeout,
        max_retries=args.retries,
        sample_step=args.sample_step,
        min_valid_qa_len=args.min_qa_len,
        min_sample_len=args.min_sample_len,
        limit=args.limit,
        encoding=args.encoding,
    )

    print("处理完成")
    print(f"  总行数: {stats['total_lines']}")
    print(f"  抽样行数: {stats['sampled_lines']}")
    print(f"  插入QA: {stats['qa_inserted']}")
    print(f"  QA过短: {stats['qa_too_short']}")
    print(f"  API失败: {stats['api_failed']}")
    print(f"  空样本: {stats['empty_sample']}")
    print(f"  使用下一行作为样本: {stats['fallback_next_line']}")
    print(f"输出: {args.output}")
    print(f"QA单独输出: {args.qa_output}")


if __name__ == "__main__":
    main()
