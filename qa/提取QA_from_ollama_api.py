# -*- coding: utf-8 -*-
"""
从语料中按固定间隔抽样，调用 Ollama 本地模型提取 QA，
并将有效 QA（长度 > 100）插入到对应原样本之后。
依赖：pip install requests tqdm
"""

import os
import time
import argparse
import json
import re
from datetime import datetime
from typing import Optional

import requests
from tqdm import tqdm

# 默认配置（与 通过模型清洗语料/clean_via_ollama.py 的 call_ollama 一致：url、截断长度、options）
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "deepseek-r1:8b"  # 可改为你本地的模型名
#DEFAULT_MODEL = "qwen3.5:9b"
# 原始语料
DEFAULT_INPUT = r"..\..\AI_dataset\dataset\wanjuan\split_files_all_content\part-000036-a894b46e.jsonl_part15.txt"
# 输出混合语料
DEFAULT_OUTPUT = r"..\..\AI_dataset\dataset\wanjuan\qa\part-000036-a894b46e.jsonl_part15_and_qa.txt"
# 单独提出的QA语料
DEFAULT_QA_OUTPUT = r"..\..\AI_dataset\dataset\wanjuan\only_qa\part-000036-a894b46e.jsonl_part15_only_qa.txt"
DEFAULT_DEBUG_LOG = r"..\..\AI_dataset\dataset\wanjuan\qa\part-000036-a894b46e.jsonl_part15_debug.jsonl"

REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
MAX_SAMPLE_CHARS = 1500
MAX_PREDICT_TOKENS = 2048
DEFAULT_SAMPLE_STEP = 20
MIN_VALID_QA_LEN = 100
MIN_SAMPLE_LEN = 200

SYSTEM_PROMPT = """你是一个QA提取助手，我需要你帮我从样本中提取对该样本的QA语料，QA语料需要评估该样本价值最高的内容进行提取，格式如下：
[{"q":"这里是提问","a":"这里是答案"}]

特别强调: 直接给出答案，不要解释推理过程。禁止thinking思维链, 仅输出json格式化内容, 不要思考!!! 不要思考!!! 不要思考!!! 你思考的过程会被当做生成内容返回, 所以切记不要思考!!!不要思考!!!不要思考!!!
 
QA样本要求：
1) 问题必须携带事件锚点，不能使用“该事件/此事/这件事/其”等脱离上下文的指代。
2) 问题中至少包含以下信息中的两项：主体(谁)、行为(做了什么)、时间、地点、对象。
3) 问题要可独立理解：即使脱离原文单独阅读，也能明确知道在问哪件事。
4) 优先提取高信息密度内容：原因、关键过程、处置措施、结果、影响、数据细节。
5) 答案必须严格来自样本原文，不编造、不外推。
6) 仅输出 JSON 数组；数组元素必须是 {"q":"...","a":"..."}；不要输出其他解释、前缀或后缀。
7) QA样本长度不小于100个字符，若样本信息不足以形成高质量问答，返回空数组 []。
"""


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


def _repair_pseudo_json(raw: str) -> str:
    """
    修复模型常见的“类 JSON”输出：
    1) 裸键：[{q:"..",a:".."}] -> [{"q":"..","a":".."}]
    2) 单引号键值 -> 双引号
    """
    s = raw
    s = re.sub(r'([{\[,]\s*)(q|a)\s*:', r'\1"\2":', s)
    s = re.sub(r"'([^'\\]*(?:\\.[^'\\]*)*)'", r'"\1"', s)
    return s


def _extract_json_array_text(raw: str) -> str:
    """
    从混杂文本中提取 JSON 数组主体，容忍前后多余说明。
    """
    s = raw.strip()
    if not s:
        return ""
    # 去掉 think 段，避免推理内容干扰 JSON
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    # 优先提取代码块中的内容
    code_block = re.search(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if code_block:
        s = code_block.group(1).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end != -1 and end > start:
        return s[start:end + 1].strip()
    return s


def _to_qa_line(q: str, a: str) -> str:
    return f"<AI_question>{q}</AI_question><AI_context></AI_context><AI_answer>{a}</AI_answer>"


def parse_qa_json_to_lines(text: str) -> list[str]:
    raw = _extract_json_array_text(_strip_code_fence(text))
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # 兼容 [{q:"..",a:".."}] 之类的伪 JSON
        try:
            data = json.loads(_repair_pseudo_json(raw))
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


def call_ollama_extract_qa(
    text: str,
    url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> Optional[tuple[list[str], str]]:
    """调用 Ollama /api/generate；请求体字段与 clean_via_ollama.call_ollama 相同，仅 full_prompt 为 QA 任务。"""
    if not text or not text.strip():
        return ([], "")

    if len(text) > MAX_SAMPLE_CHARS:
        text = text[:MAX_SAMPLE_CHARS].rstrip()

    full_prompt = f"{SYSTEM_PROMPT}\n\n样本内容如下：\n{text}"

    payload = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": min(MAX_PREDICT_TOKENS, len(text) + 500),
        },
    }
    print("\n========== 入参:发送给ollama的全量内容 ==========")
    print(json.dumps(payload, ensure_ascii=False))
    print("========== 入参结束 ==========\n")

    for attempt in range(max_retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            resp_text = (data.get("response") or "").strip()
            think_text = (data.get("thinking") or "").strip()
            print("\n========== 出参:ollama返回的全量内容(json) ==========")
            print(json.dumps(data, ensure_ascii=False))
            print("========== 出参(json)结束 ==========\n")
            print("========== 出参:response 原文(用于解析JSON) ==========")
            print(resp_text)
            print("========== 出参:response 结束 ==========\n")
            if think_text:
                print("========== 出参:thinking 原文(推理轨迹，勿当JSON解析) ==========")
                print(think_text)
                print("========== 出参:thinking 结束 ==========\n")
            return (parse_qa_json_to_lines(resp_text), resp_text)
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


def _log_debug(debug_log_path: str, event: dict) -> None:
    if not debug_log_path:
        return
    row = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **event,
    }
    with open(debug_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    input_path: str,
    output_path: str,
    qa_output_path: str,
    url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    timeout: int = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
    sample_step: int = DEFAULT_SAMPLE_STEP,
    min_valid_qa_len: int = MIN_VALID_QA_LEN,
    min_sample_len: int = MIN_SAMPLE_LEN,
    debug_log_path: str = DEFAULT_DEBUG_LOG,
    limit: Optional[int] = None,
    encoding: str = "utf-8",
) -> dict:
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
    if debug_log_path:
        os.makedirs(os.path.dirname(debug_log_path) or ".", exist_ok=True)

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

            call_result = call_ollama_extract_qa(
                sample, url=url, model=model, timeout=timeout, max_retries=max_retries
            )
            if call_result is None:
                stats["api_failed"] += 1
                _log_debug(
                    debug_log_path,
                    {
                        "event": "api_failed",
                        "line_idx": idx,
                        "sample_len": len(sample),
                        "sample_preview": sample[:200],
                    },
                )
                continue
            qa_blocks, raw_output = call_result
            _log_debug(
                debug_log_path,
                {
                    "event": "api_response",
                    "line_idx": idx,
                    "sample_len": len(sample),
                    "sample_preview": sample[:200],
                    "raw_len": len(raw_output),
                    "raw_preview": raw_output[:500],
                    "parsed_blocks": len(qa_blocks),
                },
            )

            valid_count = 0
            for block in qa_blocks:
                if len(block) <= min_valid_qa_len:
                    _log_debug(
                        debug_log_path,
                        {
                            "event": "qa_too_short_block",
                            "line_idx": idx,
                            "block_len": len(block),
                            "block_preview": block[:200],
                        },
                    )
                    continue
                qa_for_write = normalize_qa_for_write(block)
                out_f.write(qa_for_write + "\n")
                qa_f.write(qa_for_write + "\n")
                valid_count += 1

            if valid_count > 0:
                stats["qa_inserted"] += valid_count
                _log_debug(
                    debug_log_path,
                    {
                        "event": "qa_inserted",
                        "line_idx": idx,
                        "inserted_count": valid_count,
                        "sample_len": len(sample),
                        "sample_preview": sample[:200],
                    },
                )
            else:
                stats["qa_too_short"] += 1
                _log_debug(
                    debug_log_path,
                    {
                        "event": "no_valid_qa_after_parse",
                        "line_idx": idx,
                        "sample_len": len(sample),
                        "sample_preview": sample[:200],
                        "parsed_blocks": len(qa_blocks),
                    },
                )

    return stats


def main():
    parser = argparse.ArgumentParser(description="从语料抽样提取 QA（Ollama），并将有效 QA 插入原样本后")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="输入语料文件路径")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="输出语料文件路径")
    parser.add_argument("--qa-output", default=DEFAULT_QA_OUTPUT, help="仅保存有效 QA 的输出文件路径")
    parser.add_argument("--url", default=DEFAULT_OLLAMA_URL, help="Ollama API 地址")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Ollama 模型名")
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT, help="单条请求超时(秒)")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="请求失败重试次数")
    parser.add_argument("--sample-step", type=int, default=DEFAULT_SAMPLE_STEP, help="每隔多少行抽 1 行样本，默认 20")
    parser.add_argument("--min-qa-len", type=int, default=MIN_VALID_QA_LEN, help="QA 最小有效长度，默认 100")
    parser.add_argument("--min-sample-len", type=int, default=MIN_SAMPLE_LEN, help="抽样样本最小长度，<=该值则改用下一行，默认 200")
    parser.add_argument("--debug-log", default=DEFAULT_DEBUG_LOG, help="调试日志 jsonl 路径（可选，建议排查时开启）")
    parser.add_argument("-n", "--limit", type=int, default=None, help="最多处理条数（用于试跑）")
    parser.add_argument("--encoding", default="utf-8", help="输入文件编码")
    args = parser.parse_args()

    stats = run(
        input_path=args.input,
        output_path=args.output,
        qa_output_path=args.qa_output,
        url=args.url,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.retries,
        sample_step=args.sample_step,
        min_valid_qa_len=args.min_qa_len,
        min_sample_len=args.min_sample_len,
        debug_log_path=args.debug_log,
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
    if args.debug_log:
        print(f"调试日志: {args.debug_log}")


if __name__ == "__main__":
    main()
