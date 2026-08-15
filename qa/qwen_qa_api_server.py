# -*- coding: utf-8 -*-
"""
Qwen QA 提取 API 服务（HTTP）：
- 加载 Qwen 指令模型（可选 LoRA）
- 输入样本文本，输出严格列表 JSON: [{"q":"...","a":"..."}]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from peft import PeftModel
except Exception:  # pragma: no cover
    PeftModel = None


DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LOCAL_TOKENIZER_DIR = r"..\..\PycharmProjects\AI\记忆模型\1.0\qwen_tokenizer"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8777
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_TEMPERATURE = 0.1
DEFAULT_USE_4BIT = False
DEFAULT_LOCAL_FILES_ONLY = True
BUILTIN_HF_MIRROR = True
BUILTIN_HF_ENDPOINT = ""
BUILTIN_HF_DOWNLOAD_TIMEOUT_SEC = "1800"
BUILTIN_HF_DISABLE_XET = True
BUILTIN_HF_DISABLE_SYMLINKS_WARNING = True


def _apply_hf_runtime_early() -> None:
    ep = BUILTIN_HF_ENDPOINT.strip().rstrip("/")
    if ep:
        os.environ["HF_ENDPOINT"] = ep
    elif BUILTIN_HF_MIRROR:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", BUILTIN_HF_DOWNLOAD_TIMEOUT_SEC)
    if BUILTIN_HF_DISABLE_XET:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    if BUILTIN_HF_DISABLE_SYMLINKS_WARNING:
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


_apply_hf_runtime_early()

from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = """你是一个QA提取助手，我需要你帮我从样本中提取对该样本的QA语料，QA语料需要评估该样本价值最高的内容进行提取，格式如下：
[{"q":"这里是提问","a":"这里是答案"}]

要求：
1) 问题必须携带事件锚点，不能使用“该事件/此事/这件事/其”等脱离上下文的指代。
2) 问题中至少包含以下信息中的两项：主体(谁)、行为(做了什么)、时间、地点、对象。
3) 问题要可独立理解：即使脱离原文单独阅读，也能明确知道在问哪件事。
4) 优先提取高信息密度内容：原因、关键过程、处置措施、结果、影响、数据细节。
5) 答案必须严格来自样本原文，不编造、不外推。
6) 仅输出 JSON 数组；数组元素必须是 {"q":"...","a":"..."}；不要输出其他解释、前缀或后缀。
7) 若样本信息不足以形成高质量问答，返回空数组 []。
"""

_model = None
_tokenizer = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _safe_preview(text: str, limit: int = 120) -> str:
    t = (text or "").replace("\r", " ").replace("\n", " ")
    if len(t) <= limit:
        return t
    return t[:limit] + "..."


def _strip_code_fence(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def parse_qa_json_list(raw_text: str) -> list[dict[str, str]]:
    raw = _strip_code_fence(raw_text)
    if not raw:
        return []
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    out: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("q", "")).strip()
        a = str(item.get("a", "")).strip()
        if q and a:
            out.append({"q": q, "a": a})
    return out


def _to_qa_line(item: dict[str, str]) -> str:
    return (
        f"<AI_question>{item['q']}</AI_question>"
        f"<AI_context></AI_context>"
        f"<AI_answer>{item['a']}</AI_answer>"
    )


class ExtractRequest(BaseModel):
    sample: str = Field(..., description="输入语料样本")
    max_new_tokens: int = Field(DEFAULT_MAX_NEW_TOKENS, ge=32, le=2048)
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0.0, le=1.5)


class ExtractResponse(BaseModel):
    qa_json: list[dict[str, str]]
    qa_lines: list[str]
    raw_output: str


def _build_prompt(sample: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"样本内容如下：\n{sample}"},
    ]
    assert _tokenizer is not None
    return _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def _generate(sample: str, max_new_tokens: int, temperature: float) -> str:
    prompt = _build_prompt(sample)
    assert _tokenizer is not None and _model is not None
    inputs = _tokenizer(prompt, return_tensors="pt")
    if _device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            do_sample=temperature > 0,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=getattr(_tokenizer, "eos_token_id", None),
        )
    gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _load_model(
    base_model: str,
    lora_path: str | None,
    use_4bit: bool,
    tokenizer_path: str | None,
    local_files_only: bool,
) -> None:
    global _model, _tokenizer
    tok_src = tokenizer_path.strip() if tokenizer_path else ""
    if tok_src and os.path.isdir(tok_src):
        _log(f"开始加载本地 tokenizer: {tok_src}")
        _tokenizer = AutoTokenizer.from_pretrained(
            tok_src, use_fast=True, trust_remote_code=True, local_files_only=True
        )
    else:
        _log(f"开始加载 tokenizer: {base_model} (local_files_only={local_files_only})")
        _tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            use_fast=True,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if _device == "cuda":
        model_kwargs["device_map"] = "auto"
        model_kwargs["torch_dtype"] = torch.bfloat16
        if use_4bit:
            model_kwargs["load_in_4bit"] = True
    model_kwargs["local_files_only"] = local_files_only

    _log(
        f"开始加载模型: {base_model} "
        f"(device={_device}, use_4bit={use_4bit}, local_files_only={local_files_only})"
    )
    _model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

    if lora_path:
        if PeftModel is None:
            raise RuntimeError("未安装 peft，无法加载 LoRA。请先 pip install peft")
        _log(f"加载 LoRA: {lora_path}")
        _model = PeftModel.from_pretrained(_model, lora_path)

    _model.eval()
    if _device == "cpu":
        _model = _model.to("cpu")
    _log("模型加载完成")


def create_app(
    base_model: str,
    lora_path: str | None,
    use_4bit: bool,
    tokenizer_path: str | None,
    local_files_only: bool,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _load_model(base_model, lora_path, use_4bit, tokenizer_path, local_files_only)
        yield

    app = FastAPI(title="Qwen QA Extract API", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "device": _device, "model_loaded": _model is not None}

    @app.post("/qa/extract", response_model=ExtractResponse)
    def extract(req: ExtractRequest):
        if not req.sample.strip():
            _log("qa/extract 出参 HTTP 400: sample 为空")
            return JSONResponse(status_code=400, content={"detail": "sample 不能为空"})
        sample = req.sample.strip()
        _log(
            "qa/extract 入参 "
            f"sample_len={len(sample)} "
            f"max_new_tokens={req.max_new_tokens} "
            f"temperature={req.temperature} "
            f"sample_preview={json.dumps(_safe_preview(sample), ensure_ascii=False)}"
        )
        raw = _generate(sample, req.max_new_tokens, req.temperature)
        qa_json = parse_qa_json_list(raw)
        qa_lines = [_to_qa_line(x) for x in qa_json]
        _log(
            "qa/extract 出参 "
            f"qa_count={len(qa_json)} "
            f"raw_len={len(raw)} "
            f"raw_preview={json.dumps(_safe_preview(raw), ensure_ascii=False)}"
        )
        return ExtractResponse(qa_json=qa_json, qa_lines=qa_lines, raw_output=raw)

    return app


def main():
    parser = argparse.ArgumentParser(description="Qwen QA 提取 HTTP 服务")
    parser.add_argument("--base-model", default=DEFAULT_MODEL, help="基座模型名或本地路径")
    parser.add_argument(
        "--tokenizer-path",
        default=DEFAULT_LOCAL_TOKENIZER_DIR,
        help="本地 tokenizer 路径（默认复用记忆模型目录下的 qwen_tokenizer）",
    )
    parser.add_argument("--lora-path", default="", help="LoRA 路径（可选）")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--use-4bit",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_4BIT,
        help="是否启用 4bit 量化（默认 False）",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_LOCAL_FILES_ONLY,
        help="仅从本地缓存/本地路径加载模型与tokenizer（默认 True）",
    )
    args = parser.parse_args()

    lora_path = args.lora_path.strip() or None
    tokenizer_path = args.tokenizer_path.strip() or None
    _log(f"启动服务: http://{args.host}:{args.port}")
    _log("接口: POST /qa/extract, GET /health")

    import uvicorn

    uvicorn.run(
        create_app(
            args.base_model,
            lora_path,
            args.use_4bit,
            tokenizer_path,
            args.local_files_only,
        ),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
