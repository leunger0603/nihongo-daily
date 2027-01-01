#!/usr/bin/env python3
"""
Daily generator for 日語肥欣訓練.
Uses OpenRouter + DeepSeek V4.1 Flash only.
Logs token usage. Minimizes token consumption.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "PROMPT.md"
DAILY_PATH = ROOT / "data" / "daily.json"
AUTO_HISTORY_PATH = ROOT / "history" / "auto.json"
WEAR_HISTORY_PATH = ROOT / "history" / "wear.json"

HK_TZ = ZoneInfo("Asia/Hong_Kong")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash").strip()

if not OPENROUTER_API_KEY:
    raise RuntimeError("OPENROUTER_API_KEY is required.")

# Token tracking
TOTAL_PROMPT = 0
TOTAL_COMPLETION = 0


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extract_section(prompt_text: str, start_marker: str, end_marker: str | None = None) -> str:
    start = prompt_text.find(start_marker)
    if start == -1:
        return ""
    if end_marker is None:
        return prompt_text[start:].strip()
    end = prompt_text.find(end_marker, start + len(start_marker))
    if end == -1:
        return prompt_text[start:].strip()
    return prompt_text[start:end].strip()


def extract_json_payload(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty text")

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find the first { ... } block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try to find array
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return {"questions": parsed}  # common pattern
            return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON:\n{text[:400]}")


def _http_post(url: str, body: dict, headers: dict, timeout: int = 40) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body[:400]}") from e


def call_openrouter(prompt: str, max_tokens: int = 2000) -> dict:
    global TOTAL_PROMPT, TOTAL_COMPLETION
    url = "https://openrouter.ai/api/v1/chat/completions"
    body = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "Return only valid JSON. No markdown, no explanation."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "reasoning": {"effort": "low"},
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://leunger0603.github.io/nihongo-daily/",
        "X-Title": "nihongo-daily",
    }
    payload = _http_post(url, body, headers)
    usage = payload.get("usage") or {}
    p = usage.get("prompt_tokens", 0)
    c = usage.get("completion_tokens", 0)
    TOTAL_PROMPT += p
    TOTAL_COMPLETION += c
    print(f"    tokens: {p} in + {c} out = {p+c}", flush=True)

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("No choices returned")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()

    # Fallback: some models put the answer in reasoning / reasoning_content
    if not content:
        content = (message.get("reasoning") or message.get("reasoning_content") or "").strip()

    if not content:
        raise RuntimeError(f"Empty content. Message keys: {list(message.keys())}")

    return extract_json_payload(content)


def validate_questions(questions: list, expected: int = 5) -> None:
    if not isinstance(questions, list) or len(questions) != expected:
        raise ValueError(f"Expected {expected} questions, got {len(questions) if isinstance(questions, list) else 'invalid'}")
    for i, q in enumerate(questions, 1):
        if not isinstance(q, dict):
            raise ValueError(f"Q{i} not object")
        stem = str(q.get("stem", "")).strip()
        if "（　）" not in stem and "(　)" not in stem and "（ ）" not in stem:
            raise ValueError(f"Q{i} missing blank （　）: {stem!r}")
        opts = q.get("options")
        if not isinstance(opts, list):
            raise ValueError(f"Q{i} options invalid")
        opts = [str(o).strip() for o in opts if str(o).strip()]
        while len(opts) < 4:
            opts.append(f"選項{len(opts)+1}")
        q["options"] = opts[:4]


def append_history(history: list, date_str: str, items: list, keep: int = 5) -> list:
    history = [h for h in history if h.get("date") != date_str]
    history.append({"date": date_str, "items": items})
    return history[-keep:]


def main() -> int:
    now = dt.datetime.now(HK_TZ)
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%Y-%m-%dT%H:%M:%S%z")

    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    common = extract_section(prompt_text, "【共通交付】", "【選項卡互動規範")
    auto_rules = extract_section(prompt_text, "【1. 自動/他動詞訓練員】", "【2. 日本瑣碎事")
    trivia_rules = extract_section(prompt_text, "【2. 日本瑣碎事訓練員】", "【3. 日常穿戴")
    wear_rules = extract_section(prompt_text, "【3. 日常穿戴日語訓練員】", "【4. N4")
    n4_pc_rules = extract_section(prompt_text, "【4. N4訓練員（受身/使役）】", "【5. N4")
    n4_keigo_rules = extract_section(prompt_text, "【5. N4訓練員（謙讓/尊敬）】", None)

    auto_history = load_json(AUTO_HISTORY_PATH, [])
    wear_history = load_json(WEAR_HISTORY_PATH, [])

    recent_auto = [item for day in auto_history[-5:] for item in day.get("items", [])]
    recent_wear = [item for day in wear_history[-5:] for item in day.get("items", [])]

    def make_prompt(section: str, extra: str = "") -> str:
        return f"""根據以下規則生成 JSON。只返回 JSON。

{section}

{extra}

格式要求：
- stem 必須包含「（　）」
- options 必須正好 4 個
- 只返回有效 JSON，唔好有其他文字"""

    def gen_auto():
        avoid = "\n".join(f"- {x.get('stem','')} / {x.get('verb','')}" for x in recent_auto[-15:])
        prompt = make_prompt(auto_rules, f"近5日已出過（避免重複）：\n{avoid}" if avoid else "")
        data = call_openrouter(prompt, max_tokens=2000)
        validate_questions(data.get("questions", []))
        return {
            "id": "auto", "num": 1, "name": "自動/他動詞訓練員", "type": "quiz",
            "subtitle": "5 題 · 自動/他動",
            "opening": str(data.get("opening") or "今日 5 題，揀齊先交卷。").strip(),
            "questions": data["questions"],
        }

    def gen_trivia():
        prompt = make_prompt(trivia_rules, "生成 3 篇日本相關短文（N5-N4），每篇標題 + 日文（加振假名）。")
        data = call_openrouter(prompt, max_tokens=2000)
        return {
            "id": "trivia", "num": 2, "name": "日本瑣碎事訓練員", "type": "trivia",
            "subtitle": "3 篇 · N5-N4",
            "opening": str(data.get("opening") or "今日日本瑣碎事。").strip(),
            "items": data.get("items") or data.get("articles") or [],
        }

    def gen_wear():
        avoid = "\n".join(f"- {x.get('item','')} / {x.get('verb','')}" for x in recent_wear[-10:])
        prompt = make_prompt(wear_rules, f"近5日已出過：\n{avoid}" if avoid else "")
        data = call_openrouter(prompt, max_tokens=2000)
        validate_questions(data.get("questions", []))
        return {
            "id": "wear", "num": 3, "name": "日常穿戴日語訓練員", "type": "quiz",
            "subtitle": "5 題 · 穿戴動詞",
            "opening": str(data.get("opening") or "今日穿咩？").strip(),
            "questions": data["questions"],
        }

    def gen_n4_pc():
        prompt = make_prompt(n4_pc_rules)
        data = call_openrouter(prompt, max_tokens=2000)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_pc", "num": 4, "name": "N4訓練員（受身/使役）", "type": "quiz",
            "subtitle": "5 題 · 受身/使役",
            "opening": str(data.get("opening") or "今日 5 條受身／使役。").strip(),
            "questions": data["questions"],
        }

    def gen_n4_keigo():
        prompt = make_prompt(n4_keigo_rules)
        data = call_openrouter(prompt, max_tokens=2000)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_keigo", "num": 5, "name": "N4訓練員（謙讓/尊敬）", "type": "quiz",
            "subtitle": "5 題 · 敬語",
            "opening": str(data.get("opening") or "今日 5 條謙讓／尊敬語。").strip(),
            "questions": data["questions"],
        }

    print(f"Generating daily payload for {today_str} (model: {OPENROUTER_MODEL})...", flush=True)

    trainers = []
    for name, fn in [("auto", gen_auto), ("trivia", gen_trivia), ("wear", gen_wear), ("n4_pc", gen_n4_pc), ("n4_keigo", gen_n4_keigo)]:
        print(f"[{name}] generating...", flush=True)
        try:
            trainers.append(fn())
        except Exception as e:
            print(f"[{name}] failed: {e}", flush=True)
            raise

    daily = {
        "date": today_str,
        "updatedAt": time_str,
        "isSample": False,
        "trainers": trainers,
    }

    new_auto = append_history(auto_history, today_str, [{"stem": q["stem"], "verb": q.get("verb", "")} for q in trainers[0]["questions"]])
    new_wear = append_history(wear_history, today_str, [{"item": q.get("item", ""), "verb": q.get("verb", "")} for q in trainers[2]["questions"]])

    save_json(DAILY_PATH, daily)
    save_json(AUTO_HISTORY_PATH, new_auto)
    save_json(WEAR_HISTORY_PATH, new_wear)

    total = TOTAL_PROMPT + TOTAL_COMPLETION
    print(f"\n=== Token Usage ===", flush=True)
    print(f"Prompt: {TOTAL_PROMPT:,}  Completion: {TOTAL_COMPLETION:,}  Total: {total:,}", flush=True)
    print(f"Successfully generated {DAILY_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
