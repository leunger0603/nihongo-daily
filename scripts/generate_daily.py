#!/usr/bin/env python3
"""
Daily generator for 日語肥欣訓練 (GitHub Actions runner).
Uses Python 3 stdlib only. Reads PROMPT.md as the single source of truth,
calls free non-Chinese LLM providers with automatic fallback,
validates strict formatting/uniqueness rules, writes data/daily.json,
and maintains rolling 5-day history logs for auto and wear trainers.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "PROMPT.md"
DAILY_PATH = ROOT / "data" / "daily.json"
AUTO_HISTORY_PATH = ROOT / "history" / "auto.json"
WEAR_HISTORY_PATH = ROOT / "history" / "wear.json"

HK_TZ = ZoneInfo("Asia/Hong_Kong")

# Provider credentials (all optional; at least one must be set)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_MODEL = os.environ.get("CLOUDFLARE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast").strip()

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "").strip()
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct").strip()

AUTO_VOCAB = {
    "開く", "開ける", "閉まる", "閉める",
    "つく", "つける", "きえる", "けす",
    "始まる", "始める", "終わる", "終える",
    "入る", "入れる", "出る", "出す",
    "決まる", "決める", "落ちる", "落とす",
    "変わる", "変える", "壊れる", "壊す",
    "破れる", "破る", "割れる", "割る",
    "届く", "届ける", "送る",
    "止まる", "止める", "起きる", "起こす",
}

WEAR_VOCAB = {"きる", "はく", "かぶる", "つける", "かける", "はおる", "ぬぐ", "とる", "はずす"}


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


def extract_section(prompt_text: str, start_marker: str, end_marker: str | None) -> str:
    start = prompt_text.find(start_marker)
    if start == -1:
        raise ValueError(f"Section marker not found: {start_marker}")
    if end_marker is None:
        return prompt_text[start:].strip()
    end = prompt_text.find(end_marker, start + len(start_marker))
    if end == -1:
        return prompt_text[start:].strip()
    return prompt_text[start:end].strip()


def extract_json_payload(raw_text: str):
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return json.loads(text[first : last + 1])
    raise ValueError(f"Could not parse JSON from model response:\n{raw_text[:500]}")


def fetch_japan_headlines(limit: int = 20) -> list[str]:
    """Fetch real recent Japan news headlines from Google News Japan RSS (free, no API key)."""
    rss_url = "https://news.google.com/rss?hl=ja&gl=JP&ceid=JP:ja"
    req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    headlines: list[str] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        if title:
            headlines.append(f"- {title}" + (f" ({pub_date})" if pub_date else ""))
        if len(headlines) >= limit:
            break
    return headlines


def _http_post(url: str, body: dict, headers: dict, timeout: int = 30) -> dict:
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
        raise RuntimeError(f"HTTP {e.code}: {err_body[:500]}") from e


def call_openrouter(prompt: str, temperature: float = 0.8) -> dict:
    url = "https://openrouter.ai/api/v1/chat/completions"
    body = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": "You are a strict JSON generator. Return ONLY valid JSON with no markdown commentary."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://leunger0603.github.io/nihongo-daily/",
        "X-Title": "nihongo-daily",
    }
    payload = _http_post(url, body, headers)
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {json.dumps(payload)[:500]}")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("OpenRouter returned empty content.")
    return extract_json_payload(content)


def call_cloudflare(prompt: str, temperature: float = 0.8) -> dict:
    url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/{CLOUDFLARE_MODEL}"
    body = {
        "messages": [
            {"role": "system", "content": "You are a strict JSON generator. Return ONLY valid JSON with no markdown commentary."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = _http_post(url, body, headers)
    # Cloudflare Workers AI returns {"result": {"response": "..."}} or similar
    result = payload.get("result") or {}
    content = (result.get("response") or result.get("text") or "").strip()
    if not content:
        # Some models return choices-style
        choices = result.get("choices") or payload.get("choices") or []
        if choices:
            content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError(f"Cloudflare returned empty content: {json.dumps(payload)[:500]}")
    return extract_json_payload(content)


def call_nvidia(prompt: str, temperature: float = 0.8) -> dict:
    url = "https://integrate.api.nvidia.com/v1/chat/completions"
    body = {
        "model": NVIDIA_MODEL,
        "messages": [
            {"role": "system", "content": "You are a strict JSON generator. Return ONLY valid JSON with no markdown commentary."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": 4096,
    }
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = _http_post(url, body, headers)
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"NVIDIA returned no choices: {json.dumps(payload)[:500]}")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("NVIDIA returned empty content.")
    return extract_json_payload(content)


# Ordered fallback list: first available provider is tried first
PROVIDERS = []

if OPENROUTER_API_KEY:
    PROVIDERS.append(("OpenRouter", call_openrouter))
if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
    PROVIDERS.append(("Cloudflare", call_cloudflare))
if NVIDIA_API_KEY:
    PROVIDERS.append(("NVIDIA NIM", call_nvidia))

def call_llm(prompt: str, temperature: float = 0.85) -> dict:
    if not PROVIDERS:
        raise RuntimeError("No LLM provider credentials found.")
    last_err = None
    for name, fn in PROVIDERS:
        try:
            print(f"  → trying {name} at {dt.datetime.now(HK_TZ).strftime('%H:%M:%S')}...", flush=True)
            return fn(prompt, temperature=temperature)
        except Exception as exc:
            last_err = exc
            print(f"  ✗ {name} failed at {dt.datetime.now(HK_TZ).strftime('%H:%M:%S')}: {exc}", flush=True)
    raise RuntimeError(f"All providers failed. Last error: {last_err}")

def validate_questions(questions: list, expected_count: int = 5, check_auto: bool = False, check_wear: bool = False) -> None:
    if not isinstance(questions, list) or len(questions) != expected_count:
        raise ValueError(f"Expected {expected_count} questions, got {len(questions) if isinstance(questions, list) else type(questions)}")
    seen_verbs = set()
    for idx, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"Q{idx} is not an object")
        stem = str(q.get("stem", "")).strip()
        if not stem or ("（　）" not in stem and "(　)" not in stem and "（ ）" not in stem and "( )" not in stem):
            raise ValueError(f"Q{idx} missing blank （　）: {stem}")
        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) != 4:
            raise ValueError(f"Q{idx} must have 4 options")
        opts_clean = [str(o).strip() for o in opts]
        if any(not o for o in opts_clean) or len(set(opts_clean)) != 4:
            raise ValueError(f"Q{idx} has empty or duplicate options: {opts_clean}")
        ans = q.get("answer")
        if not isinstance(ans, int) or ans not in (0, 1, 2, 3):
            raise ValueError(f"Q{idx} invalid answer index: {ans}")
        if check_auto:
            verb = str(q.get("verb", "")).strip()
            if verb not in AUTO_VOCAB:
                raise ValueError(f"Q{idx} verb not in allowed 35-verb vocab: {verb}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in auto quiz: {verb}")
            seen_verbs.add(verb)
        if check_wear:
            verb = str(q.get("verb", "")).strip()
            if verb not in WEAR_VOCAB:
                raise ValueError(f"Q{idx} wear verb not in allowed set: {verb}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in wear quiz: {verb}")
            seen_verbs.add(verb)
            has_toru = any(re.search(r"^(とる|とります|とりました|とって|とった|とっている|とっています)$", o) for o in opts_clean)
            has_hazusu = any(re.search(r"^(はずす|はずします|はずしました|はずして|はずした|はずしている|はずしています)$", o) for o in opts_clean)
            if has_toru and has_hazusu:
                raise ValueError(f"Q{idx} illegally puts とる and はずす together: {opts_clean}")
        q["num"] = idx
        q["stem"] = stem
        q["options"] = opts_clean


def validate_trivia(articles: list) -> None:
    if not isinstance(articles, list) or len(articles) != 3:
        raise ValueError(f"Expected 3 trivia articles, got {len(articles) if isinstance(articles, list) else type(articles)}")
    for idx, a in enumerate(articles, start=1):
        title = str(a.get("title", "")).strip()
        body = str(a.get("body", "")).strip()
        if not title or not body:
            raise ValueError(f"Article {idx} missing title or body")
        stripped = re.sub(r"（[^）]*）", "", body)
        stripped = re.sub(r"\([^)]*\)", "", stripped)
        if len(stripped) > 100:
            raise ValueError(f"Article {idx} exceeds 100 chars without furigana ({len(stripped)}): {stripped}")
        a["title"] = title
        a["body"] = body


def retry_generate(name: str, fn, attempts: int = 2):
    last_err = None
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            print(f"[{name}] attempt {i}/{attempts} failed: {exc}", flush=True)
    raise RuntimeError(f"[{name}] failed after {attempts} attempts: {last_err}")


def prune_history(entries: list, today_str: str) -> list:
    today = dt.date.fromisoformat(today_str)
    cutoff = today - dt.timedelta(days=5)
    kept = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        d_str = entry.get("date")
        try:
            d = dt.date.fromisoformat(str(d_str))
        except ValueError:
            continue
        if cutoff <= d < today:
            kept.append(entry)
    return kept[-5:]


def append_history(entries: list, today_str: str, items: list) -> list:
    today = dt.date.fromisoformat(today_str)
    cutoff = today - dt.timedelta(days=4)
    kept = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            d = dt.date.fromisoformat(str(entry.get("date")))
        except ValueError:
            continue
        if cutoff <= d < today:
            kept.append(entry)
    kept.append({"date": today_str, "items": items})
    return kept[-5:]


def main() -> int:
    if not PROVIDERS:
        print("ERROR: No LLM provider credentials found.", file=sys.stderr)
        print("Set at least one of: OPENROUTER_API_KEY, CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN, or NVIDIA_API_KEY", file=sys.stderr)
        return 1

    provider_names = [name for name, _ in PROVIDERS]
    print(f"Available providers (in order): {', '.join(provider_names)}", flush=True)

    now_hk = dt.datetime.now(HK_TZ)
    today_str = now_hk.strftime("%Y-%m-%d")
    time_str = now_hk.strftime("%H:%M HKT")

    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    common_rules = extract_section(prompt_text, "【共通交付】", "【1. 自動/他動詞訓練員】")
    auto_rules = extract_section(prompt_text, "【1. 自動/他動詞訓練員】", "【2. 日本瑣碎事訓練員】")
    trivia_rules = extract_section(prompt_text, "【2. 日本瑣碎事訓練員】", "【3. 日常穿戴日語訓練員】")
    wear_rules = extract_section(prompt_text, "【3. 日常穿戴日語訓練員】", "【4. N4訓練員（受身/使役）】")
    n4_pc_rules = extract_section(prompt_text, "【4. N4訓練員（受身/使役）】", "【5. N4訓練員（謙讓/尊敬）】")
    n4_keigo_rules = extract_section(prompt_text, "【5. N4訓練員（謙讓/尊敬）】", "【清單】")

    auto_history = prune_history(load_json(AUTO_HISTORY_PATH, []), today_str)
    wear_history = prune_history(load_json(WEAR_HISTORY_PATH, []), today_str)

    # 1. 自動/他動詞訓練員
    def gen_auto():
        p = f"""今日日期（香港時間）：{today_str}
你只負責執行「1. 自動/他動詞訓練員」呢次任務。

{common_rules}

{auto_rules}

【近 5 日出過嘅題清單（避免重用同一題幹加同一正解動詞，亦盡量避開高頻重複中心詞）】
{json.dumps(auto_history, ensure_ascii=False, indent=2)}

請嚴格輸出 JSON（唔好加任何額外說明文字）：
{{
  "opening": "一句短廣東話開場，唔重複題目",
  "questions": [
    {{
      "num": 1,
      "stem": "一句日文留（　）",
      "options": ["選項1", "選項2", "選項3", "選項4"],
      "answer": 0,
      "verb": "正解動詞（辭書形，必須喺 35 個詞彙庫內）"
    }}
  ]
}}
要求：questions 必須剛好 5 條；answer 為 0～3 整數（對應選項 1～4）；每條只有唯一正解；4 個選項風格一致且全部唔同。"""
        data = call_llm(p)
        validate_questions(data.get("questions"), 5, check_auto=True)
        return {
            "id": "auto",
            "num": 1,
            "name": "自動/他動詞訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 混合自他動與活用",
            "opening": str(data.get("opening") or "今日嘅自動／他動詞 5 題準備好，揀齊先交卷。").strip(),
            "questions": [
                {
                    "num": q["num"],
                    "stem": q["stem"],
                    "options": q["options"],
                    "answer": q["answer"],
                    "verb": str(q["verb"]).strip(),
                }
                for q in data["questions"]
            ],
        }

    # 2. 日本瑣碎事訓練員
    def gen_trivia():
        headlines = fetch_japan_headlines(limit=20)
        if not headlines:
            raise RuntimeError("No Japan headlines returned from Google News JP RSS.")
        news_block = "\n【今日日本真實新聞標題（必須從中揀 3 則唔同主題，客觀重寫，唔好編造）】\n" + "\n".join(headlines) + "\n"
        p = f"""今日日期（香港時間）：{today_str}
你只負責執行「2. 日本瑣碎事訓練員」呢次任務。請根據下面嘅真實日本新聞標題，揀 3 則唔同主題，再用 N5～N4 簡單日文客觀重寫。
{news_block}
{trivia_rules}

嚴格格式檢查：
- 每篇日文正文「唔計振假名括號」必須 <= 100 字（建議 50～85 字，非常安全）。
- 每個日文漢字必須加平假名振假名，例如：駅（えき）、電車（でんしゃ）。
- 唔好硬編假新聞。

請只輸出純 JSON（唔好加額外解說）：
{{
  "articles": [
    {{
      "title": "一句中文／粵語標題（主題）",
      "body": "N5～N4 日文短文，所有漢字加振假名"
    }}
  ]
}}
必須剛好 3 篇。"""
        data = call_llm(p, temperature=0.7)
        validate_trivia(data.get("articles"))
        return {
            "id": "trivia",
            "num": 2,
            "name": "日本瑣碎事訓練員",
            "type": "reading",
            "subtitle": "3 篇 · N5～N4 振假名短文",
            "articles": data["articles"],
        }

    # 3. 日常穿戴日語訓練員
    def gen_wear():
        p = f"""今日日期（香港時間）：{today_str}
你只負責執行「3. 日常穿戴日語訓練員」呢次任務。

{common_rules}

{wear_rules}

【近 5 日出過嘅題清單（避免重用同一件物加同一正解動詞）】
{json.dumps(wear_history, ensure_ascii=False, indent=2)}

請嚴格輸出 JSON（唔好加任何額外說明文字）：
{{
  "opening": "一句短廣東話開場，唔重複題目",
  "questions": [
    {{
      "num": 1,
      "stem": "N4 程度日文句留（　），所有漢字必須加平假名振假名，例：靴（くつ）",
      "options": ["平假名選項1", "平假名選項2", "平假名選項3", "平假名選項4"],
      "answer": 0,
      "verb": "正解動詞（辭書形，只准係 きる/はく/かぶる/つける/かける/はおる/ぬぐ/とる/はずす）",
      "item": "題幹中心衣物或配件"
    }}
  ]
}}
要求：questions 必須剛好 5 條；混合唔同活用形同穿戴／除；每條只有唯一正解。"""
        data = call_llm(p)
        validate_questions(data.get("questions"), 5, check_wear=True)
        return {
            "id": "wear",
            "num": 3,
            "name": "日常穿戴日語訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 穿戴／除動詞",
            "opening": str(data.get("opening") or "今日嘅日常穿戴 5 題，揀齊先交卷。").strip(),
            "questions": [
                {
                    "num": q["num"],
                    "stem": q["stem"],
                    "options": q["options"],
                    "answer": q["answer"],
                    "verb": str(q["verb"]).strip(),
                    "item": str(q.get("item", "")).strip(),
                }
                for q in data["questions"]
            ],
        }

    # 4. N4訓練員（受身/使役）
    def gen_n4_pc():
        p = f"""今日日期（香港時間）：{today_str}
你只負責執行「4. N4訓練員（受身/使役）」呢次任務。請一次過預備朝早 5 題同可選嘅混合式 5 題（前端會等用戶改完朝早 5 題先問佢使唔使做混合式）。

{common_rules}

{n4_pc_rules}

再次強調：
- 漢字旁邊唔好加平假名。
- 中級出題：唔好四個選項都係同一動詞嘅普通形/使役/受身/使役受身，要用長少少有前後文嘅自然句子＋唔同文型／講法。
- questions（朝早 5 題）：只出受身（〜られる）同使役（〜させる），兩種都要有，唔准用受身使役（〜させられる）做正解。
- mixedQuestions（混合式 5 題）：受身使役做正解嘅題數必須多過只有受身亦多過只有使役（例如 3 題受身使役、1 題受身、1 題使役）。

請嚴格輸出 JSON：
{{
  "opening": "朝早一句短廣東話開場",
  "questions": [
    {{
      "num": 1,
      "stem": "日文題幹留（　），唔加振假名",
      "options": ["選項1", "選項2", "選項3", "選項4"],
      "answer": 0
    }}
  ],
  "mixedOpening": "混合式一句短廣東話開場",
  "mixedQuestions": [
    {{
      "num": 1,
      "stem": "日文題幹留（　），唔加振假名",
      "options": ["選項1", "選項2", "選項3", "選項4"],
      "answer": 0
    }}
  ]
}}"""
        data = call_llm(p)
        validate_questions(data.get("questions"), 5)
        validate_questions(data.get("mixedQuestions"), 5)
        return {
            "id": "n4_pc",
            "num": 4,
            "name": "N4訓練員（受身/使役）",
            "type": "quiz",
            "subtitle": "5 題 · 中級（改完可加混合式）",
            "opening": str(data.get("opening") or "朝早 5 條受身／使役中級題，揀齊先交卷。").strip(),
            "questions": [
                {"num": q["num"], "stem": q["stem"], "options": q["options"], "answer": q["answer"]}
                for q in data["questions"]
            ],
            "mixedOpening": str(data.get("mixedOpening") or "加操 5 條混合式（含受身使役），揀齊先交卷。").strip(),
            "mixedQuestions": [
                {"num": q["num"], "stem": q["stem"], "options": q["options"], "answer": q["answer"]}
                for q in data["mixedQuestions"]
            ],
        }

    # 5. N4訓練員（謙讓/尊敬）
    def gen_n4_keigo():
        p = f"""今日日期（香港時間）：{today_str}
你只負責執行「5. N4訓練員（謙讓/尊敬）」呢次任務。

{common_rules}

{n4_keigo_rules}

再次強調：
- 只准用 10 組動詞：来る、帰る、食べる・飲む、する、行く、いる、見る、言う、知る、聞く。
- 5 題內謙讓語同尊敬語都要有。
- 漢字旁邊唔好加平假名。
- 混合辭書形、て形、ます形或過去式。
- 唔好喺題目寫明係尊敬語定謙讓語。

請嚴格輸出 JSON：
{{
  "opening": "一句短廣東話開場，唔重複題目",
  "questions": [
    {{
      "num": 1,
      "stem": "日文題幹留（　），唔加振假名",
      "options": ["選項1", "選項2", "選項3", "選項4"],
      "answer": 0
    }}
  ]
}}"""
        data = call_llm(p)
        validate_questions(data.get("questions"), 5)
        return {
            "id": "n4_keigo",
            "num": 5,
            "name": "N4訓練員（謙讓/尊敬）",
            "type": "quiz",
            "subtitle": "5 題 · 限定 10 組敬語動詞",
            "opening": str(data.get("opening") or "今日 5 條謙讓／尊敬語，揀齊先交卷。").strip(),
            "questions": [
                {"num": q["num"], "stem": q["stem"], "options": q["options"], "answer": q["answer"]}
                for q in data["questions"]
            ],
        }

    print(f"Generating daily payload for {today_str}...", flush=True)
    auto_trainer = retry_generate("auto", gen_auto)
    trivia_trainer = retry_generate("trivia", gen_trivia)
    wear_trainer = retry_generate("wear", gen_wear)
    n4_pc_trainer = retry_generate("n4_pc", gen_n4_pc)
    n4_keigo_trainer = retry_generate("n4_keigo", gen_n4_keigo)

    daily = {
        "date": today_str,
        "updatedAt": time_str,
        "isSample": False,
        "trainers": [
            auto_trainer,
            trivia_trainer,
            wear_trainer,
            n4_pc_trainer,
            n4_keigo_trainer,
        ],
    }

    new_auto_history = append_history(
        auto_history,
        today_str,
        [{"stem": q["stem"], "verb": q["verb"]} for q in auto_trainer["questions"]],
    )
    new_wear_history = append_history(
        wear_history,
        today_str,
        [{"item": q.get("item", ""), "verb": q["verb"]} for q in wear_trainer["questions"]],
    )

    save_json(DAILY_PATH, daily)
    save_json(AUTO_HISTORY_PATH, new_auto_history)
    save_json(WEAR_HISTORY_PATH, new_wear_history)

    print(f"Successfully generated {DAILY_PATH} for {today_str}!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
