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
    with urllib.request.urlopen(req, timeout=15) as resp:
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


def _http_post(url: str, body: dict, headers: dict, timeout: int = 20) -> dict:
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
    result = payload.get("result") or {}
    content = (result.get("response") or result.get("text") or "").strip()
    if not content:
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


# Ordered fallback list: Cloudflare first (usually faster), then NVIDIA, then OpenRouter
PROVIDERS = []

if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
    PROVIDERS.append(("Cloudflare", call_cloudflare))
if NVIDIA_API_KEY:
    PROVIDERS.append(("NVIDIA NIM", call_nvidia))
if OPENROUTER_API_KEY:
    PROVIDERS.append(("OpenRouter", call_openrouter))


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


def retry_generate(name: str, fn, attempts: int = 1):
    """Only 1 attempt per trainer to avoid long hangs. Fallback is handled inside call_llm."""
    last_err = None
    for i in range(1, attempts + 1):
        try:
            print(f"[{name}] starting attempt {i}/{attempts} at {dt.datetime.now(HK_TZ).strftime('%H:%M:%S')}", flush=True)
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
    pruned = prune_history(entries, today_str)
    pruned.append({"date": today_str, "items": items})
    return pruned[-5:]


def main() -> int:
    if not PROVIDERS:
        print("ERROR: No LLM provider credentials found.", file=sys.stderr, flush=True)
        print("Set at least one of: OPENROUTER_API_KEY, CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN, or NVIDIA_API_KEY", file=sys.stderr, flush=True)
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

    auto_history = load_json(AUTO_HISTORY_PATH, [])
    wear_history = load_json(WEAR_HISTORY_PATH, [])
    auto_recent = prune_history(auto_history, today_str)
    wear_recent = prune_history(wear_history, today_str)

    def gen_auto():
        recent_verbs = []
        for entry in auto_recent:
            for item in entry.get("items", []):
                if isinstance(item, dict) and item.get("verb"):
                    recent_verbs.append(item["verb"])
        avoid = ", ".join(recent_verbs[-20:]) if recent_verbs else "（無）"
        prompt = f"""{common_rules}

{auto_rules}

【近5日已用過嘅動詞（避免重複）】
{avoid}

請生成今日嘅自動/他動詞訓練員 JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []), check_auto=True)
        return {
            "id": "auto",
            "num": 1,
            "name": "自動/他動詞訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 混合自他動與活用",
            "opening": str(data.get("opening") or "開始咗日語練習！").strip(),
            "questions": data["questions"],
        }

    def gen_trivia():
        try:
            headlines = fetch_japan_headlines(15)
            headlines_text = "\n".join(headlines) if headlines else "（暫時攞唔到新聞）"
        except Exception as e:
            headlines_text = f"（新聞攞唔到：{e}）"
        prompt = f"""{common_rules}

{trivia_rules}

【今日日本新聞標題參考】
{headlines_text}

請生成今日嘅日本瑣碎事訓練員 JSON（3 篇短文）。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_trivia(data.get("articles", []))
        return {
            "id": "trivia",
            "num": 2,
            "name": "日本瑣碎事訓練員",
            "type": "trivia",
            "subtitle": "3 篇短文 · 日本日常",
            "opening": str(data.get("opening") or "今日日本有啲咩新鮮事？").strip(),
            "articles": data["articles"],
        }

    def gen_wear():
        recent_verbs = []
        for entry in wear_recent:
            for item in entry.get("items", []):
                if isinstance(item, dict) and item.get("verb"):
                    recent_verbs.append(item["verb"])
        avoid = ", ".join(recent_verbs[-15:]) if recent_verbs else "（無）"
        prompt = f"""{common_rules}

{wear_rules}

【近5日已用過嘅穿戴動詞（避免重複）】
{avoid}

請生成今日嘅日常穿戴日語訓練員 JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []), check_wear=True)
        return {
            "id": "wear",
            "num": 3,
            "name": "日常穿戴日語訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 穿戴動詞",
            "opening": str(data.get("opening") or "今日穿咩？").strip(),
            "questions": data["questions"],
        }

    def gen_n4_pc():
        prompt = f"""{common_rules}

{n4_pc_rules}

請生成今日嘅 N4訓練員（受身/使役）JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_pc",
            "num": 4,
            "name": "N4訓練員（受身/使役）",
            "type": "quiz",
            "subtitle": "5 題 · 受身/使役",
            "opening": str(data.get("opening") or "今日 5 條受身／使役，揀齊先交卷。").strip(),
            "questions": data["questions"],
        }

    def gen_n4_keigo():
        prompt = f"""{common_rules}

{n4_keigo_rules}

請生成今日嘅 N4訓練員（謙讓/尊敬）JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_keigo",
            "num": 5,
            "name": "N4訓練員（謙讓/尊敬）",
            "type": "quiz",
            "subtitle": "5 題 · 限定 10 組敬語動詞",
            "opening": str(data.get("opening") or "今日 5 條謙讓／尊敬語，揀齊先交卷。").strip(),
            "questions": data["questions"],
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
        "trainers": [auto_trainer, trivia_trainer, wear_trainer, n4_pc_trainer, n4_keigo_trainer],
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
    with urllib.request.urlopen(req, timeout=15) as resp:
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


def _http_post(url: str, body: dict, headers: dict, timeout: int = 20) -> dict:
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
    result = payload.get("result") or {}
    content = (result.get("response") or result.get("text") or "").strip()
    if not content:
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


# Ordered fallback list: Cloudflare first (usually faster), then NVIDIA, then OpenRouter
PROVIDERS = []

if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
    PROVIDERS.append(("Cloudflare", call_cloudflare))
if NVIDIA_API_KEY:
    PROVIDERS.append(("NVIDIA NIM", call_nvidia))
if OPENROUTER_API_KEY:
    PROVIDERS.append(("OpenRouter", call_openrouter))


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


def retry_generate(name: str, fn, attempts: int = 1):
    """Only 1 attempt per trainer to avoid long hangs. Fallback is handled inside call_llm."""
    last_err = None
    for i in range(1, attempts + 1):
        try:
            print(f"[{name}] starting attempt {i}/{attempts} at {dt.datetime.now(HK_TZ).strftime('%H:%M:%S')}", flush=True)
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
    pruned = prune_history(entries, today_str)
    pruned.append({"date": today_str, "items": items})
    return pruned[-5:]


def main() -> int:
    if not PROVIDERS:
        print("ERROR: No LLM provider credentials found.", file=sys.stderr, flush=True)
        print("Set at least one of: OPENROUTER_API_KEY, CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN, or NVIDIA_API_KEY", file=sys.stderr, flush=True)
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

    auto_history = load_json(AUTO_HISTORY_PATH, [])
    wear_history = load_json(WEAR_HISTORY_PATH, [])
    auto_recent = prune_history(auto_history, today_str)
    wear_recent = prune_history(wear_history, today_str)

    def gen_auto():
        recent_verbs = []
        for entry in auto_recent:
            for item in entry.get("items", []):
                if isinstance(item, dict) and item.get("verb"):
                    recent_verbs.append(item["verb"])
        avoid = ", ".join(recent_verbs[-20:]) if recent_verbs else "（無）"
        prompt = f"""{common_rules}

{auto_rules}

【近5日已用過嘅動詞（避免重複）】
{avoid}

請生成今日嘅自動/他動詞訓練員 JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []), check_auto=True)
        return {
            "id": "auto",
            "num": 1,
            "name": "自動/他動詞訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 混合自他動與活用",
            "opening": str(data.get("opening") or "開始咗日語練習！").strip(),
            "questions": data["questions"],
        }

    def gen_trivia():
        try:
            headlines = fetch_japan_headlines(15)
            headlines_text = "\n".join(headlines) if headlines else "（暫時攞唔到新聞）"
        except Exception as e:
            headlines_text = f"（新聞攞唔到：{e}）"
        prompt = f"""{common_rules}

{trivia_rules}

【今日日本新聞標題參考】
{headlines_text}

請生成今日嘅日本瑣碎事訓練員 JSON（3 篇短文）。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_trivia(data.get("articles", []))
        return {
            "id": "trivia",
            "num": 2,
            "name": "日本瑣碎事訓練員",
            "type": "trivia",
            "subtitle": "3 篇短文 · 日本日常",
            "opening": str(data.get("opening") or "今日日本有啲咩新鮮事？").strip(),
            "articles": data["articles"],
        }

    def gen_wear():
        recent_verbs = []
        for entry in wear_recent:
            for item in entry.get("items", []):
                if isinstance(item, dict) and item.get("verb"):
                    recent_verbs.append(item["verb"])
        avoid = ", ".join(recent_verbs[-15:]) if recent_verbs else "（無）"
        prompt = f"""{common_rules}

{wear_rules}

【近5日已用過嘅穿戴動詞（避免重複）】
{avoid}

請生成今日嘅日常穿戴日語訓練員 JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []), check_wear=True)
        return {
            "id": "wear",
            "num": 3,
            "name": "日常穿戴日語訓練員",
            "type": "quiz",
            "subtitle": "5 題 · 穿戴動詞",
            "opening": str(data.get("opening") or "今日穿咩？").strip(),
            "questions": data["questions"],
        }

    def gen_n4_pc():
        prompt = f"""{common_rules}

{n4_pc_rules}

請生成今日嘅 N4訓練員（受身/使役）JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_pc",
            "num": 4,
            "name": "N4訓練員（受身/使役）",
            "type": "quiz",
            "subtitle": "5 題 · 受身/使役",
            "opening": str(data.get("opening") or "今日 5 條受身／使役，揀齊先交卷。").strip(),
            "questions": data["questions"],
        }

    def gen_n4_keigo():
        prompt = f"""{common_rules}

{n4_keigo_rules}

請生成今日嘅 N4訓練員（謙讓/尊敬）JSON。
必須嚴格遵守所有規則。只返回 JSON，唔好有其他文字。"""
        data = call_llm(prompt)
        validate_questions(data.get("questions", []))
        return {
            "id": "n4_keigo",
            "num": 5,
            "name": "N4訓練員（謙讓/尊敬）",
            "type": "quiz",
            "subtitle": "5 題 · 限定 10 組敬語動詞",
            "opening": str(data.get("opening") or "今日 5 條謙讓／尊敬語，揀齊先交卷。").strip(),
            "questions": data["questions"],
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
        "trainers": [auto_trainer, trivia_trainer, wear_trainer, n4_pc_trainer, n4_keigo_trainer],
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
