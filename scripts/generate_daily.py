#!/usr/bin/env python3
"""
Daily generator for 日語肥欣訓練.
Fixes over previous run:
- extract_json_payload() picks the BEST/LAST complete JSON object (not a 1-item draft inside reasoning text)
- Uses feedback hint on retries when validation fails
- Pre-selects 5 distinct target verbs for auto & wear (weighted + history-aware) so duplicates never happen
- Bounds/disables excessive reasoning tokens on OpenRouter/NVIDIA and falls back cleanly to Cloudflare Workers AI
- Rejects non-Japanese quiz stems and enforces PROMPT.md rules strictly
"""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import sys
import time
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

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free").strip() or "openrouter/free"

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_MODEL = os.environ.get("CLOUDFLARE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast").strip()

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "").strip()
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct").strip()

AUTO_PRIORITY = [
    "変わる", "変える", "割れる", "割る", "届く", "届ける", "送る",
    "落ちる", "落とす", "壊れる", "壊す", "破れる", "破る",
    "止まる", "止める", "起きる", "起こす",
]
AUTO_OTHER = [
    "開く", "開ける", "閉まる", "閉める", "つく", "つける", "きえる", "けす",
    "始まる", "始める", "終わる", "終える", "入る", "入れる", "出る", "出す",
    "決まる", "決める",
]
AUTO_VOCAB = set(AUTO_PRIORITY) | set(AUTO_OTHER)

WEAR_WEAR = ["きる", "はく", "かぶる", "つける", "かける", "はおる"]
WEAR_REMOVE = ["ぬぐ", "はずす", "とる"]
WEAR_VOCAB = set(WEAR_WEAR) | set(WEAR_REMOVE)

# Token tracking
TOTAL_PROMPT = 0
TOTAL_COMPLETION = 0
DEAD_PROVIDERS: set[str] = set()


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


def extract_json_payload(raw_text: str, preferred_keys: tuple[str, ...] = ("questions", "articles", "items")) -> dict:
    """
    Parse JSON from model output. When reasoning text contains draft examples,
    prefer the LAST valid JSON object that contains expected keys with the largest list length.
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty text")

    # Fast path: clean direct JSON
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"questions": parsed}
    except json.JSONDecodeError:
        pass

    # Prefer fenced ```json ... ``` blocks from last to first
    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text)
    for block in reversed(fences):
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Scan all decodable top-level JSON objects in text
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    idx = 0
    while idx < len(text):
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                candidates.append(obj)
                idx = end_pos
                continue
        except json.JSONDecodeError:
            pass
        idx = pos + 1

    if candidates:
        def score(obj: dict) -> tuple[int, int, int]:
            has_key = int(any(k in obj for k in preferred_keys))
            max_len = 0
            for k in preferred_keys:
                v = obj.get(k)
                if isinstance(v, list):
                    max_len = max(max_len, len(v))
            return (has_key, max_len, len(json.dumps(obj, ensure_ascii=False)))

        # Keep order tie-breaking toward the LAST matching candidate
        best = max(enumerate(candidates), key=lambda pair: (score(pair[1]), pair[0]))[1]
        return best

    raise ValueError(f"Could not parse JSON:\n{text[:400]}")


def _http_post(url: str, body: dict, headers: dict, timeout: int = 90) -> dict:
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


def fetch_japan_headlines(limit: int = 18) -> list[str]:
    """Fetch real recent Japan news headlines from Google News Japan RSS (free, no key)."""
    rss_url = "https://news.google.com/rss?hl=ja&gl=JP&ceid=JP:ja"
    req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    headlines: list[str] = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        if title:
            headlines.append(f"- {title}")
        if len(headlines) >= limit:
            break
    return headlines


def pick_auto_verbs(recent_auto: list[dict], count: int = 5) -> list[str]:
    recent_counts: dict[str, int] = {}
    for item in recent_auto:
        v = str(item.get("verb") or "").strip()
        if v:
            recent_counts[v] = recent_counts.get(v, 0) + 1

    # Weighted pool: priority verbs get 2 tickets, others 1; recently used verbs down-weighted
    pool: list[str] = []
    for v in AUTO_PRIORITY:
        weight = max(1, 3 - recent_counts.get(v, 0))
        pool.extend([v] * weight)
    for v in AUTO_OTHER:
        if recent_counts.get(v, 0) == 0:
            pool.append(v)

    chosen: list[str] = []
    while len(chosen) < count and pool:
        pick = random.choice(pool)
        if pick not in chosen:
            chosen.append(pick)
        pool = [x for x in pool if x != pick]
    # Safety fill if needed
    remaining = [v for v in AUTO_PRIORITY + AUTO_OTHER if v not in chosen]
    random.shuffle(remaining)
    chosen.extend(remaining[: count - len(chosen)])
    return chosen


def pick_wear_verbs(recent_wear: list[dict], count: int = 5) -> list[str]:
    recent_counts: dict[str, int] = {}
    for item in recent_wear:
        v = str(item.get("verb") or "").strip()
        if v:
            recent_counts[v] = recent_counts.get(v, 0) + 1

    # Mix 3 wear verbs + 2 remove verbs (only one of はずす / とる per day)
    wear_sorted = sorted(WEAR_WEAR, key=lambda v: (recent_counts.get(v, 0), random.random()))
    acc_remove = random.choice(["はずす", "とる"])
    remove_candidates = ["ぬぐ", acc_remove]
    random.shuffle(remove_candidates)

    chosen = wear_sorted[:3] + remove_candidates[:2]
    random.shuffle(chosen)
    return chosen[:count]


def build_providers() -> list[dict]:
    providers: list[dict] = []
    if OPENROUTER_API_KEY:
        providers.append({
            "name": f"openrouter:{OPENROUTER_MODEL}",
            "url": "https://openrouter.ai/api/v1/chat/completions",
            "model": OPENROUTER_MODEL,
            "headers": {
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://leunger0603.github.io/nihongo-daily/",
                "X-Title": "nihongo-daily",
            },
            "supports_json_mode": True,
            "reasoning_param": {"effort": "none"},
            "max_retries": 3,
        })
        if OPENROUTER_MODEL != "openrouter/free":
            providers.append({
                "name": "openrouter:openrouter/free",
                "url": "https://openrouter.ai/api/v1/chat/completions",
                "model": "openrouter/free",
                "headers": {
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://leunger0603.github.io/nihongo-daily/",
                    "X-Title": "nihongo-daily",
                },
                "supports_json_mode": True,
                "reasoning_param": {"effort": "none"},
                "max_retries": 3,
            })

    if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
        providers.append({
            "name": f"cloudflare:{CLOUDFLARE_MODEL}",
            "url": f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions",
            "model": CLOUDFLARE_MODEL,
            "headers": {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json",
            },
            "supports_json_mode": False,
            "reasoning_param": None,
            "max_retries": 3,
        })

    if NVIDIA_API_KEY:
        providers.append({
            "name": f"nvidia:{NVIDIA_MODEL}",
            "url": "https://integrate.api.nvidia.com/v1/chat/completions",
            "model": NVIDIA_MODEL,
            "headers": {
                "Authorization": f"Bearer {NVIDIA_API_KEY}",
                "Content-Type": "application/json",
            },
            "supports_json_mode": False,
            "reasoning_param": {"effort": "none"},
            "max_retries": 2,
        })

    return providers


def call_provider(provider: dict, prompt: str, max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    global TOTAL_PROMPT, TOTAL_COMPLETION
    body: dict = {
        "model": provider["model"],
        "messages": [
            {"role": "system", "content": "Return ONLY a single valid JSON object. No markdown, no thinking preamble, no explanation."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if provider.get("supports_json_mode"):
        body["response_format"] = {"type": "json_object"}
    if provider.get("reasoning_param"):
        body["reasoning"] = provider["reasoning_param"]

    try:
        payload = _http_post(provider["url"], body, provider["headers"])
    except RuntimeError as e:
        msg = str(e)
        if ("HTTP 400" in msg or "HTTP 422" in msg) and ("response_format" in body or "reasoning" in body):
            body.pop("response_format", None)
            body.pop("reasoning", None)
            payload = _http_post(provider["url"], body, provider["headers"])
        else:
            raise

    usage = payload.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    TOTAL_PROMPT += p_tok
    TOTAL_COMPLETION += c_tok
    print(f"    [{provider['name']}] tokens: {p_tok} in + {c_tok} out = {p_tok + c_tok}", flush=True)

    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices returned from {provider['name']}")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        content = (message.get("reasoning") or message.get("reasoning_content") or "").strip()
    if not content:
        finish = choices[0].get("finish_reason")
        raise RuntimeError(f"Empty content (finish_reason={finish}, keys={list(message.keys())})")

    return extract_json_payload(content)


def call_with_fallback(
    task_name: str,
    providers: list[dict],
    prompt: str,
    validator,
    max_tokens: int = 4096,
    temperature: float = 0.7,
):
    errors: list[str] = []
    active = [p for p in providers if p["name"] not in DEAD_PROVIDERS] or providers
    for idx, provider in enumerate(active):
        last_feedback = ""
        retries = int(provider.get("max_retries", 2))
        for attempt in range(1, retries + 1):
            cur_prompt = prompt if not last_feedback else f"{prompt}\n\n【修正提示】上一次輸出唔合格：{last_feedback}\n請修正並只輸出完整有效 JSON。"
            try:
                data = call_provider(provider, cur_prompt, max_tokens=max_tokens, temperature=temperature)
                return validator(data)
            except Exception as e:
                err_str = str(e)
                err_msg = f"{provider['name']} (try {attempt}): {err_str}"
                errors.append(err_msg)
                print(f"    [{task_name}] retry/fallback after error: {err_msg}", flush=True)
                if any(code in err_str for code in ("HTTP 401", "HTTP 403", "HTTP 404")):
                    DEAD_PROVIDERS.add(provider["name"])
                    break
                if "HTTP 429" in err_str:
                    if attempt == retries:
                        DEAD_PROVIDERS.add(provider["name"])
                    else:
                        time.sleep(2)
                    continue
                last_feedback = err_str[:220]
                if attempt < retries:
                    time.sleep(1.0)
        if idx < len(active) - 1:
            time.sleep(0.5)
    raise RuntimeError(f"[{task_name}] all providers failed:\n" + "\n".join(errors[-6:]))


def normalize_and_shuffle_questions(
    raw_questions: list,
    expected: int = 5,
    check_auto: bool = False,
    check_wear: bool = False,
) -> list[dict]:
    if not isinstance(raw_questions, list) or len(raw_questions) != expected:
        raise ValueError(
            f"Expected {expected} questions, got {len(raw_questions) if isinstance(raw_questions, list) else type(raw_questions).__name__}"
        )

    cleaned: list[dict] = []
    seen_verbs: set[str] = set()
    for i, q in enumerate(raw_questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"Q{i} is not an object")

        stem = str(q.get("stem") or q.get("question") or "").strip()
        stem = re.sub(r"[（(][\s\u3000]*[）)]", "（　）", stem)
        if "（　）" not in stem:
            raise ValueError(f"Q{i} missing blank （　）: {stem!r}")
        if not re.search(r"[\u3040-\u30ff]", stem):
            raise ValueError(f"Q{i} stem must be Japanese (contains no kana): {stem!r}")

        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) != 4:
            raise ValueError(f"Q{i} must have exactly 4 options")
        opts_clean = [str(o).strip() for o in opts]
        if any(not o for o in opts_clean) or len(set(opts_clean)) != 4:
            raise ValueError(f"Q{i} has empty or duplicate options: {opts_clean}")

        raw_ans = q.get("answer")
        if isinstance(raw_ans, str) and raw_ans.strip().isdigit():
            ans = int(raw_ans.strip())
        elif isinstance(raw_ans, int) and not isinstance(raw_ans, bool):
            ans = raw_ans
        else:
            raise ValueError(f"Q{i} invalid answer: {raw_ans!r}")
        if ans not in (0, 1, 2, 3):
            raise ValueError(f"Q{i} answer out of range 0..3: {ans}")

        correct_text = opts_clean[ans]
        stem_no_blank = stem.replace("（　）", "")
        if correct_text and correct_text in stem_no_blank:
            raise ValueError(f"Q{i} leaks correct option {correct_text!r} in stem: {stem!r}")

        item_dict: dict = {"num": i, "stem": stem}

        if check_auto:
            verb = str(q.get("verb") or "").strip()
            if verb not in AUTO_VOCAB:
                raise ValueError(f"Q{i} verb not in 35-verb vocab: {verb!r}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in auto quiz: {verb!r}")
            if verb in stem_no_blank:
                raise ValueError(f"Q{i} leaks target verb {verb!r} in stem: {stem!r}")
            seen_verbs.add(verb)
            item_dict["verb"] = verb

        if check_wear:
            verb = str(q.get("verb") or "").strip()
            if verb not in WEAR_VOCAB:
                raise ValueError(f"Q{i} wear verb not in allowed set: {verb!r}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in wear quiz: {verb!r}")
            if verb in stem_no_blank:
                raise ValueError(f"Q{i} leaks target wear verb {verb!r} in stem: {stem!r}")
            seen_verbs.add(verb)
            has_toru = any(re.search(r"^(とる|とります|とりました|とって|とった|とっている|とっています)$", o) for o in opts_clean)
            has_hazusu = any(re.search(r"^(はずす|はずします|はずしました|はずして|はずした|はずしている|はずしています)$", o) for o in opts_clean)
            if verb in ("とる", "はずす") and has_toru and has_hazusu:
                raise ValueError(f"Q{i} illegally puts とる and はずす together: {opts_clean}")
            has_haoru = any(re.search(r"^はお", o) for o in opts_clean)
            has_kiru = any(re.search(r"^(きる|きます|きました|きて|きた|きている|きています|き)$", o) for o in opts_clean)
            if verb in ("はおる", "きる") and has_haoru and has_kiru:
                raise ValueError(f"Q{i} illegally puts はおる and きる together: {opts_clean}")
            item_dict["verb"] = verb
            item_dict["item"] = str(q.get("item") or "").strip()

        indices = [0, 1, 2, 3]
        random.shuffle(indices)
        item_dict["options"] = [opts_clean[idx] for idx in indices]
        item_dict["answer"] = indices.index(ans)
        cleaned.append(item_dict)

    return cleaned


def validate_trivia(data: dict) -> list[dict]:
    articles = data.get("articles") or data.get("items") or []
    if not isinstance(articles, list) or len(articles) != 3:
        raise ValueError(f"Expected 3 trivia articles, got {len(articles) if isinstance(articles, list) else type(articles).__name__}")
    cleaned: list[dict] = []
    for idx, a in enumerate(articles, start=1):
        if not isinstance(a, dict):
            raise ValueError(f"Article {idx} is not an object")
        title = str(a.get("title") or "").strip()
        body = str(a.get("body") or a.get("content") or "").strip()
        if not title or not body:
            raise ValueError(f"Article {idx} missing title or body")
        stripped = re.sub(r"（[^）]*）", "", body)
        stripped = re.sub(r"\([^)]*\)", "", stripped)
        if len(stripped) > 100:
            raise ValueError(f"Article {idx} exceeds 100 chars without furigana ({len(stripped)} chars)")
        cleaned.append({"title": title, "body": body})
    return cleaned


def prune_history(entries: list, today_str: str) -> list:
    today = dt.date.fromisoformat(today_str)
    cutoff = today - dt.timedelta(days=5)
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
    return kept[-5:]


def append_history(entries: list, today_str: str, items: list, keep: int = 5) -> list:
    kept = prune_history(entries, today_str)
    kept.append({"date": today_str, "items": items})
    return kept[-keep:]


def main() -> int:
    providers = build_providers()
    if not providers:
        print("ERROR: No API key configured (OPENROUTER_API_KEY / CLOUDFLARE_* / NVIDIA_API_KEY).", file=sys.stderr)
        return 1

    now = dt.datetime.now(HK_TZ)
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M HKT")

    if today_str == "2026-12-31":
        print("2026-12-31 暫停一日：按規則唔準備、唔發放任何訓練內容。")
        return 0

    prompt_text = PROMPT_PATH.read_text(encoding="utf-8")
    auto_rules = extract_section(prompt_text, "【1. 自動/他動詞訓練員】", "【2. 日本瑣碎事")
    trivia_rules = extract_section(prompt_text, "【2. 日本瑣碎事訓練員】", "【3. 日常穿戴")
    wear_rules = extract_section(prompt_text, "【3. 日常穿戴日語訓練員】", "【4. N4")
    n4_pc_rules = extract_section(prompt_text, "【4. N4訓練員（受身/使役）】", "【5. N4")
    n4_keigo_rules = extract_section(prompt_text, "【5. N4訓練員（謙讓/尊敬）】", None)

    auto_history = prune_history(load_json(AUTO_HISTORY_PATH, []), today_str)
    wear_history = prune_history(load_json(WEAR_HISTORY_PATH, []), today_str)

    recent_auto = [item for day in auto_history for item in day.get("items", [])]
    recent_wear = [item for day in wear_history for item in day.get("items", [])]

    auto_targets = pick_auto_verbs(recent_auto, 5)
    wear_targets = pick_wear_verbs(recent_wear, 5)

    def get_qlist(data: dict, key: str = "questions"):
        if isinstance(data.get(key), list):
            return data[key]
        if key == "questions":
            for alt in ("items", "quiz"):
                if isinstance(data.get(alt), list):
                    return data[alt]
            if isinstance(data.get("data"), dict) and isinstance(data["data"].get("questions"), list):
                return data["data"]["questions"]
        return None

    def gen_auto():
        avoid = "\n".join(f"- {x.get('stem','')} / {x.get('verb','')}" for x in recent_auto[-15:])
        prompt = f"""今日日期：{today_str}（香港時間）
{auto_rules}

今日 5 題嘅正解動詞 verb 必須依序係：{json.dumps(auto_targets, ensure_ascii=False)}（5 題都要唔同活用形）。
{('近5日已出過（避免重用同一句題幹）：\n' + avoid) if avoid else ''}

只輸出 1 個 JSON 物件（必須包含齊 5 條 questions，每條 4 個唔同選項，answer 為 0~3）：
{{"opening":"短廣東話開場","questions":[{{"num":1,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{auto_targets[0]}"}},{{"num":2,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{auto_targets[1]}"}},{{"num":3,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{auto_targets[2]}"}},{{"num":4,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{auto_targets[3]}"}},{{"num":5,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{auto_targets[4]}"}}]}}
要求：stem 必須係純日文句子，絕對唔准寫出目標動詞或正解選項；場面自然。"""
        def check(data):
            qs = normalize_and_shuffle_questions(get_qlist(data), 5, check_auto=True)
            return {
                "id": "auto",
                "num": 1,
                "name": "自動/他動詞訓練員",
                "type": "quiz",
                "subtitle": "5 題 · 混合自他動與活用",
                "opening": str(data.get("opening") or "今日嘅自動／他動詞 5 題，揀齊先交卷。").strip(),
                "questions": qs,
            }
        return call_with_fallback("auto", providers, prompt, check)

    def gen_trivia():
        news_block = ""
        try:
            headlines = fetch_japan_headlines(limit=18)
            if headlines:
                news_block = "【今日日本真實新聞標題（從中揀 3 則唔同主題客觀重寫，唔好編造）】\n" + "\n".join(headlines)
        except Exception as e:
            print(f"    [trivia] RSS fetch warning: {e}", flush=True)

        prompt = f"""今日日期：{today_str}（香港時間）
{trivia_rules}

{news_block}

只輸出 1 個 JSON 物件，articles 必須剛好 3 篇；每篇 body「唔計括號振假名」<= 100 字（建議 45~80 字）；只限漢字加振假名如 駅（えき）：
{{"articles":[{{"title":"標題1（主題）","body":"..."}},{{"title":"標題2（主題）","body":"..."}},{{"title":"標題3（主題）","body":"..."}}]}}"""
        def check(data):
            articles = validate_trivia(data)
            return {
                "id": "trivia",
                "num": 2,
                "name": "日本瑣碎事訓練員",
                "type": "reading",
                "subtitle": "3 篇 · N5～N4 振假名短文",
                "articles": articles,
            }
        return call_with_fallback("trivia", providers, prompt, check, temperature=0.6)

    def gen_wear():
        avoid = "\n".join(f"- {x.get('item','')} / {x.get('verb','')}" for x in recent_wear[-10:])
        prompt = f"""今日日期：{today_str}（香港時間）
{wear_rules}

今日 5 題嘅正解動詞 verb 必須依序係：{json.dumps(wear_targets, ensure_ascii=False)}（混合唔同活用形：辞書形／ます／て／た／ている；選項全用平假名；唔好將 とる 同 はずす 並列，亦唔好將 はおる 同 きる 並列）。
stem 必須係純日文自然句子（絕對唔准用中文），所有漢字加振假名如 靴（くつ），唔准寫出目標動詞。
{('近5日已出過（避免重用同一件物）：\n' + avoid) if avoid else ''}

只輸出 1 個 JSON 物件（鍵名必須係 questions，包含齊 5 條）：
{{"opening":"短廣東話開場","questions":[{{"num":1,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{wear_targets[0]}","item":"物件"}},{{"num":2,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{wear_targets[1]}","item":"物件"}},{{"num":3,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{wear_targets[2]}","item":"物件"}},{{"num":4,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{wear_targets[3]}","item":"物件"}},{{"num":5,"stem":"...（　）...","options":["a","b","c","d"],"answer":0,"verb":"{wear_targets[4]}","item":"物件"}}]}}"""
        def check(data):
            qs = normalize_and_shuffle_questions(get_qlist(data), 5, check_wear=True)
            return {
                "id": "wear",
                "num": 3,
                "name": "日常穿戴日語訓練員",
                "type": "quiz",
                "subtitle": "5 題 · 穿戴／除動詞",
                "opening": str(data.get("opening") or "今日嘅日常穿戴 5 題，揀齊先交卷。").strip(),
                "questions": qs,
            }
        return call_with_fallback("wear", providers, prompt, check)

    def gen_n4_pc():
        prompt = f"""今日日期：{today_str}（香港時間）
{n4_pc_rules}

一次過輸出朝早 5 題（questions：只考受身同使役，兩種都要有，唔准受身使役做正解）同混合式 5 題（mixedQuestions：受身使役做正解嘅題數要多過只有受身亦多過只有使役，例如 3+1+1）。
純日文題幹同選項，漢字旁邊唔好加平假名，必須有情境，禁止入門同動詞四選一。
只輸出 1 個 JSON 物件：
{{"opening":"短廣東話開場","questions":[{{"num":1,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":2,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":3,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":4,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":5,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}}],"mixedOpening":"混合式開場","mixedQuestions":[{{"num":1,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":2,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":3,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":4,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":5,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}}]}}"""
        def check(data):
            morning = normalize_and_shuffle_questions(get_qlist(data), 5)
            mixed = normalize_and_shuffle_questions(data.get("mixedQuestions"), 5)
            return {
                "id": "n4_pc",
                "num": 4,
                "name": "N4訓練員（受身/使役）",
                "type": "quiz",
                "subtitle": "5 題 · 中級（改完可加混合式）",
                "opening": str(data.get("opening") or "朝早 5 條受身／使役中級題，揀齊先交卷。").strip(),
                "questions": morning,
                "mixedOpening": str(data.get("mixedOpening") or "加操 5 條混合式（含受身使役），揀齊先交卷。").strip(),
                "mixedQuestions": mixed,
            }
        return call_with_fallback("n4_pc", providers, prompt, check, max_tokens=5000)

    def gen_n4_keigo():
        prompt = f"""今日日期：{today_str}（香港時間）
{n4_keigo_rules}

限定 10 組敬語動詞：来る、帰る、食べる・飲む、する、行く、いる、見る、言う、知る、聞く（區分「問／請教」同「聽」）。
5 題內謙讓語同尊敬語都要有；混合辭書形、て形、ます形或過去式；漢字旁邊唔好加平假名；題幹必須係純日文句子（唔好用中文描述情境），亦唔好寫明尊敬語定謙讓語。
只輸出 1 個 JSON 物件：
{{"opening":"短廣東話開場","questions":[{{"num":1,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":2,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":3,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":4,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}},{{"num":5,"stem":"...（　）...","options":["a","b","c","d"],"answer":0}}]}}"""
        def check(data):
            qs = normalize_and_shuffle_questions(get_qlist(data), 5)
            return {
                "id": "n4_keigo",
                "num": 5,
                "name": "N4訓練員（謙讓/尊敬）",
                "type": "quiz",
                "subtitle": "5 題 · 限定 10 組敬語動詞",
                "opening": str(data.get("opening") or "今日 5 條謙讓／尊敬語，揀齊先交卷。").strip(),
                "questions": qs,
            }
        return call_with_fallback("n4_keigo", providers, prompt, check)

    print(f"Generating daily payload for {today_str} (providers: {[p['name'] for p in providers]})...", flush=True)
    print(f"Pre-selected targets -> auto: {auto_targets}, wear: {wear_targets}", flush=True)

    trainers = []
    for name, fn in [
        ("auto", gen_auto),
        ("trivia", gen_trivia),
        ("wear", gen_wear),
        ("n4_pc", gen_n4_pc),
        ("n4_keigo", gen_n4_keigo),
    ]:
        print(f"[{name}] generating...", flush=True)
        trainers.append(fn())

    daily = {
        "date": today_str,
        "updatedAt": time_str,
        "isSample": False,
        "trainers": trainers,
    }

    new_auto = append_history(
        auto_history,
        today_str,
        [{"stem": q["stem"], "verb": q.get("verb", "")} for q in trainers[0]["questions"]],
    )
    new_wear = append_history(
        wear_history,
        today_str,
        [{"item": q.get("item", ""), "verb": q.get("verb", "")} for q in trainers[2]["questions"]],
    )

    save_json(DAILY_PATH, daily)
    save_json(AUTO_HISTORY_PATH, new_auto)
    save_json(WEAR_HISTORY_PATH, new_wear)

    total = TOTAL_PROMPT + TOTAL_COMPLETION
    print("\n=== Token Usage ===", flush=True)
    print(f"Prompt: {TOTAL_PROMPT:,}  Completion: {TOTAL_COMPLETION:,}  Total: {total:,}", flush=True)
    print(f"Successfully generated {DAILY_PATH} for {today_str}!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
