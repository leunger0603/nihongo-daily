#!/usr/bin/env python3
"""
Daily generator for 日語肥欣訓練.
Builds on user's OpenRouter + token-tracking setup with:
- Automatic retry & fallback (OpenRouter configured model -> openrouter/free -> Cloudflare -> NVIDIA)
- Correct index.html schema (trivia uses type="reading" & articles[], n4_pc includes mixedQuestions[])
- Real recent Japan headlines from Google News JP RSS (free, no key)
- Strict JSON & rule validation (no fake placeholder options, no verb leak in stem, option shuffling)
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

    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"questions": parsed}
    except json.JSONDecodeError:
        pass

    # Find first complete JSON object using raw_decode
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    # Fallback: try largest { ... } span
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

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
            "supports_reasoning": True,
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
                "supports_reasoning": True,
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
            "supports_reasoning": False,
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
            "supports_reasoning": False,
        })

    return providers


def call_provider(provider: dict, prompt: str, max_tokens: int = 4096, temperature: float = 0.7) -> dict:
    global TOTAL_PROMPT, TOTAL_COMPLETION
    body: dict = {
        "model": provider["model"],
        "messages": [
            {"role": "system", "content": "Return only valid JSON. No markdown, no explanation."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if provider.get("supports_json_mode"):
        body["response_format"] = {"type": "json_object"}
    if provider.get("supports_reasoning"):
        body["reasoning"] = {"effort": "low"}

    try:
        payload = _http_post(provider["url"], body, provider["headers"])
    except RuntimeError as e:
        # Retry once without optional response_format/reasoning if provider rejects them (HTTP 400/422)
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

    # Fallback: some reasoning models place JSON inside reasoning / reasoning_content
    if not content:
        content = (message.get("reasoning") or message.get("reasoning_content") or "").strip()

    if not content:
        finish = choices[0].get("finish_reason")
        raise RuntimeError(f"Empty content (finish_reason={finish}, keys={list(message.keys())})")

    return extract_json_payload(content)


DEAD_PROVIDERS: set[str] = set()


def call_with_fallback(task_name: str, providers: list[dict], prompt: str, validator, max_tokens: int = 4096, temperature: float = 0.7):
    errors: list[str] = []
    active = [p for p in providers if p["name"] not in DEAD_PROVIDERS] or providers
    for idx, provider in enumerate(active):
        for attempt in range(1, 3):
            try:
                data = call_provider(provider, prompt, max_tokens=max_tokens, temperature=temperature)
                return validator(data)
            except Exception as e:
                err_str = str(e)
                err_msg = f"{provider['name']} (try {attempt}): {err_str}"
                errors.append(err_msg)
                print(f"    [{task_name}] retry/fallback after error: {err_msg}", flush=True)
                # Don't waste retries on permanent errors; skip rate-limited models for the rest of this run
                if any(code in err_str for code in ("HTTP 401", "HTTP 403", "HTTP 404")):
                    DEAD_PROVIDERS.add(provider["name"])
                    break
                if "HTTP 429" in err_str:
                    if attempt == 2:
                        DEAD_PROVIDERS.add(provider["name"])
                    else:
                        time.sleep(2)
                    continue
                if attempt == 1:
                    time.sleep(1.5)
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
        raise ValueError(f"Expected {expected} questions, got {len(raw_questions) if isinstance(raw_questions, list) else type(raw_questions).__name__}")

    cleaned: list[dict] = []
    seen_verbs: set[str] = set()
    for i, q in enumerate(raw_questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"Q{i} is not an object")

        stem = str(q.get("stem") or q.get("question") or "").strip()
        stem = stem.replace("()", "（　）").replace("( )", "（　）").replace("(　)", "（　）").replace("（ ）", "（　）")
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

        # Enforce "題幹唔准直接寫出正確選項/目標動詞"
        if correct_text and correct_text in stem.replace("（　）", ""):
            raise ValueError(f"Q{i} leaks correct option {correct_text!r} in stem: {stem!r}")

        item_dict: dict = {"num": i, "stem": stem}

        if check_auto:
            verb = str(q.get("verb") or "").strip()
            if verb not in AUTO_VOCAB:
                raise ValueError(f"Q{i} verb not in 35-verb vocab: {verb!r}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in auto quiz: {verb!r}")
            if verb in stem.replace("（　）", ""):
                raise ValueError(f"Q{i} leaks target verb {verb!r} in stem: {stem!r}")
            seen_verbs.add(verb)
            item_dict["verb"] = verb

        if check_wear:
            verb = str(q.get("verb") or "").strip()
            if verb not in WEAR_VOCAB:
                raise ValueError(f"Q{i} wear verb not in allowed set: {verb!r}")
            if verb in seen_verbs:
                raise ValueError(f"Duplicate target verb in wear quiz: {verb!r}")
            if verb in stem.replace("（　）", ""):
                raise ValueError(f"Q{i} leaks target wear verb {verb!r} in stem: {stem!r}")
            seen_verbs.add(verb)
            has_toru = any(re.search(r"^(とる|とります|とりました|とって|とった|とっている|とっています)$", o) for o in opts_clean)
            has_hazusu = any(re.search(r"^(はずす|はずします|はずしました|はずして|はずした|はずしている|はずしています)$", o) for o in opts_clean)
            if has_toru and has_hazusu:
                raise ValueError(f"Q{i} illegally puts とる and はずす together: {opts_clean}")
            item_dict["verb"] = verb
            item_dict["item"] = str(q.get("item") or "").strip()

        # Shuffle options so the correct answer is evenly distributed (not stuck at 0!)
        indices = [0, 1, 2, 3]
        random.shuffle(indices)
        shuffled_opts = [opts_clean[idx] for idx in indices]
        new_ans = indices.index(ans)

        item_dict["options"] = shuffled_opts
        item_dict["answer"] = new_ans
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

    def gen_auto():
        avoid = "\n".join(f"- {x.get('stem','')} / {x.get('verb','')}" for x in recent_auto[-15:])
        prompt = f"""今日日期：{today_str}（香港時間）
{auto_rules}

{('近5日已出過（避免重用）：\n' + avoid) if avoid else ''}

只輸出 JSON，格式：
{{"opening":"一句短廣東話開場","questions":[{{"num":1,"stem":"自然生活日文句留（　）","options":["選項1","選項2","選項3","選項4"],"answer":0,"verb":"辭書形"}}]}}
注意：questions 正好 5 條；answer 為 0~3 整數；4 個選項全部唔同；題幹絕對唔准寫出目標動詞。"""
        def check(data):
            qs = normalize_and_shuffle_questions(data.get("questions"), 5, check_auto=True)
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

只輸出 JSON，格式：
{{"articles":[{{"title":"中文或粵語標題（主題）","body":"N5-N4 日文短文，只限漢字加振假名如 駅（えき），平假名/片假名/助詞唔好重複加括號"}}]}}
注意：articles 正好 3 篇；每篇正文「唔計括號振假名」<= 100 字（建議 45~80 字）。"""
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

{('近5日已出過（避免重用）：\n' + avoid) if avoid else ''}

只輸出 JSON，格式：
{{"opening":"一句短廣東話開場","questions":[{{"num":1,"stem":"N4自然日文句留（　），漢字加振假名如 靴（くつ）","options":["平假名1","平假名2","平假名3","平假名4"],"answer":0,"verb":"辭書形","item":"衣物或配件"}}]}}
注意：questions 正好 5 條；混合唔同活用形同穿戴/除；answer 為 0~3；題幹唔准寫出目標動詞。"""
        def check(data):
            qs = normalize_and_shuffle_questions(data.get("questions"), 5, check_wear=True)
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

請一次過輸出朝早 5 題（questions：只考受身同使役，兩種都要有，唔准受身使役做正解）同埋可選混合式 5 題（mixedQuestions：受身使役做正解嘅題數要多過只有受身亦多過只有使役，例如 3+1+1）。
漢字旁邊唔好加平假名。
只輸出 JSON，格式：
{{"opening":"一句短廣東話開場","questions":[{{"num":1,"stem":"有情境日文句留（　）","options":["選項1","選項2","選項3","選項4"],"answer":0}}],"mixedOpening":"混合式一句短廣東話開場","mixedQuestions":[{{"num":1,"stem":"有情境日文句留（　）","options":["選項1","選項2","選項3","選項4"],"answer":0}}]}}"""
        def check(data):
            morning = normalize_and_shuffle_questions(data.get("questions"), 5)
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

補充限定 10 組敬語動詞：来る、帰る、食べる・飲む、する、行く、いる、見る、言う、知る、聞く（區分「問／請教」同「聽」）。
5 題內謙讓語同尊敬語都要有；混合辭書形、て形、ます形或過去式；漢字旁邊唔好加平假名；題幹必須係純日文句子（唔好用中文描述情境），亦唔好寫明尊敬語定謙讓語。
只輸出 JSON，格式：
{{"opening":"一句短廣東話開場","questions":[{{"num":1,"stem":"純日文有情境句留（　）","options":["選項1","選項2","選項3","選項4"],"answer":0}}]}}"""
        def check(data):
            qs = normalize_and_shuffle_questions(data.get("questions"), 5)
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
