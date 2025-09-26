import os
import re
import json
from datetime import datetime
from typing import Any, Dict, List
from dotenv import load_dotenv

load_dotenv()

from tavily import TavilyClient
import requests

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY not set in environment. Put it in .env and restart.")

_client = TavilyClient(api_key=TAVILY_API_KEY)

LLAMA_API_URL = os.getenv("LLAMA_API_URL", "http://localhost:11434/api/chat")
LLAMA_MODEL = os.getenv("LLAMA_MODEL", "llama3.2:1b")
LLAMA_TIMEOUT = int(os.getenv("LLAMA_TIMEOUT", "120"))

HISTORY_PATH = os.getenv("SEARCH_HISTORY_PATH", "search_history.json")
MAX_SNIPPET_LEN = int(os.getenv("MAX_SNIPPET_LEN", "600"))  
NUM_SOURCES = 3                                             


def raw_search(query: str, **kwargs) -> Dict[str, Any]:
    """Call Tavily SDK search and return raw response dict."""
    return _client.search(query, **kwargs)

def _strip_markdown_and_urls(text: str) -> str:
    if not text:
        return ""
    s = text
    s = re.sub(r'!\[.*?\]\(.*?\)', '', s)                # images
    s = re.sub(r'\[([^\]]*?)\]\((?:.*?)\)', r'\1', s)    # [text](url) -> text
    s = re.sub(r'\[[A-Z0-9 _\-:,.@/]*\]', '', s)         # [HOME], [NEWS]
    s = re.sub(r'\[\d+\]', '', s)                        # [1]
    s = re.sub(r'https?://\S+', '', s)                   # http(s)
    s = re.sub(r'www\.\S+', '', s)                       # www.
    s = re.sub(r'\(\s*\)', '', s)                        # empty ()
    s = re.sub(r'\s{2,}', ' ', s).strip()
    return s


def clean_summary(text: str) -> str:
    if not text:
        return ""
    text = _strip_markdown_and_urls(text).strip()
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()] or [text]

    candidate = next((p for p in paragraphs if len(p) >= 40), paragraphs[0])

    def is_headline(p: str) -> bool:
        if re.search(r'\b[Ff]acts\b|\b[Tt]op\s+\d+\b|\bWho\s+Is\b|\bWho\'s\b', p):
            return True
        if len(p.split()) <= 6 and not p.endswith(('.', '!', '?')):
            return True
        return False

    if is_headline(candidate):
        for p in paragraphs[1:]:
            if len(p) >= 40 and not is_headline(p):
                candidate = p
                break

    sentences = re.split(r'(?<=[\.\?\!])\s+', candidate)
    picked = []
    for s in sentences:
        s = _strip_markdown_and_urls(s).strip()
        if s:
            picked.append(s)
        if len(picked) >= 2:
            break
    out = " ".join(picked) if picked else _strip_markdown_and_urls(candidate)
    out = re.sub(r'^\s*(Who\s+Is\s+[^\.\?\!]+[\?\!]*\s*)', '', out, flags=re.I).strip()
    if out and out[-1] not in '.!?':
        out += '.'
    return out


def _call_local_llama(prompt: str, model: str = LLAMA_MODEL, timeout: int = LLAMA_TIMEOUT, max_tokens: int = 512) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "num_predict": max_tokens,  # tokens to generate
            "temperature": 0.2
        }
    }
    try:
        r = requests.post(LLAMA_API_URL, json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        raise RuntimeError(f"Local Llama call failed: {e}")

    if isinstance(data, dict):
        msg = data.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return msg["content"].strip()

        for key in ("response", "output", "text", "result"):
            if isinstance(data.get(key), str):
                return data[key].strip()

        if "choices" in data and isinstance(data["choices"], (list, tuple)) and data["choices"]:
            c0 = data["choices"][0]
            if isinstance(c0, dict):
                if isinstance(c0.get("message"), dict) and isinstance(c0["message"].get("content"), str):
                    return c0["message"]["content"].strip()
                if isinstance(c0.get("text"), str):
                    return c0["text"].strip()

    return json.dumps(data, indent=2)


# ---------- Prompt builders ----------
def _build_prompt_for_summary(query: str, snippets: List[str]) -> str:
    parts = [
        "You are a concise assistant. Produce EXACTLY one concise paragraph (1–2 sentences) that directly answers the user's question.",
        "Do NOT include links, citations, source names, or headings. Start with a direct declarative sentence.",
        "",
        f"Question: {query}",
        "",
        "Use the snippets below to inform the answer (do NOT include the snippets verbatim).",
        ""
    ]
    for i, s in enumerate(snippets, start=1):
        parts.append(f"[{i}] {s}")
    parts.append("")
    parts.append("Output: a single concise paragraph (1–2 sentences), no links.")
    return "\n".join(parts)


def _build_prompt_for_bullets(query: str, snippets: List[str], max_bullets: int = 5) -> str:
    parts = [
        f"You are a concise assistant. Produce up to {max_bullets} numbered bullet points that directly answer the user's question.",
        "Each bullet should be 1–2 short sentences max. Do NOT include links, citations, or source names.",
        "",
        f"Question: {query}",
        "",
        "Use the snippets below to inform the bullets (do NOT include snippets verbatim).",
        ""
    ]
    for i, s in enumerate(snippets, start=1):
        parts.append(f"[{i}] {s}")
    parts.append("")
    parts.append(f"Output: numbered bullets, one bullet per line, up to {max_bullets} bullets, no links.")
    return "\n".join(parts)


def _build_paraphrase_prompt(fallback_text: str) -> str:
    return (
        "You are a concise assistant. Paraphrase the text below into EXACTLY one concise paragraph (1–2 sentences). "
        "Do NOT include any links, images, or citation markers. Start with a direct declarative sentence.\n\n"
        f"Text to paraphrase:\n{fallback_text}\n\nOutput: one concise paragraph (1–2 sentences), no links."
    )


def _save_history_entry(entry: Dict[str, Any]) -> None:
    try:
        if os.path.exists(HISTORY_PATH):
            try:
                with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                    if not isinstance(existing, list):
                        existing = []
            except Exception:
                existing = []
        else:
            existing = []
        existing.append(entry)
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN] Failed to save history: {e}")


def load_history(limit: int = 200) -> List[Dict[str, Any]]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data[-limit:]
    except Exception:
        return []
    return []


def user_wants_bullets(query: str) -> bool:
    if not query:
        return False
    q = query.lower()
    triggers = [
        "bullet", "bullets", "list", "points", "in bullet", "in bullets",
        "top ", "top 3", "top 5", "top 10", "headlines"
    ]
    return any(t in q for t in triggers)


SEP_PATTERN = r"[•·\u2022\u2023\u2043\u2219\-\u2013\u2014;|:]"  # bullets/mid-dots/dashes/; | :

def _split_fragments(text: str) -> list:
    """Split on common separators and sentence ends; return meaningful fragments."""
    if not text:
        return []
    s = _strip_markdown_and_urls(text)
    s = re.sub(rf"\s*{SEP_PATTERN}\s*", "\n", s)  # separators -> newlines
    parts = []
    for line in re.split(r"\n+", s):
        line = line.strip(" -—–•·\t")
        if not line:
            continue
        subs = re.split(r"(?<=[\.\?\!])\s+", line)
        for sub in subs:
            sub = sub.strip(" -—–•·\t")
            if len(sub) >= 30:  # keep substantive chunks
                parts.append(sub)
    return parts

def _dedupe_keep_order(items: list) -> list:
    seen = set()
    out = []
    for it in items:
        key = re.sub(r"\s+", " ", it.lower())
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out

def extract_candidate_bullets(snippets: List[str], max_bullets: int = 5) -> List[str]:
    """Build up to max_bullets bullets from multiple snippets."""
    frags = []
    for sn in snippets:
        frags.extend(_split_fragments(sn))
    frags = _dedupe_keep_order(frags)

    noise = re.compile(r"^(top\s+\d+|breaking|5\s+things|log in|subscribe|home|archive)\b", re.I)
    clean = [f for f in frags if not noise.match(f)]

    bullets = []
    for f in clean:
        f = _strip_markdown_and_urls(f).strip()
        if not f:
            continue
        if not f.endswith(('.', '!', '?')):
            f += '.'
        bullets.append(f)
        if len(bullets) >= max_bullets:
            break
    return bullets


def synthesize_from_top_n(query: str, prefer_local_llama: bool = True) -> Dict[str, Any]:
    raw = raw_search(query)
    data = raw if isinstance(raw, dict) else dict(raw)
    results = data.get("results") or []

    def make_snippet(text: str) -> str:
        if not text:
            return ""
        t = _strip_markdown_and_urls(text)
        if len(t) > MAX_SNIPPET_LEN:
            t = t[:MAX_SNIPPET_LEN].rsplit(" ", 1)[0] + "..."
        return t

    snippets = [make_snippet((r.get("content") or "")) for r in results[:NUM_SOURCES]]
    while len(snippets) < NUM_SOURCES:
        snippets.append("")

    fallback_snippet = ""
    if data.get("answer"):
        fallback_snippet = _strip_markdown_and_urls(str(data.get("answer")))
    elif snippets:
        fallback_snippet = snippets[0] or ""
    else:
        fallback_snippet = "No results found."

    wants_bullets = user_wants_bullets(query)
    summary = None
    synth_method = None
    llama_error = None

    try:
        if prefer_local_llama:
            if wants_bullets:
                prompt = _build_prompt_for_bullets(query, snippets, max_bullets=5)
                raw_llama = _call_local_llama(prompt, max_tokens=900)
                cleaned = _strip_markdown_and_urls(raw_llama)
                lines = [l.strip() for l in re.split(r'\n+', cleaned) if l.strip()]
                if len(lines) <= 1:
                    sents = re.split(r'(?<=[\.\?\!])\s+', cleaned)
                    lines = [s.strip() for s in sents if s.strip()][:5]
                if lines:
                    bullets = []
                    for idx, ln in enumerate(lines, start=1):
                        if re.match(r'^\d+[\.\)]\s*', ln):
                            bullets.append(ln)
                        else:
                            bullets.append(f"{idx}. {ln}")
                    summary = "\n".join(bullets)
                    synth_method = "local_llama"
            else:
                prompt = _build_prompt_for_summary(query, snippets)
                raw_llama = _call_local_llama(prompt, max_tokens=512)
                summary = clean_summary(raw_llama)
                synth_method = "local_llama"
    except Exception as e:
        llama_error = f"primary_llama_error: {e}"
        summary = None

    # Secondary paraphrase attempt
    if summary is None and prefer_local_llama and fallback_snippet:
        try:
            if wants_bullets:
                para_prompt = (
                    "Paraphrase the text below into up to 5 numbered bullets (one bullet per line). "
                    "Do NOT include links.\n\nText:\n" + fallback_snippet + "\n\nOutput: numbered bullets."
                )
                raw_par = _call_local_llama(para_prompt, max_tokens=900)
                cleaned = _strip_markdown_and_urls(raw_par)
                lines = [l.strip() for l in re.split(r'\n+', cleaned) if l.strip()]
                if len(lines) <= 1:
                    # build bullets from all snippets when model still returns one line
                    lines = extract_candidate_bullets(snippets, max_bullets=5)
                if lines:
                    bullets = []
                    for idx, ln in enumerate(lines, start=1):
                        if re.match(r'^\d+[\.\)]\s*', ln):
                            bullets.append(ln)
                        else:
                            bullets.append(f"{idx}. {ln}")
                    summary = "\n".join(bullets)
                    synth_method = "paraphrase_llama"
        except Exception as e:
            llama_error = (llama_error + " | " if llama_error else "") + f"paraphrase_llama_error: {e}"
            summary = None

    if summary is None:
        if wants_bullets:
            lines = extract_candidate_bullets(snippets, max_bullets=5)
            if not lines:
                lines = extract_candidate_bullets([fallback_snippet], max_bullets=5)
            summary = "\n".join(f"{i+1}. {ln}" for i, ln in enumerate(lines)) if lines else "No results found."
        else:
            summary = clean_summary(fallback_snippet)
        synth_method = "fallback_cleaned"

    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "query": query,
        "summary": summary,
        "synthesized_via": synth_method,
        "llama_error": llama_error,
    }
    try:
        _save_history_entry(entry)
    except Exception:
        pass

    return {"query": query, "summary": summary, "raw": data, "history_entry": entry}


def generate_chat_title(query: str) -> str:
    try:
        prompt = (
            "Summarize the following question into a short chat title of 3–5 words.\n"
            "Rules:\n"
            "- Do NOT use ALL CAPS.\n"
            "- Capitalize only the first word and proper nouns.\n"
            "- No quotes, no trailing punctuation, no links.\n\n"
            f"Question: {query}\n\nTitle:"
        )
        raw = _call_local_llama(prompt, max_tokens=24)
        title = _strip_markdown_and_urls(raw).strip()
        title = re.sub(r'["“”\[\]\(\)]', '', title).strip()
        if len(title) > 42:
            title = title[:42].rsplit(" ", 1)[0] + "…"
        if len(title) < 3:
            raise ValueError("Too short")
        return title
    except Exception:
        base = (query or "").strip().replace("\n", " ")
        if len(base) > 42:
            base = base[:42].rsplit(" ", 1)[0] + "…"
        return base or "New Chat"
