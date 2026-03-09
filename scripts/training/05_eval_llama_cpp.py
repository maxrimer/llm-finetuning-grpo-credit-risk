from __future__ import annotations
import argparse, json, re
from pathlib import Path
import requests
from tqdm import tqdm

RE_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
RE_THINK = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE)
RE_LABEL = re.compile(r"\b(good|bad)\b", re.IGNORECASE)

def parse(text: str):
    """
    Returns:
      format_ok: bool  -> есть ли и <thinking>, и <answer>
      pred: Optional[str] -> 'good'/'bad' если удалось извлечь, иначе None
    """
    text = (text or "").strip()

    has_answer_tag = bool(RE_ANSWER.search(text))
    has_think_tag = bool(RE_THINK.search(text))
    format_ok = has_answer_tag and has_think_tag

    # 1) Пытаемся вытащить из <answer>...</answer>
    m = RE_ANSWER.search(text)
    if m:
        ans = m.group(1)
        labs = sorted(set(x.lower() for x in RE_LABEL.findall(ans)))
        if len(labs) == 1:
            return format_ok, labs[0]
        return format_ok, None

    # 2) Fallback: если тегов нет, но модель ответила просто "good"/"bad"
    # или в тексте встречается ровно одна метка.
    labs = sorted(set(x.lower() for x in RE_LABEL.findall(text)))
    if len(labs) == 1:
        return False, labs[0]

    return False, None

def call(base_url, system_prompt, prompt, temperature, max_tokens, timeout):
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/processed/llm_test.jsonl")
    ap.add_argument("--base_url", default="http://127.0.0.1:8080")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--out", default="data/processed/llm_base_eval.json")
    args = ap.parse_args()

    system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

    rows = []
    with open(args.test, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if args.max_samples and args.max_samples > 0:
        rows = rows[:args.max_samples]

    total = 0
    correct = 0
    fmt_ok_cnt = 0
    parsed_cnt = 0

    detailed = []

    for r in tqdm(rows, desc="Eval base Qwen (llama.cpp)"):
        text = call(args.base_url, system_prompt, r["prompt"], args.temperature, args.max_tokens, args.timeout)
        fmt_ok, pred = parse(text)
        gold = r["label"]

        total += 1
        if fmt_ok:
            fmt_ok_cnt += 1
        if pred is not None:
            parsed_cnt += 1
        if pred == gold:
            correct += 1

        detailed.append({
            "row_id": r["row_id"],
            "gold": gold,
            "pred": pred,
            "format_ok": fmt_ok,
            "text": text
        })

    result = {
        "n": total,
        "accuracy": correct / total if total else 0.0,
        "format_rate": fmt_ok_cnt / total if total else 0.0,
        "parsed_rate": parsed_cnt / total if total else 0.0,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "base_url": args.base_url,
        "samples": detailed[:50]
    }
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["n","accuracy","format_rate","parsed_rate"]}, indent=2))

if __name__ == "__main__":
    main()
    