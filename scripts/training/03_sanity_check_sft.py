from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Optional


THINKING_OPEN = "<thinking>"
THINKING_CLOSE = "</thinking>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"

RE_THINKING = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL | re.IGNORECASE)
RE_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

# Extract predicted label from <answer> block
RE_LABEL = re.compile(r"\b(good|bad)\b", re.IGNORECASE)


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(f"JSON decode error in {path} at line {line_no}: {e}") from e


def has_single_tag_block(text: str, open_tag: str, close_tag: str) -> Tuple[bool, str]:
    """
    Returns (ok, reason).
    Checks:
      - both tags exist
      - open before close
      - exactly one open and one close
    """
    n_open = text.lower().count(open_tag.lower())
    n_close = text.lower().count(close_tag.lower())
    if n_open == 0 and n_close == 0:
        return False, f"missing {open_tag}/{close_tag}"
    if n_open != 1 or n_close != 1:
        return False, f"tag_count open={n_open} close={n_close}"
    if text.lower().find(open_tag.lower()) > text.lower().find(close_tag.lower()):
        return False, "open_after_close"
    return True, "ok"


def extract_blocks(text: str) -> Tuple[Optional[str], Optional[str]]:
    m_t = RE_THINKING.search(text)
    m_a = RE_ANSWER.search(text)
    thinking = m_t.group(1).strip() if m_t else None
    answer = m_a.group(1).strip() if m_a else None
    return thinking, answer


def approx_token_count(s: str) -> int:
    """Approximate tokens by whitespace split (sanity checks only)."""
    return len(s.split())


def summarize_lengths(values: List[int]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}

    vs = sorted(values)
    n = len(vs)

    def pct(p: float) -> float:
        idx = int(round(p * (n - 1)))
        return float(vs[max(0, min(n - 1, idx))])

    return {
        "mean": float(sum(vs) / n),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "min": float(vs[0]),
        "max": float(vs[-1]),
    }


def extract_label_from_answer(answer_text: str) -> Optional[str]:
    """
    Try to extract exactly one label ('good' or 'bad') from <answer>.
    Returns 'good'/'bad' or None if missing/ambiguous.
    """
    matches = RE_LABEL.findall(answer_text or "")
    matches = [m.lower() for m in matches]
    uniq = sorted(set(matches))
    if len(uniq) == 1:
        return uniq[0]
    return None


def count_thinking_steps(thinking_text: str) -> int:
    """
    Count reasoning "steps" in <thinking>.
    Heuristic:
      - count lines starting with "1." / "2." / "-" / "•"
      - if none, fallback to number of non-empty lines
    """
    if not thinking_text:
        return 0
    lines = [ln.strip() for ln in thinking_text.splitlines() if ln.strip()]
    if not lines:
        return 0

    step_like = 0
    for ln in lines:
        if re.match(r"^(\d+[\).\:]|\-|\•)\s+", ln):
            step_like += 1

    if step_like > 0:
        return step_like

    # fallback: count non-empty lines (very rough)
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity-check SFT jsonl dataset.")
    parser.add_argument("--path", type=str, required=True, help="Path to sft_*.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=5, help="How many random examples to print")
    parser.add_argument("--max_print_chars", type=int, default=1200)
    parser.add_argument("--min_thinking_steps", type=int, default=3, help="Flag examples with fewer steps")
    args = parser.parse_args()

    path = Path(args.path)
    random.seed(args.seed)

    total = 0
    labels = Counter()
    tag_fail_reasons = Counter()
    missing_fields = Counter()

    assistant_len_tokens: List[int] = []
    thinking_len_tokens: List[int] = []
    answer_len_tokens: List[int] = []
    user_len_tokens: List[int] = []

    extracted_label_mismatch = 0
    extracted_label_missing = 0
    extracted_label_ambiguous = 0
    extracted_label_counts = Counter()

    short_thinking = 0
    thinking_steps_list: List[int] = []

    cached_examples: List[Dict] = []
    cached_bad_examples: List[Dict] = []

    for ex in iter_jsonl(path):
        total += 1

        ex_id = ex.get("id")
        if ex_id is None:
            missing_fields["id"] += 1

        label = ex.get("label")
        if label is None:
            missing_fields["label"] += 1
            label_norm = None
        else:
            label_norm = str(label).strip().lower()
            labels[label_norm] += 1

        messages = ex.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            missing_fields["messages"] += 1
            continue

        user_msg = next((m for m in messages if m.get("role") == "user"), None)
        asst_msg = next((m for m in messages if m.get("role") == "assistant"), None)

        if user_msg is None:
            missing_fields["user_message"] += 1
            continue
        if asst_msg is None:
            missing_fields["assistant_message"] += 1
            continue

        user_text = str(user_msg.get("content", ""))
        asst_text = str(asst_msg.get("content", ""))

        user_len_tokens.append(approx_token_count(user_text))
        assistant_len_tokens.append(approx_token_count(asst_text))

        ok_t, reason_t = has_single_tag_block(asst_text, THINKING_OPEN, THINKING_CLOSE)
        ok_a, reason_a = has_single_tag_block(asst_text, ANSWER_OPEN, ANSWER_CLOSE)

        if not ok_t:
            tag_fail_reasons[f"thinking:{reason_t}"] += 1
        if not ok_a:
            tag_fail_reasons[f"answer:{reason_a}"] += 1

        thinking, answer = extract_blocks(asst_text)
        if thinking is None:
            tag_fail_reasons["thinking:regex_extract_failed"] += 1
        else:
            thinking_len_tokens.append(approx_token_count(thinking))
        if answer is None:
            tag_fail_reasons["answer:regex_extract_failed"] += 1
        else:
            answer_len_tokens.append(approx_token_count(answer))

        # Label extraction check
        extracted_label = None
        if answer is not None:
            extracted_label = extract_label_from_answer(answer)
            if extracted_label is None:
                # either missing or ambiguous
                matches = RE_LABEL.findall(answer or "")
                uniq = set(m.lower() for m in matches)
                if len(uniq) == 0:
                    extracted_label_missing += 1
                else:
                    extracted_label_ambiguous += 1
            else:
                extracted_label_counts[extracted_label] += 1
                if label_norm in ("good", "bad") and extracted_label != label_norm:
                    extracted_label_mismatch += 1

        # Thinking steps check
        steps = 0
        if thinking is not None:
            steps = count_thinking_steps(thinking)
            thinking_steps_list.append(steps)
            if steps < args.min_thinking_steps:
                short_thinking += 1

        # Save some examples
        example_obj = {
            "id": ex_id,
            "label": label,
            "label_norm": label_norm,
            "label_from_answer": extracted_label,
            "thinking_steps": steps,
            "user": user_text,
            "assistant": asst_text,
            "thinking": thinking,
            "answer": answer,
        }

        if len(cached_examples) < 600:
            cached_examples.append(example_obj)

        # Cache "problematic" examples for printing
        is_bad = False
        if (not ok_t) or (not ok_a) or (thinking is None) or (answer is None):
            is_bad = True
        if extracted_label is None:
            is_bad = True
        if label_norm in ("good", "bad") and extracted_label is not None and extracted_label != label_norm:
            is_bad = True
        if thinking is not None and steps < args.min_thinking_steps:
            is_bad = True

        if is_bad and len(cached_bad_examples) < 200:
            cached_bad_examples.append(example_obj)

    # ---- Report ----
    print(f"\n=== Sanity check: {path} ===")
    print(f"Total examples: {total}")

    if missing_fields:
        print("\n[Missing / malformed fields]")
        for k, v in missing_fields.most_common():
            print(f"  {k}: {v}")

    print("\n[Label distribution (dataset 'label' field)]")
    if labels:
        for k, v in labels.most_common():
            print(f"  {k}: {v} ({v / max(1, total):.3f})")
    else:
        print("  (no labels found)")

    print("\n[Tag issues]")
    if tag_fail_reasons:
        for k, v in tag_fail_reasons.most_common(20):
            print(f"  {k}: {v}")
    else:
        print("  No tag issues detected ✔")

    print("\n[Extracted label from <answer>]")
    print(f"  extracted_label_counts: {dict(extracted_label_counts)}")
    print(f"  missing label in <answer>: {extracted_label_missing}")
    print(f"  ambiguous label in <answer>: {extracted_label_ambiguous}")
    print(f"  mismatch (label field vs <answer>): {extracted_label_mismatch}")

    print("\n[Thinking steps]")
    if thinking_steps_list:
        stats = summarize_lengths(thinking_steps_list)
        print(f"  steps stats: {stats}")
        print(f"  steps < {args.min_thinking_steps}: {short_thinking} ({short_thinking / max(1,total):.3f})")
    else:
        print("  (no thinking blocks extracted)")

    print("\n[Length stats ~tokens (whitespace approximation)]")
    print("  user:", summarize_lengths(user_len_tokens))
    print("  assistant:", summarize_lengths(assistant_len_tokens))
    print("  thinking:", summarize_lengths(thinking_len_tokens))
    print("  answer:", summarize_lengths(answer_len_tokens))

    # ---- Print samples ----
    def clip(s: Optional[str]) -> str:
        return (s or "")[: args.max_print_chars]

    n_samples = min(args.samples, len(cached_examples))
    if n_samples > 0:
        print(f"\n[Random samples: {n_samples}]")
        chosen = random.sample(cached_examples, k=n_samples)
        for i, ex in enumerate(chosen, start=1):
            print("\n" + "=" * 90)
            print(
                f"Sample {i} | id={ex['id']} | label={ex['label_norm']} | "
                f"label_from_answer={ex['label_from_answer']} | thinking_steps={ex['thinking_steps']}"
            )
            print("-" * 90)
            print("USER:\n", clip(ex["user"]))
            print("\nASSISTANT:\n", clip(ex["assistant"]))

    # Print problematic samples if any
    if cached_bad_examples:
        n_bad = min(args.samples, len(cached_bad_examples))
        print(f"\n[Problematic samples (up to {n_bad})]")
        chosen_bad = random.sample(cached_bad_examples, k=n_bad)
        for i, ex in enumerate(chosen_bad, start=1):
            print("\n" + "!" * 90)
            print(
                f"BAD Sample {i} | id={ex['id']} | label={ex['label_norm']} | "
                f"label_from_answer={ex['label_from_answer']} | thinking_steps={ex['thinking_steps']}"
            )
            print("-" * 90)
            print("USER:\n", clip(ex["user"]))
            print("\nASSISTANT:\n", clip(ex["assistant"]))
            if ex["thinking"] is not None and ex["answer"] is not None:
                print("\n[Extracted blocks]")
                print("THINKING:\n", clip(ex["thinking"]))
                print("\nANSWER:\n", clip(ex["answer"]))

    print("\nDone.")


if __name__ == "__main__":
    main()
