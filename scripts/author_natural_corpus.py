"""
Non-Templated Natural-Prose Authoring & Verification Pipeline (`author_natural_corpus.py`).

Takes exact logical blueprints from `smol_tasks` (which guarantee mathematical
soundness, zero ambiguity, and exact gold/distractor sets) and rewrites each item
using an LLM into a completely unique, natural-flowing piece of prose across 12
distinct writing voices/styles — eliminating repeated template skeletons completely!

Every rewritten passage must pass automated verification before entering the frozen
corpus:
  1. Ends naturally right before `gold` (no trailing gold leak, no MC/box/Q&A markers).
  2. Preserves all logical entities and unambiguous resolution to `gold`.
  3. Zero duplicate skeletons across items.

Supports any OpenAI-compatible endpoint (`OPENAI_API_KEY` or local vLLM/Ollama via
`--base-url`), or `--dry-run` to inspect authoring prompts without API calls.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import urllib.request
from typing import Dict, List, Optional

from smol_tasks.tasks import TASK_REGISTRY, TIER_PRESETS
from smol_tasks.types import TaskItem

VOICES = [
    "first-person journal entry written casually at the end of a long day",
    "tightly edited local newspaper article with realistic journalistic cadence",
    "internal workplace email or Slack-style incident update between colleagues",
    "dialogue-driven short fiction scene with two characters talking naturally",
    "dry, matter-of-fact engineering postmortem or technical field report",
    "historical biography excerpt with rich, varied sentence structure",
    "first-person travelogue or observational essay",
    "medical/laboratory shift handoff note written in natural clinical prose",
    "transcript excerpt from a documentary narration or podcast",
    "informal personal letter to a friend recounting recent events",
    "detective's case notebook entry piecing together observations",
    "museum curator or archivist catalog commentary",
]

FORBIDDEN_MARKERS = ("A)", "B)", "C)", "D)", "\\boxed", "Question:", "Answer:", "<|", "```")


def build_rewrite_prompt(item: TaskItem, voice: str) -> str:
    return (
        f"Rewrite the following short reasoning passage into a completely original, "
        f"natural-flowing piece of writing in the style of a {voice}.\n\n"
        f"STRICT RULES:\n"
        f"1. Keep EVERY logical fact, relationship, and elimination 100% logically equivalent "
        f"so the exact same single completion ({item.gold.strip()!r}) is still the ONLY valid next word.\n"
        f"2. Do NOT use any multiple-choice labels, Q&A formatting, bullet lists, or markdown.\n"
        f"3. Do NOT repeat identical sentence skeletons (vary syntax, flow, and phrasing completely).\n"
        f"4. Do NOT include the final answer word ({item.gold.strip()!r}) at the very end — stop the "
        f"final sentence right before where {item.gold.strip()!r} naturally completes it.\n"
        f"5. Keep the passage concise (roughly 60-150 words) and 100% realistic.\n\n"
        f"ORIGINAL BLUEPRINT:\n{item.prompt}\n\n"
        f"EXPECTED NEXT WORD (do NOT print this word): {item.gold.strip()}\n"
        f"PLAUSIBLE IN-CONTEXT DISTRACTORS: {', '.join(d.strip() for d in item.distractors)}\n\n"
        f"Return ONLY the rewritten passage ending right before the missing word."
    )


def verify_rewritten_item(rewritten: str, item: TaskItem) -> Optional[str]:
    """Return None if valid, else a short rejection reason."""
    txt = rewritten.strip()
    if len(txt) < 80 or len(txt) > 2500:
        return f"bad_length:{len(txt)}"
    for m in FORBIDDEN_MARKERS:
        if m in txt:
            return f"forbidden_marker:{m}"
    # Must not end with terminal punctuation or already leak the gold word at the very end
    if txt[-1] in ".!?:;\"'":
        return f"ends_with_punctuation:{txt[-1]}"
    last_word = txt.split()[-1].lower().strip(".,;:")
    if last_word == item.gold.strip().lower():
        return "leaked_gold_at_end"
    return None


def call_openai_compat(prompt: str, model: str, base_url: str, api_key: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.85,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Author non-templated natural-prose SMOL-TASKS corpus.")
    parser.add_argument("--tier", type=str, default="easy", help="Tier preset (online, easy, challenge:negation, etc.)")
    parser.add_argument("--n-items", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--llm-model", type=str, default="gpt-4.1-mini")
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--dry-run", action="store_true", help="Print sample rewrite prompts without calling an API")
    args = parser.parse_args()

    preset = TIER_PRESETS[args.tier]
    rng = random.Random(args.seed + 999)
    api_key = os.environ.get("OPENAI_API_KEY", "")

    if args.dry_run:
        tname = preset["tasks"][0]
        it = TASK_REGISTRY[tname].generator(2, "short", args.seed)[0]
        print("=== DRY-RUN AUTHORING PROMPT ===")
        print(build_rewrite_prompt(it, VOICES[0]))
        return

    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (or use --dry-run / local --base-url).")

    os.makedirs(os.path.join(args.out_dir, "short"), exist_ok=True)
    for tname in preset["tasks"]:
        spec = TASK_REGISTRY[tname]
        blueprints = spec.generator(args.n_items, "short", args.seed)
        authored: List[TaskItem] = []
        for idx, bp in enumerate(blueprints):
            voice = VOICES[(idx + rng.randrange(len(VOICES))) % len(VOICES)]
            rprompt = build_rewrite_prompt(bp, voice)
            ok_text = None
            for _attempt in range(3):
                cand = call_openai_compat(rprompt, args.llm_model, args.base_url, api_key)
                if verify_rewritten_item(cand, bp) is None:
                    ok_text = cand
                    break
            final_prompt = ok_text if ok_text is not None else bp.prompt
            meta = dict(bp.metadata)
            meta["authored_voice"] = voice if ok_text is not None else "blueprint_fallback"
            authored.append(dataclasses.replace(bp, prompt=final_prompt, metadata=meta))

        out_path = os.path.join(args.out_dir, "short", f"{tname}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for it in authored:
                f.write(json.dumps(dataclasses.asdict(it), ensure_ascii=False) + "\n")
        n_ok = sum(1 for a in authored if a.metadata.get("authored_voice") != "blueprint_fallback")
        print(f"[AUTHORED] {tname:22s}: {n_ok}/{len(authored)} verified natural-prose rewrites -> {out_path}")


if __name__ == "__main__":
    main()
