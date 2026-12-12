"""Unit tests verifying zero-format-learning, determinism, n-gram writing diversity, zero item cycling, and 1M-token speed."""

from __future__ import annotations

import time

from smol_tasks.tasks import TASK_REGISTRY, list_tasks


FORBIDDEN_FORMAT_MARKERS = [
    "A)", "B)", "C)", "D)",
    "\\boxed", "Question:", "Answer:",
    "VAR ", "<|im_start|>",
]


def _ngram_diversity(text: str, n: int = 4) -> float:
    words = text.lower().split()
    if len(words) < n:
        return 1.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def test_all_tasks_short_and_1k() -> None:
    for name, spec in TASK_REGISTRY.items():
        if "short" in spec.supports_lengths:
            items_a = spec.generator(16, "short", 42)
            items_b = spec.generator(16, "short", 42)
            assert len(items_a) == 16
            assert items_a[0].prompt == items_b[0].prompt, f"{name} not deterministic"
            for it in items_a:
                for marker in FORBIDDEN_FORMAT_MARKERS:
                    assert marker not in it.prompt, f"{name} contains format marker {marker}"
                assert it.gold.strip(), f"{name} empty gold"
                assert len(it.distractors) >= 1, f"{name} missing distractors"
                assert it.gold not in it.distractors, f"{name} gold in distractors"

        if "1k" in spec.supports_lengths:
            items_1k = spec.generator(4, "1k", 42)
            assert len(items_1k) == 4
            for it in items_1k:
                assert len(it.prompt) >= 2500, f"{name}@1k too short: {len(it.prompt)} chars"


def test_writing_diversity_and_zero_cycling() -> None:
    # 1. Verify zero duplicate prompts across n=128 on all Core-12 short tasks
    for name in list_tasks(core_only=True):
        spec = TASK_REGISTRY[name]
        if "short" not in spec.supports_lengths:
            continue
        items = spec.generator(128, "short", 42)
        unique_prompts = len({it.prompt for it in items})
        assert unique_prompts == 128, f"{name} has duplicate prompts: {unique_prompts}/128"

    # 2. Verify high 4-gram diversity (>0.85) at 4K tokens (catches template repetition!)
    it_4k = TASK_REGISTRY["split_elimination"].generator(1, "4k", 42)[0]
    div_4k = _ngram_diversity(it_4k.prompt, n=4)
    assert div_4k > 0.85, f"4k filler 4-gram diversity too low: {div_4k:.3f}"

    # 3. Verify delta_ppl uses high-diversity real/multi-register prose at 4K
    dp_4k = TASK_REGISTRY["delta_ppl"].generator(1, "4k", 42)[0]
    div_dp = _ngram_diversity(dp_4k.prompt, n=4)
    assert div_dp > 0.85, f"delta_ppl@4k 4-gram diversity too low: {div_dp:.3f}"
    print(f"[OK] Writing diversity verified: split_elim@4k 4-gram={div_4k:.3f}, delta_ppl@4k 4-gram={div_dp:.3f} (source={dp_4k.metadata.get('source')})")


def test_zero_keyword_shortcuts() -> None:
    # 1. multihop_bridge: Hop 2 must NOT name the original owner (prevents 1-hop shortcut!)
    for it in TASK_REGISTRY["multihop_bridge"].generator(32, "short", 42):
        assert "received from " not in it.prompt, "multihop_bridge leaked owner in hop 2!"

    # 2. alias_coref: role_paraphrase_to_loc closing must NOT repeat the literal profession word
    from smol_tasks.tasks.multihop import _ROLE_PARAPHRASES
    for it in TASK_REGISTRY["alias_coref"].generator(32, "short", 42):
        if it.metadata.get("qtype") == "role_paraphrase_to_loc":
            closing = it.prompt.split(". ")[-1].lower()
            for lit_role in _ROLE_PARAPHRASES:
                assert f" {lit_role}" not in closing, f"alias_coref repeated literal role {lit_role}"

    # 3. container_state: closing must NOT repeat the exact target object string
    from smol_tasks.tasks.state_icl import _OBJECT_PARAPHRASES
    for it in TASK_REGISTRY["container_state"].generator(32, "short", 42):
        closing = it.prompt.split(". ")[-1].lower()
        for lit_obj in _OBJECT_PARAPHRASES:
            assert lit_obj not in closing, f"container_state repeated literal object {lit_obj}"

    print("[OK] Zero-keyword-shortcut audit passed (multihop_bridge, alias_coref, container_state)")


def test_extreme_1m_generation_speed() -> None:
    t0 = time.perf_counter()
    items = TASK_REGISTRY["split_elimination"].generator(1, "1m", 42)
    dt = time.perf_counter() - t0
    assert len(items) == 1
    assert len(items[0].prompt) >= 3_500_000, f"1m prompt too short: {len(items[0].prompt)} chars"
    assert dt < 5.0, f"1m generation too slow: {dt:.2f}s"
    print(f"[OK] 1M-token split_elimination generated {len(items[0].prompt):,} chars in {dt:.3f}s")


if __name__ == "__main__":
    test_all_tasks_short_and_1k()
    test_writing_diversity_and_zero_cycling()
    test_zero_keyword_shortcuts()
    test_extreme_1m_generation_speed()
    print(f"[ALL PASS] Verified all {len(TASK_REGISTRY)} tasks!")
