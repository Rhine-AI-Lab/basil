"""Turning a decode into the text lm-eval scores, and recording what we changed.

Generation stops only at `<|im_end|>` or the budget. The task's own stop strings
(`until`, written for plain completion models) then cut only the ANSWER -- the
text after `</think>` in think mode, all of it in no-think mode -- so they can
never truncate the reasoning (a task stopping at "\\n" would otherwise end think
mode at its first line break). The FULL output, reasoning included, is what is
returned to lm-eval and logged.
"""

from __future__ import annotations

from typing import Any

THINK_PREFILL = ""  # think mode pre-fills nothing: the model writes <think> itself
NO_THINK_PREFILL = "<think>\n\n</think>\n\n"
THINK_END = "</think>"


def prefill_text(think: bool) -> str:
    """The text the decoder was pre-filled with (it is not generated)."""
    return THINK_PREFILL if think else NO_THINK_PREFILL


def cut_at_stops(text: str, until: list[str] | None) -> str:
    """`text` up to the earliest occurrence of any stop string."""
    cut = len(text)
    for stop in until or []:
        if stop:
            at = text.find(stop)
            if at != -1:
                cut = min(cut, at)
    return text[:cut]


def finalize(generated: str, think: bool, until: list[str] | None) -> str:
    """The full output: pre-fill + generated text, with the task's stop strings
    applied to the answer only. In think mode an unclosed think block (the budget
    ran out mid-reasoning) has no answer, and is returned as is."""
    full = prefill_text(think) + generated
    if think:
        end = full.find(THINK_END)
        if end == -1:
            return full
        head = full[: end + len(THINK_END)]
        return head + cut_at_stops(full[end + len(THINK_END):], until)
    head = prefill_text(False)
    return head + cut_at_stops(full[len(head):], until)


IGNORED_NOTE = "ignored: decoding follows the [inference] settings"


def task_overrides(task_config: dict[str, Any], cfg) -> dict[str, Any]:
    """lm-eval defaults this run changed for one task: {setting: {task_default, used}}.

    `task_config` is the task's own config BEFORE any override (its YAML
    defaults, as lm-eval's TaskManager loads them)."""
    inf = cfg.inference
    if task_config.get("output_type", "generate_until") != "generate_until":
        return {
            "num_fewshot": {
                "task_default": task_config.get("num_fewshot"),
                "used": task_config.get("num_fewshot") if cfg.fewshot is None else cfg.fewshot,
            },
            "limit": {"task_default": "all samples",
                      "used": cfg.task_limit(task_config.get("task", "")) or "all samples"},
            "scoring": {
                "lm_eval_default": "the model's log-likelihood of each choice",
                "used": f"a Monte-Carlo estimate of its DUO ELBO, {inf.elbo_samples} samples "
                        "per choice (duo.likelihood): a lower bound on the log-likelihood",
            },
            "chat_template": {"lm_eval_default": "off unless --apply_chat_template",
                              "used": "off: lm-eval's raw context and continuation"},
        }
    gen = dict(task_config.get("generation_kwargs") or {})
    out: dict[str, Any] = {
        "num_fewshot": {
            "task_default": task_config.get("num_fewshot"),
            "used": task_config.get("num_fewshot") if cfg.fewshot is None else cfg.fewshot,
        },
        "max_gen_toks": {
            "task_default": gen.pop("max_gen_toks", "unset (lm-eval's own models use 256)"),
            "used": inf.max_new_tokens,
        },
        "until": {
            "task_default": gen.pop("until", None),
            "used": "generation stops at <|im_end|> or max_new_tokens; the task's stop "
                    "strings cut only the answer (after </think> in think mode, all of "
                    "it in no-think mode); the full output is returned",
        },
        "limit": {"task_default": "all samples",
                  "used": cfg.task_limit(task_config.get("task", "")) or "all samples"},
        "chat_template": {
            "lm_eval_default": "off unless --apply_chat_template",
            "used": "off: lm-eval's raw prompt, formatted by DuoInference.build_prompt"
                    f"(think={inf.think}) (ChatML user turn, block alignment, mode pre-fill)",
        },
        "fewshot_as_multiturn": {
            "lm_eval_default": True, "used": False,
            "note": "few-shot examples stay inside the single user turn",
        },
    }
    for key, value in gen.items():  # do_sample, temperature, top_p, ...
        out[f"generation_kwargs.{key}"] = {"task_default": value, "used": IGNORED_NOTE}
    return out
