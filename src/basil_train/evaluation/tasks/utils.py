"""Prompts and scoring for our lm-eval tasks, matched to what SFT trained.

SFT prompts are the bare problem (98-100% of math prompts carry no format
instruction), math and STEM answers end in `\\boxed{...}` (~100%), code answers
end in a fenced code block, and multiple choice is written as the question
followed by one `A: option` line per choice. So the tasks give the model the
benchmark's original problem text and score the LAST `\\boxed{}` (math, STEM)
or the LAST code block (code) of the full output. A diffusion decode returns
the full output (reasoning included; see evaluation.output); the answer is read
after `</think>` when there is one.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from fractions import Fraction
from pathlib import Path

THINK_END = "</think>"
LETTERS = "ABCDEFGHIJ"


# ---- reading the answer ----

def final_answer(output: str) -> str:
    """The text after the last `</think>`, or all of it without one."""
    at = output.rfind(THINK_END)
    return output[at + len(THINK_END):] if at != -1 else output


def last_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` / `\\fbox{...}` (nested braces kept)."""
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        bare = re.findall(r"\\boxed\s+([^\s$]+)", text)
        return bare[-1] if bare else None
    start, depth = starts[-1], 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def strip_text(answer: str) -> str:
    """`\\text{C}` -> `C`, `$x$` -> `x`, surrounding spaces and dots removed."""
    answer = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", answer)
    return answer.replace("$", "").strip().strip(".").strip()


# ---- GSM8K: a number ----

def gsm8k_target(doc: dict) -> str:
    return doc["answer"].split("####")[-1].strip()


def _number(text: str | None) -> float | None:
    if text is None:
        return None
    text = strip_text(text).replace(",", "").replace("\\%", "").replace("%", "")
    text = re.sub(r"\\(?:dfrac|frac)\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    found = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", text)
    if not found:
        return None
    value = found[-1]
    try:
        if "/" in value:
            a, b = value.split("/")
            return float(a) / float(b)
        return float(value)
    except (ValueError, ZeroDivisionError):
        return None


def process_gsm8k(doc: dict, results: list[str]) -> dict:
    answer = final_answer(results[0])
    boxed = last_boxed(answer)
    gold = _number(gsm8k_target(doc))
    pred = _number(boxed)
    return {
        "exact_match": float(pred is not None and gold is not None and abs(pred - gold) < 1e-6),
        "boxed_rate": float(boxed is not None),
    }


# ---- MATH-500 / AIME: math equivalence on the boxed answer ----

def _verify(gold: str, answer: str) -> bool:
    from math_verify import parse, verify

    boxed = last_boxed(answer)
    if boxed is None:
        return False
    try:
        return bool(verify(parse("$" + gold + "$"), parse("$" + boxed + "$")))
    except Exception:  # an unparsable prediction is simply wrong
        return False


def process_math(doc: dict, results: list[str]) -> dict:
    answer = final_answer(results[0])
    return {
        "exact_match": float(_verify(str(doc["answer"]), answer)),
        "boxed_rate": float(last_boxed(answer) is not None),
    }


def process_aime(doc: dict, results: list[str]) -> dict:
    answer = final_answer(results[0])
    boxed = last_boxed(answer)
    pred = _number(boxed)
    # Read like the prediction: one AIME 2025 gold answer is "336^\\circ".
    gold = _number(str(doc["answer"]))
    if gold is None:
        raise ValueError(f"AIME gold answer without a number: {doc['answer']!r}")
    return {
        "exact_match": float(pred is not None and abs(pred - gold) < 1e-6),
        "boxed_rate": float(boxed is not None),
    }


# ---- multiple choice (GPQA-Diamond, MMLU-Pro, MMLU), written as SFT's STEM data ----

def render_choices(question: str, options: list[str]) -> str:
    """The question, then one `A: option` line per choice (SFT's STEM style)."""
    return question.rstrip() + "\n" + "\n".join(
        f"{LETTERS[i]}: {option}" for i, option in enumerate(options)
    )


_GPQA_OPTION = re.compile(r"^([A-D])\.\s+(.*)$")


def gpqa_prompt(doc: dict) -> str:
    """GPQA-Diamond stores its options as `A. ...` lines inside the question;
    re-rendered as `A: ...` lines to match SFT."""
    text = doc["question"].rstrip()
    # Each option runs from its `A.`..`D.` marker at a line start to the next
    # marker (options may span lines or be separated by blank lines). Take the
    # last A whose B, C, D follow in order.
    marks = [(m.group(1), m.start(), m.end()) for m in re.finditer(r"(?m)^([A-D])\.[ \t]", text)]
    for i in range(len(marks) - 1, -1, -1):
        if [m[0] for m in marks[i:i + 4]] == list("ABCD") and len(marks) - i == 4:
            starts = marks[i:]
            options = [
                text[start_end: (starts[k + 1][1] if k < 3 else len(text))].strip()
                for k, (_, _, start_end) in enumerate(starts)
            ]
            return render_choices(text[: starts[0][1]].rstrip(), options)
    return doc["question"]  # options not at the end in A..D order: leave as published


def mmlu_pro_prompt(doc: dict) -> str:
    return render_choices(doc["question"], list(doc["options"]))


def _letter(answer: str, n_choices: int) -> str | None:
    boxed = last_boxed(answer)
    if boxed is not None:
        text = strip_text(boxed).strip("()").strip()
        match = re.match(r"^([A-J])\b", text)
        if match and match.group(1) in LETTERS[:n_choices]:
            return match.group(1)
    match = re.findall(r"answer is \(?([A-J])\)?", answer)
    return match[-1] if match and match[-1] in LETTERS[:n_choices] else None


def process_gpqa(doc: dict, results: list[str]) -> dict:
    pred = _letter(final_answer(results[0]), 4)
    return {"exact_match": float(pred == doc["answer"].strip()), "answered_rate": float(pred is not None)}


def process_mmlu_pro(doc: dict, results: list[str]) -> dict:
    pred = _letter(final_answer(results[0]), len(doc["options"]))
    return {"exact_match": float(pred == doc["answer"].strip()), "answered_rate": float(pred is not None)}


def mmlu_prompt(doc: dict) -> str:
    return render_choices(doc["question"], list(doc["choices"]))


def mmlu_target(doc: dict) -> str:
    """MMLU stores the answer as the choice's index."""
    return LETTERS[doc["answer"]]


def process_mmlu(doc: dict, results: list[str]) -> dict:
    pred = _letter(final_answer(results[0]), len(doc["choices"]))
    return {"exact_match": float(pred == mmlu_target(doc)), "answered_rate": float(pred is not None)}


# ---- code (HumanEval, MBPP): the last fenced code block, executed ----

def last_code_block(text: str) -> str | None:
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


_CODE_EVAL = None


def _passes(program: str, test: str) -> bool:
    """Run `program` then `test` in lm-eval's sandbox-less executor (needs
    HF_ALLOW_CODE_EVAL=1, which src/basil_train/scripts/eval_run.py sets only when the config
    has eval.allow_code_execution = true)."""
    global _CODE_EVAL
    if _CODE_EVAL is None:
        import evaluate

        _CODE_EVAL = evaluate.load("code_eval")
    scores, _ = _CODE_EVAL.compute(references=[test], predictions=[[program]], k=[1])
    return scores["pass@1"] > 0


def humaneval_prompt(doc: dict) -> str:
    return doc["prompt"]


def process_humaneval(doc: dict, results: list[str]) -> dict:
    code = last_code_block(final_answer(results[0]))
    if code is None:
        return {"pass@1": 0.0, "code_rate": 0.0}
    if f"def {doc['entry_point']}" not in code:  # a body only: complete the stub
        code = doc["prompt"] + code
    test = doc["test"] + f"\n\ncheck({doc['entry_point']})\n"
    return {"pass@1": float(_passes(code, test)), "code_rate": 1.0}


def mbpp_prompt(doc: dict) -> str:
    """The task text, then its tests (which name the function), as KodCode's
    SFT prompts append theirs."""
    return doc["text"].strip() + "\n\n" + "\n".join(doc["test_list"])


def process_mbpp(doc: dict, results: list[str]) -> dict:
    code = last_code_block(final_answer(results[0]))
    if code is None:
        return {"pass@1": 0.0, "code_rate": 0.0}
    test = (doc.get("test_setup_code") or "") + "\n" + "\n".join(doc["test_list"]) + "\n"
    return {"pass@1": float(_passes(code, test)), "code_rate": 1.0}


# ---- Countdown: an arithmetic expression over the given numbers ----
# Scored as SFT's reasoning-gym rows were kept (the data pipeline's
# synth/rg_check.py, strict): the answer after `</think>` is the last
# <answer></answer>, else the first `\boxed{}`, else the whole final response,
# and it must use every given number exactly once and equal the target.
# reasoning-gym evaluates with sympy's parse_expr (an eval); this walks the AST.

COUNTDOWN_DATA = Path(__file__).parent / "data" / "countdown.jsonl"
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def countdown_dataset(**kwargs):
    """The eval set (`data/countdown.jsonl`) as a `test` split."""
    import datasets

    rows = [json.loads(line) for line in COUNTDOWN_DATA.read_text().splitlines() if line.strip()]
    return datasets.DatasetDict({"test": datasets.Dataset.from_list(rows)})


def countdown_answer(output: str) -> str | None:
    """None when the reasoning never ended."""
    if THINK_END not in output:
        return None
    final = final_answer(output)
    tagged = re.findall(r"<answer>\s?(.*?)\s?</answer>", final, flags=re.S)
    if tagged:
        return tagged[-1].strip()
    boxed = re.search(r"\\boxed\{([^}]+)\}", final)
    return boxed.group(1).strip() if boxed else final.strip()


def countdown_eval(expression: str) -> tuple[Fraction, list[int]] | None:
    """(exact value, integers used) of `+ - * /`, brackets and integers only;
    None for anything else, or a division by zero."""
    if len(expression) > 1000:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        return None
    used: list[int] = []

    def value(node) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")

    try:
        return value(tree.body), used
    except (ValueError, ZeroDivisionError, RecursionError):
        return None


def process_countdown(doc: dict, results: list[str]) -> dict:
    answer = countdown_answer(results[0])
    evaluated = countdown_eval(answer) if answer else None
    correct = (evaluated is not None and evaluated[0] == doc["target"]
               and sorted(evaluated[1]) == sorted(doc["numbers"]))
    return {"exact_match": float(correct), "parsed_rate": float(evaluated is not None)}
