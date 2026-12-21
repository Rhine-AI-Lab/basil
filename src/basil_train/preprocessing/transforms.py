"""Per-row transforms: an upstream SFT row -> the prompt / reasoning / answer Basil-1B was trained on.

Used by `reproduce` for sources the recipe lists by reference: the row is read from the upstream file, turned
into prompt / reasoning / answer here, formatted with the chat template and checked against the recipe's hash.
Each transform is the per-row part of how the source was prepared; which rows were kept (correctness flags,
duplicate prompts, length limits, benchmark overlap) is already decided by the recipe's list, so none of that is
repeated here. A transform returns None for a row it cannot turn into a sample.

    TRANSFORMS[name] = (columns to read, function)
"""

import re

R1_THINK = ("<think>", "</think>")


def split_think(text: str) -> tuple[str, str] | None:
    """`...<think>reasoning</think>answer` -> (reasoning, answer), both stripped and non-empty; None unless
    there is exactly one <think> before exactly one </think>."""
    open_, close = R1_THINK
    if text.count(open_) != 1 or text.count(close) != 1 or text.index(open_) > text.index(close):
        return None
    reasoning, answer = text.split(open_, 1)[1].split(close, 1)
    reasoning, answer = reasoning.strip(), answer.strip()
    return (reasoning, answer) if reasoning and answer else None


def _sample(prompt: str, reasoning: str, answer: str) -> dict:
    return {"prompt": prompt, "reasoning": reasoning, "answer": answer}


def nemotron_sft_code(row: dict) -> dict | None:
    """nvidia/Nemotron-Pretraining-SFT-v1 (Nemotron-SFT-Code): one `text` holding a task and a solution, either
    `task <think>reasoning</think> solution` or `task\\n\\n\\n\\nsolution` (no reasoning)."""
    text = row["text"] or ""
    open_, close = R1_THINK
    if open_ in text or close in text:
        if text.count(open_) != 1 or text.count(close) != 1 or text.index(open_) > text.index(close):
            return None
        prompt, rest = text.split(open_, 1)
        reasoning, answer = rest.split(close, 1)
    elif "\n\n\n\n" in text:
        prompt, answer = text.split("\n\n\n\n", 1)
        reasoning = ""
    else:
        return None
    prompt, reasoning, answer = prompt.strip(), reasoning.strip(), answer.strip()
    return _sample(prompt, reasoning, answer) if prompt and answer else None


def kodcode(row: dict) -> dict | None:
    """KodCode/KodCode-V1-SFT-R1: `question`, and `conversations` whose one gpt turn is R1's
    `<think>reasoning</think> answer`."""
    prompt = (row["question"] or "").strip()
    replies = [m["value"] for m in row["conversations"] or [] if m["from"] == "gpt"]
    parts = split_think(replies[0]) if prompt and len(replies) == 1 else None
    return _sample(prompt, *parts) if parts else None


def chat_messages(row: dict) -> dict | None:
    """Single-turn `messages` (one user, one assistant turn), the reply being `<think>reasoning</think> answer`
    (PrimeIntellect/SYNTHETIC-2-SFT-verified)."""
    msgs = row["messages"] or []
    if [m["role"] for m in msgs] != ["user", "assistant"]:
        return None
    prompt = (msgs[0]["content"] or "").strip()
    parts = split_think(msgs[1]["content"] or "")
    return _sample(prompt, *parts) if prompt and parts else None


def problem_messages(row: dict) -> dict | None:
    """`problem` and a plain user / assistant `messages` pair whose reply keeps its reasoning in
    `reasoning_content` and its answer in `content`, without tools (nvidia/Nemotron-SFT-Math-v3)."""
    msgs = row["messages"] or []
    if row.get("tools") or len(msgs) != 2 or [m["role"] for m in msgs] != ["user", "assistant"]:
        return None
    reply = msgs[1]
    if reply.get("tool_calls") or not (reply.get("content") or "").strip():
        return None
    return _sample((row["problem"] or "").strip(), (reply.get("reasoning_content") or "").strip(),
                   reply["content"].strip())


NEMOTRON_MATH_INSTRUCTION = ("Solve the following math problem. Make sure to put the answer (and only answer) "
                             "inside \\boxed{}.")
NEMOTRON_MATH_FORMATS = [  # first match wins
    re.compile(r"^\s*input:(.*?)output:", re.S),
    re.compile(r"^\s*Problem:(.*?)\nSolution:", re.S),
    re.compile(r"^\s*" + re.escape(NEMOTRON_MATH_INSTRUCTION) + r"(.*?)<think>", re.S),
    re.compile(r"^\s*" + re.escape(NEMOTRON_MATH_INSTRUCTION) + r"\s*(.*?)\n{3,}", re.S),
    re.compile(r"^\s*Question:\s*(?:Math problem:)?(.*?)\n(?:Step-by-Step )?Answer:", re.S),
    re.compile(r"^\s*<Question>(.*?)\n\nFor the question above", re.S),
]


def nemotron_math_prompt(row: dict) -> dict | None:
    """The problem statement of a nvidia/Nemotron-Pretraining-SFT-v1 (Nemotron-SFT-MATH) row, whose `text` holds
    a problem and a solution in one of a few fixed layouts. Only the prompt: the reasoning and answer that go with
    it are our own generations, published with the recipe."""
    for pattern in NEMOTRON_MATH_FORMATS:
        m = pattern.match(row["text"] or "")
        if m and m.group(1).strip():
            return {"prompt": m.group(1).strip()}
    return None


TRANSFORMS = {
    "nemotron_sft_code": (["text"], nemotron_sft_code),
    "kodcode": (["question", "conversations"], kodcode),
    "chat_messages": (["messages"], chat_messages),
    "problem_messages": (["problem", "messages", "tools"], problem_messages),
    "nemotron_math_prompt": (["text"], nemotron_math_prompt),
}


# ------------------------------------------------- copies of a referenced prompt, masked out of published text
MIN_COPY = 40  # characters: shorter overlaps with the prompt (a formula, "find the value of x") stay


def mask_prompt_copies(text: str, prompt: str, min_len: int = MIN_COPY) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Cut every verbatim copy of `prompt` text (at least `min_len` characters) out of `text`, for publishing a
    generation without the prompt it answers. Every character inside such a copy is cut, each stretch of them as
    a run of pieces of the prompt; when joining the text around a cut makes a new copy, a further pass cuts that
    too. Returns the masked text and the cuts as (pass, at, start, length): undoing the passes from the last,
    insert prompt[start:start + length] at position `at` (code points). `unmask_prompt_copies` restores the text
    exactly."""
    cuts = []
    for n in range(100):
        text, once = _mask_once(text, prompt, min_len)
        if not once:
            return text, cuts
        cuts += [(n, at, s, length) for at, s, length in once]
    raise ValueError("copies of the prompt keep reappearing after 100 passes")


def _mask_once(text: str, prompt: str, min_len: int) -> tuple[str, list[tuple[int, int, int]]]:
    """One pass of `mask_prompt_copies`: cuts as (at, start, length)."""
    if len(prompt) < min_len or len(text) < min_len:
        return text, []
    starts = {}
    for s in range(len(prompt) - min_len + 1):
        starts.setdefault(prompt[s:s + min_len], []).append(s)
    occ = []  # (position in text, start in prompt) of every min_len-character copy
    for w, ss in starts.items():
        j = text.find(w)
        while j != -1:
            occ += [(j, s) for s in ss]
            j = text.find(w, j + 1)
    if not occ:
        return text, []
    occ.sort()
    cuts, k, pos = [], 0, 0  # cuts as (position in text, start in prompt, length)
    active = []  # copies that started at or before pos
    while k < len(occ) or active:
        active = [(j, s) for j, s in active if j + min_len > pos]
        if not active:
            if k == len(occ):
                break
            pos = max(pos, occ[k][0])
        while k < len(occ) and occ[k][0] <= pos:
            if occ[k][0] + min_len > pos:
                active.append(occ[k])
            k += 1
        if not active:
            continue
        best_s, best_n = -1, 0  # the longest piece of the prompt starting here
        for j, s in active:
            s2, n = s + (pos - j), j + min_len - pos
            while pos + n < len(text) and s2 + n < len(prompt) and text[pos + n] == prompt[s2 + n]:
                n += 1
            if n > best_n:
                best_s, best_n = s2, n
        cuts.append((pos, best_s, best_n))
        pos += best_n
    masked, out, prev, removed = [], [], 0, 0
    for i, s, n in cuts:
        masked.append(text[prev:i])
        if out and out[-1][0] == i - removed and out[-1][1] + out[-1][2] == s:  # contiguous: one piece
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + n)
        else:
            out.append((i - removed, s, n))
        removed += n
        prev = i + n
    masked.append(text[prev:])
    return "".join(masked), out


def unmask_prompt_copies(masked: str, prompt: str, cuts) -> str:
    """Inverse of `mask_prompt_copies`; `cuts` as (pass, at, start, length)."""
    text = masked
    for n in sorted({c[0] for c in cuts or []}, reverse=True):
        parts, prev = [], 0
        for _, at, s, length in (c for c in cuts if c[0] == n):
            parts += [text[prev:at], prompt[s:s + length]]
            prev = at
        parts.append(text[prev:])
        text = "".join(parts)
    return text
