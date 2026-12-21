"""Standalone unified verifiable rewards for Math, Python Code, and STEM Multiple-Choice RLVR.

Dispatches by gold-answer tag:
  - `__MCQ__:<n_choices>:<LETTER>`: Multiple-choice letter parser (after `</think>`).
  - `__CODE_IO__:<json>`: Extracts last Python fenced block after `</think>`, executes against
    `{"inputs": [...], "outputs": [...]}` in an isolated, resource-limited subprocess.
  - `__CODE_FUNC__:<json>`: Extracts last Python fenced block after `</think>`, executes unit
    tests `{"prelude": ..., "test": ..., "call": ...}` in an isolated, resource-limited subprocess.
  - Otherwise (Math): Extracts last `\\boxed{...}` after `</think>` and grades with `math_verify`
    (with an exact rational/numeric fallback if `math_verify` is not installed).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile

THINK_END = "</think>"
LETTERS = "ABCDEFGHIJ"
MCQ_PREFIX = "__MCQ__:"
CODE_IO_PREFIX = "__CODE_IO__:"
CODE_FUNC_PREFIX = "__CODE_FUNC__:"

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ---- answer extraction ------------------------------------------------------------------------------

def final_answer(output: str) -> str:
    """Return text after the last `</think>`, or the full output if absent."""
    at = output.rfind(THINK_END)
    return output[at + len(THINK_END):] if at != -1 else output


def last_boxed(text: str) -> str | None:
    """Return content of the last `\\boxed{...}` / `\\fbox{...}` (supporting nested braces)."""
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
    answer = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", answer)
    return answer.replace("$", "").strip().strip(".").strip()


def _parse_number(text: str | None) -> float | None:
    if text is None:
        return None
    text = strip_text(text).replace(",", "").replace("\\%", "").replace("%", "")
    text = re.sub(r"\\(?:dfrac|frac)\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    found = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", text)
    if not found:
        return None
    val = found[-1]
    try:
        if "/" in val:
            a, b = val.split("/")
            return float(a) / float(b)
        return float(val)
    except (ValueError, ZeroDivisionError):
        return None


def extract_letter(answer: str, n_choices: int) -> str | None:
    """Extract an MCQ choice letter A..J from `\\boxed{...}` or `answer is (X)`."""
    boxed = last_boxed(answer)
    if boxed is not None:
        text = strip_text(boxed).strip("()").strip()
        match = re.match(r"^([A-J])\b", text)
        if match and match.group(1) in LETTERS[:n_choices]:
            return match.group(1)
    match = re.findall(r"answer is \(?([A-J])\)?", answer, flags=re.IGNORECASE)
    if match:
        cand = match[-1].upper()
        if cand in LETTERS[:n_choices]:
            return cand
    return None


def extract_python_code(text: str) -> str | None:
    """Return the last non-empty fenced Python code block."""
    blocks = _CODE_BLOCK_RE.findall(text)
    for b in reversed(blocks):
        s = b.strip()
        if s:
            return s
    return None


# ---- math verification ------------------------------------------------------------------------------

def verify_math(gold: str, answer: str) -> bool:
    boxed = last_boxed(answer)
    if boxed is None:
        return False
    try:
        from math_verify import parse, verify

        return bool(verify(parse("$" + gold + "$"), parse("$" + boxed + "$")))
    except ImportError:
        g_num, p_num = _parse_number(gold), _parse_number(boxed)
        if g_num is not None and p_num is not None:
            return abs(g_num - p_num) < 1e-6
        return strip_text(gold) == strip_text(boxed)
    except Exception:
        return False


def math_reward(text: str, gold: str, think: bool = True) -> dict[str, float]:
    closed = (THINK_END in text) if think else True
    answer = final_answer(text) if closed else ""
    boxed = last_boxed(answer) is not None
    correct = closed and boxed and verify_math(str(gold), answer)
    return {"reward": float(correct), "boxed": float(boxed), "closed": float(closed)}


# ---- sandboxed code execution -----------------------------------------------------------------------

def _norm_output(s: str) -> str:
    lines = [line.rstrip() for line in s.replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines).strip()


def _preexec_limits() -> None:
    os.setsid()
    for limit, val in (
        (resource.RLIMIT_AS, 1024 * 1024 * 1024),
        (resource.RLIMIT_CPU, 4),
        (resource.RLIMIT_FSIZE, 10 * 1024 * 1024),
    ):
        try:
            resource.setrlimit(limit, (val, val))
        except Exception:
            pass


def _run_subprocess(cmd: list[str], stdin_data: str | None, timeout: float, cwd: str) -> tuple[int, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        cwd=cwd,
        env=env,
        preexec_fn=_preexec_limits,
    )
    try:
        out, _ = proc.communicate(input=stdin_data, timeout=timeout)
        return proc.returncode, out or ""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        try:
            proc.communicate(timeout=0.5)
        except Exception:
            pass
        return -1, ""
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        return -1, ""


def verify_code_io(code: str, spec: dict, timeout: float = 2.0) -> bool:
    inputs = spec.get("inputs") or []
    outputs = spec.get("outputs") or []
    if not inputs or len(inputs) != len(outputs):
        return False
    with tempfile.TemporaryDirectory(prefix="basil_code_") as tmp:
        script_path = os.path.join(tmp, "sol.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
        for inp, exp in zip(inputs, outputs):
            rc, out = _run_subprocess([sys.executable, "-I", script_path], str(inp), timeout=timeout, cwd=tmp)
            if rc != 0 or _norm_output(out) != _norm_output(str(exp)):
                return False
    return True


def verify_code_func(code: str, spec: dict, timeout: float = 3.0) -> bool:
    prelude = spec.get("prelude", "")
    test_code = spec.get("test", "")
    call_line = spec.get("call", "")
    if not test_code:
        return False
    full = f"{prelude}\n\n{code}\n\n{test_code}\n\n{call_line}\n"
    with tempfile.TemporaryDirectory(prefix="basil_func_") as tmp:
        script_path = os.path.join(tmp, "sol.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(full)
        rc, _ = _run_subprocess([sys.executable, "-I", script_path], None, timeout=timeout, cwd=tmp)
        return rc == 0


# ---- unified dispatcher & parallel pool -------------------------------------------------------------

def unified_reward(text: str, gold: str, think: bool = True) -> dict[str, float]:
    """Grade one rollout across Math, Code IO, Code Unit-Test, or STEM MCQ."""
    g = str(gold)
    if g.startswith(MCQ_PREFIX):
        n_str, letter = g[len(MCQ_PREFIX):].split(":", 1)
        n_choices = int(n_str)
        gold_letter = letter.strip().upper()
        closed = (THINK_END in text) if think else True
        pred = extract_letter(final_answer(text), n_choices) if closed else None
        has_ans = pred is not None
        ok = bool(closed and has_ans and pred == gold_letter)
        return {"reward": float(ok), "boxed": float(has_ans), "closed": float(closed)}

    if g.startswith(CODE_IO_PREFIX) or g.startswith(CODE_FUNC_PREFIX):
        closed = (THINK_END in text) if think else True
        answer = final_answer(text) if closed else ""
        code = extract_python_code(answer) if closed else None
        has_code = code is not None
        ok = False
        if closed and has_code:
            try:
                if g.startswith(CODE_IO_PREFIX):
                    ok = verify_code_io(code, json.loads(g[len(CODE_IO_PREFIX):]))
                else:
                    ok = verify_code_func(code, json.loads(g[len(CODE_FUNC_PREFIX):]))
            except Exception:
                ok = False
        return {"reward": float(ok), "boxed": float(has_code), "closed": float(closed)}

    return math_reward(text, g, think=think)


_POOL: cf.ProcessPoolExecutor | None = None


def _grade_one(args: tuple[str, str, bool]) -> dict[str, float]:
    return unified_reward(*args)


def reward_batch(texts: list[str], golds: list[str], think: bool = True, workers: int = 0) -> list[dict[str, float]]:
    """Grade a batch of rollouts, optionally using a persistent spawned ProcessPoolExecutor."""
    global _POOL
    jobs = [(t, str(g), think) for t, g in zip(texts, golds)]
    if workers <= 1 or len(jobs) < 2 * workers:
        return [_grade_one(j) for j in jobs]
    if _POOL is None:
        _POOL = cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    return list(_POOL.map(_grade_one, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
