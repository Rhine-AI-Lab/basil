#!/usr/bin/env python3
"""Reproducible Hugging Face data builder for all Basil-1B post-training and decay stages.

Rebuilds every training dataset used in `basil-rl` strictly from Hugging Face (zero local paths):
  - Public datasets from their upstream HF repositories
  - Non-HF synthetic / self-distilled traces from `Rhine-AI/basil-1b-post-training-traces` (private)

Stages (`--stages`, comma-separated or `all`):
  - `stage1`         -> `stage1_gsm8k_rl.jsonl`            (GSM8K train Clipped GDSD RL)
  - `stage2`         -> `stage2_dual_mode_sft.jsonl`       (Sigma-8B dual-mode traces + OpenMathInstruct-2 direct math)
  - `stage3_math`    -> `stage3a_math_rl.jsonl`            (NuminaMath + Hendrycks MATH train + GSM8K + DAPO-Math)
  - `stage3_code`    -> `stage3b_code_rl.jsonl`            (KodCode + guru-RL PrimeIntellect code, unit-test graded)
  - `stage3_code_s2` -> `stage3b_code_acecode_rl.jsonl`    (AceCode-87K Stage-2 code RL)
  - `stage3_stem`    -> `stage3c_stem_rl.jsonl`            (MMLU aux + SciQ + ARC-Challenge train MCQ)
  - `tsd`            -> `stage5_tsd_prompts.jsonl`         (Balanced 1/3 Math + 1/3 Code + 1/3 STEM TSD prompt pool)
  - `decay`          -> `decay_nonhf_traces.jsonl` + `decay_manifest.json` (self-distilled + Qwen decay traces & plans)

License compliance:
  Pass `--commercial-only` to automatically drop all rows whose upstream prompt dataset carries
  a non-commercial license (`CC BY-NC`, e.g., KodCode and SciQ).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterable

from datasets import load_dataset

DEFAULT_TRACES_REPO = "Rhine-AI/basil-1b-post-training-traces"
LETTERS = "ABCDEFGHIJ"
_PLACEHOLDER_RE = re.compile(r"<<PROMPT:(\d+):(\d+)>>")

_UPSTREAM_PROMPT_COL: dict[str, str] = {
    "openai/gsm8k": "question",
    "AI-MO/NuminaMath-CoT": "problem",
    "open-r1/DAPO-Math-17k-Processed": "prompt",
    "microsoft/orca-math-word-problems-200k": "question",
    "EleutherAI/hendrycks_math": "problem",
    "nvidia/OpenMathInstruct-2": "problem",
    "allenai/sciq": "question",
    "allenai/ai2_arc": "question",
    "cais/mmlu": "__mmlu__",
    "KodCode/KodCode-V1-SFT-R1": "question",
    "KodCode/KodCode-V1": "question",
    "OpenCoder-LLM/opc-sft-stage2": "instruction",
}


def unmask_prompt_spans(masked: str, upstream_prompt: str) -> str:
    """Reconstruct verbatim prompt spans masked as `<<PROMPT:start:end>>`."""
    if not masked or "<<PROMPT:" not in masked:
        return masked
    return _PLACEHOLDER_RE.sub(lambda m: upstream_prompt[int(m.group(1)) : int(m.group(2))], masked)


class _UpstreamPromptResolver:
    """Lazy cache resolving `(upstream_repo, upstream_config, upstream_split, upstream_row_idx)`."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, str], object] = {}

    def get(self, repo: str, config: str, split: str, row_idx: int) -> str:
        key = (repo, config or "", split or "train")
        if key not in self._cache:
            ds = load_dataset(repo, config or None, split=split or "train")
            self._cache[key] = ds
        row = self._cache[key][int(row_idx)]
        col = _UPSTREAM_PROMPT_COL.get(repo, "prompt")
        if col == "__mmlu__":
            inner = row.get("train", row) if isinstance(row, dict) else row
            return str(inner.get("question", "")) if isinstance(inner, dict) else ""
        return str(row.get(col, ""))


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _ngrams(text: str, n: int = 10) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9_]+", (text or "").lower())
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _is_nc_license(lic: str | None) -> bool:
    s = (lic or "").lower()
    return "by-nc" in s or "noncommercial" in s or "-nc" in s


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}-{hashlib.blake2b(text.encode('utf-8'), digest_size=6).hexdigest()}"


def _extract_last_boxed(text: str) -> str | None:
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text or "")]
    if not starts:
        return None
    start, depth = starts[-1], 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[prepare_data] Wrote {len(rows):,} rows -> {path}", flush=True)


def _load_eval_blocklist(domains: set[str]) -> tuple[set[str], set[tuple[str, ...]]]:
    """Load exact normalized prompts and 10-grams from public eval benchmarks for decontamination."""
    exact: set[str] = set()
    grams: set[tuple[str, ...]] = set()
    if "math" in domains:
        for ds_name, cfg, split, col in [
            ("openai/gsm8k", "main", "test", "question"),
            ("HuggingFaceH4/MATH-500", None, "test", "problem"),
        ]:
            ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            for row in ds:
                t = str(row.get(col, ""))
                exact.add(_norm(t))
                grams |= _ngrams(t, 10)
    if "code" in domains:
        for ds_name, cfg, split, col in [
            ("openai/openai_humaneval", None, "test", "prompt"),
            ("google-research-datasets/mbpp", "full", "test", "text"),
        ]:
            ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            for row in ds:
                t = str(row.get(col, ""))
                exact.add(_norm(t))
                grams |= _ngrams(t, 10)
    return exact, grams


def _is_contaminated(text: str, exact: set[str], grams: set[tuple[str, ...]]) -> bool:
    nt = _norm(text)
    if not nt or nt in exact:
        return True
    if grams and (_ngrams(nt, 10) & grams):
        return True
    return False


def _format_mcq_prompt(question: str, choices: list[str]) -> str:
    lines = [question.strip(), ""]
    for i, ch in enumerate(choices[: len(LETTERS)]):
        lines.append(f"{LETTERS[i]}. {str(ch).strip()}")
    lines.append("\nSelect the best answer and put the final letter inside \\boxed{}.")
    return "\n".join(lines)


def build_stage1(out_dir: Path, limit: int, seed: int) -> Path:
    """Stage 1: Foundational GSM8K train RL pool (decontaminated against GSM8K/MATH-500 test)."""
    exact, grams = _load_eval_blocklist({"math"})
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows: list[dict] = []
    seen: set[str] = set()
    for row in ds:
        q = str(row["question"]).strip()
        ans = str(row["answer"]).split("####")[-1].strip()
        nq = _norm(q)
        if not ans or nq in seen or _is_contaminated(q, exact, grams):
            continue
        seen.add(nq)
        rows.append({"id": _stable_id("gsm8k", q), "problem": q, "answer": ans, "domain": "math", "source": "gsm8k_train"})
        if limit > 0 and len(rows) >= limit:
            break
    random.Random(seed).shuffle(rows)
    out = out_dir / "stage1_gsm8k_rl.jsonl"
    _write_jsonl(out, rows)
    return out


def build_stage2(
    out_dir: Path,
    traces_repo: str,
    commercial_only: bool,
    limit: int,
    seed: int,
) -> Path:
    """Stage 2: Dual-Mode SFT (`think=True` + `think=False`) from private Sigma traces + public OpenMathInstruct-2."""
    rng = random.Random(seed)
    exact_m, grams_m = _load_eval_blocklist({"math"})

    ds_sigma = load_dataset(traces_repo, "stage2_sigma_traces", split="train")
    rows: list[dict] = []
    resolver = _UpstreamPromptResolver()
    skipped_nc = 0
    for r in ds_sigma:
        if commercial_only and _is_nc_license(r.get("upstream_prompt_license")):
            skipped_nc += 1
            continue
        if "upstream_repo" in r and r["upstream_repo"]:
            prob = resolver.get(
                str(r["upstream_repo"]),
                str(r.get("upstream_config", "")),
                str(r.get("upstream_split", "train")),
                int(r["upstream_row_idx"]),
            ).strip()
        else:
            prob = str(r.get("problem", "")).strip()
        t_think = unmask_prompt_spans(str(r.get("text_think", "")), prob).strip()
        t_dir = unmask_prompt_spans(str(r.get("text_direct", "")), prob).strip()
        dom = str(r.get("domain", "math"))
        src = str(r.get("source", "sigma"))
        if prob and t_think and "</think>" in t_think:
            rows.append({"problem": prob, "text": t_think, "think": True, "domain": dom, "source": src})
        if prob and t_dir:
            rows.append({"problem": prob, "text": t_dir, "think": False, "domain": dom, "source": src})
        if limit > 0 and len(rows) >= limit:
            break

    # Supplement with direct no-think math from public nvidia/OpenMathInstruct-2 (CC-BY-4.0)
    target_omi = min(8000, limit // 4 if limit > 0 else 8000)
    if target_omi > 0:
        omi_stream = load_dataset("nvidia/OpenMathInstruct-2", split="train_1M", streaming=True)
        omi_added = 0
        for row in omi_stream:
            prob = str(row.get("problem", "")).strip()
            sol = str(row.get("generated_solution", "")).strip()
            ans = str(row.get("expected_answer", "")).strip()
            if not prob or not sol or not ans or len(sol) > 2500:
                continue
            if _is_contaminated(prob, exact_m, grams_m):
                continue
            if "\\boxed{" not in sol:
                sol = f"{sol}\n\n\\boxed{{{ans}}}"
            rows.append({"problem": prob, "text": sol, "think": False, "domain": "math", "source": "openmathinstruct2_direct"})
            omi_added += 1
            if omi_added >= target_omi:
                break

    if skipped_nc:
        print(f"[prepare_data:stage2] --commercial-only dropped {skipped_nc:,} CC-BY-NC rows", flush=True)
    rng.shuffle(rows)
    out = out_dir / "stage2_dual_mode_sft.jsonl"
    _write_jsonl(out, rows)
    return out


def build_stage3_math(out_dir: Path, limit: int, seed: int) -> Path:
    """Stage 3a: Math RL expert pool (~15.1k problems: NuminaMath + MATH train + GSM8K + DAPO-Math)."""
    rng = random.Random(seed)
    exact, grams = _load_eval_blocklist({"math"})
    rows: list[dict] = []
    seen: set[str] = set()

    def add_row(prob: str, ans: str, src: str) -> bool:
        np = _norm(prob)
        if not prob or not ans or np in seen or _is_contaminated(prob, exact, grams):
            return False
        seen.add(np)
        rows.append({"id": _stable_id(src, prob), "problem": prob.strip(), "answer": ans.strip(), "domain": "math", "source": src})
        return True

    # 1. GSM8K train (~3,029 sample)
    gsm_cap = min(3029, limit // 4 if limit > 0 else 3029)
    gsm_ds = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm_ds)
    n_gsm = 0
    for r in gsm_ds:
        if add_row(str(r["question"]), str(r["answer"]).split("####")[-1], "gsm8k_tr"):
            n_gsm += 1
            if n_gsm >= gsm_cap:
                break

    # 2. Hendrycks MATH train (~3,449)
    math_cap = min(3449, limit // 4 if limit > 0 else 3449)
    try:
        m_ds = list(load_dataset("EleutherAI/hendrycks_math", "algebra", split="train"))
        for sub in ["counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]:
            m_ds.extend(load_dataset("EleutherAI/hendrycks_math", sub, split="train"))
    except Exception:
        m_ds = list(load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train"))
    rng.shuffle(m_ds)
    n_math = 0
    for r in m_ds:
        ans = _extract_last_boxed(str(r.get("solution", "")))
        if ans and add_row(str(r.get("problem", "")), ans, "hendrycks_math_train"):
            n_math += 1
            if n_math >= math_cap:
                break

    # 3. DAPO-Math-17k (~453)
    dapo_cap = min(453, max(1, limit // 8) if limit > 0 else 453)
    dapo_stream = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train", streaming=True)
    n_dapo = 0
    for r in dapo_stream:
        prompt_list = r.get("prompt") or []
        prob = prompt_list[0]["content"] if isinstance(prompt_list, list) and prompt_list else str(r.get("problem", ""))
        rm = r.get("reward_model") or {}
        ans = str(rm.get("ground_truth", r.get("answer", "")))
        if add_row(prob, ans, "dapo"):
            n_dapo += 1
            if n_dapo >= dapo_cap:
                break

    # 4. NuminaMath-CoT (~8,175)
    numina_cap = max(1, (limit - len(rows)) if limit > 0 else 8175)
    num_stream = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    n_num = 0
    for r in num_stream:
        ans = _extract_last_boxed(str(r.get("solution", "")))
        if ans and add_row(str(r.get("problem", "")), ans, "numina"):
            n_num += 1
            if n_num >= numina_cap:
                break

    rng.shuffle(rows)
    out = out_dir / "stage3a_math_rl.jsonl"
    _write_jsonl(out, rows)
    return out


def build_stage3_code(out_dir: Path, commercial_only: bool, limit: int, seed: int) -> Path:
    """Stage 3b-1: Code RL Stage 1 pool (KodCode-V1-SFT-4o + LLM360/guru-RL-92k PrimeIntellect)."""
    rng = random.Random(seed)
    exact, grams = _load_eval_blocklist({"code"})
    rows: list[dict] = []
    seen: set[str] = set()

    # 1. LLM360/guru-RL-92k PrimeIntellect verifiable coding (MIT)
    pi_cap = min(2500, limit // 2 if limit > 0 else 2500)
    pi_stream = load_dataset(
        "LLM360/guru-RL-92k",
        data_files="train/codegen__primeintellect_7.5k.parquet",
        split="train",
        streaming=True,
    )
    n_pi = 0
    for r in pi_stream:
        prompt_list = r.get("prompt") or []
        prob = prompt_list[0]["content"] if isinstance(prompt_list, list) and prompt_list else ""
        if not prob or len(prob) > 2400 or _is_contaminated(prob, exact, grams):
            continue
        rm = r.get("reward_model") or {}
        gt = rm.get("ground_truth")
        if isinstance(gt, str):
            try:
                gt = json.loads(gt)
            except Exception:
                continue
        if not isinstance(gt, dict) or not gt.get("inputs") or not gt.get("outputs"):
            continue
        np = _norm(prob)
        if np in seen:
            continue
        seen.add(np)
        payload = json.dumps({"inputs": gt["inputs"][:8], "outputs": gt["outputs"][:8]})
        rows.append({
            "id": _stable_id("code_pi", prob),
            "problem": prob.strip(),
            "answer": f"__CODE_IO__:{payload}",
            "domain": "code",
            "source": "code_pi",
        })
        n_pi += 1
        if n_pi >= pi_cap:
            break

    # 2. KodCode/KodCode-V1-SFT-4o (CC-BY-NC-4.0 — skipped under --commercial-only)
    if not commercial_only:
        kc_cap = max(0, (limit - len(rows)) if limit > 0 else 5400)
        if kc_cap > 0:
            kc_stream = load_dataset("KodCode/KodCode-V1-SFT-4o", split="train", streaming=True)
            n_kc = 0
            kc_call = "for _k, _fn in list(globals().items()):\n    if _k.startswith('test_') and callable(_fn): _fn()"
            for r in kc_stream:
                prob = str(r.get("question", "")).strip()
                raw_test = str(r.get("test_code", r.get("test", ""))).strip()
                if not prob or not raw_test or "pytest" in raw_test or len(prob) > 2400 or _is_contaminated(prob, exact, grams):
                    continue
                cleaned_lines = [ln for ln in raw_test.splitlines() if not re.match(r"^\s*(?:from\s+solution\s+import|import\s+solution)\b", ln)]
                test_code = "\n".join(cleaned_lines).strip()
                np = _norm(prob)
                if not test_code or np in seen:
                    continue
                seen.add(np)
                payload = json.dumps({"prelude": "", "test": test_code, "call": kc_call})
                rows.append({
                    "id": _stable_id("kodcode", prob),
                    "problem": prob,
                    "answer": f"__CODE_FUNC__:{payload}",
                    "domain": "code",
                    "source": f"kodcode_{r.get('subset', 'sft4o')}",
                })
                n_kc += 1
                if n_kc >= kc_cap:
                    break
    else:
        print("[prepare_data:stage3_code] --commercial-only skipped KodCode (CC-BY-NC-4.0)", flush=True)

    rng.shuffle(rows)
    out = out_dir / "stage3b_code_rl.jsonl"
    _write_jsonl(out, rows)
    return out


def build_stage3_code_s2(out_dir: Path, limit: int, seed: int) -> Path:
    """Stage 3b-2: Code RL Stage 2 pool from TIGER-Lab/AceCode-87K (Apache-2.0)."""
    rng = random.Random(seed)
    exact, grams = _load_eval_blocklist({"code"})
    cap = limit if limit > 0 else 6197
    ds_stream = load_dataset("TIGER-Lab/AceCode-87K", split="train", streaming=True)
    rows: list[dict] = []
    seen: set[str] = set()
    for r in ds_stream:
        prob = str(r.get("question", "")).strip()
        tests = r.get("test_cases") or []
        if not prob or not tests or len(prob) > 2400 or _is_contaminated(prob, exact, grams):
            continue
        np = _norm(prob)
        if np in seen:
            continue
        seen.add(np)
        test_block = "\n".join(str(t) for t in tests[:10])
        payload = json.dumps({"prelude": "", "test": test_block, "call": ""})
        rows.append({
            "id": _stable_id("acecode", prob),
            "problem": prob,
            "answer": f"__CODE_FUNC__:{payload}",
            "domain": "code",
            "source": str(r.get("source", "acecode")),
        })
        if len(rows) >= cap:
            break
    rng.shuffle(rows)
    out = out_dir / "stage3b_code_acecode_rl.jsonl"
    _write_jsonl(out, rows)
    return out


def build_stage3_stem(out_dir: Path, commercial_only: bool, limit: int, seed: int) -> Path:
    """Stage 3c: STEM MCQ RL pool (MMLU aux train + ARC-Challenge train + SciQ train)."""
    rng = random.Random(seed)
    rows: list[dict] = []

    # 1. ARC-Challenge train (CC-BY-SA-4.0, ~1,100)
    arc_cap = min(1100, max(1, limit // 3) if limit > 0 else 1100)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    n_arc = 0
    for r in arc_ds:
        labels = list(r["choices"]["label"])
        texts = list(r["choices"]["text"])
        key = str(r["answerKey"]).strip()
        if key not in labels or len(texts) < 2 or len(texts) > 10:
            continue
        idx = labels.index(key)
        prob = _format_mcq_prompt(str(r["question"]), texts)
        rows.append({
            "id": _stable_id("arc_c", prob),
            "problem": prob,
            "answer": f"__MCQ__:{len(texts)}:{LETTERS[idx]}",
            "domain": "stem_mcq",
            "source": "arc_c",
        })
        n_arc += 1
        if n_arc >= arc_cap:
            break

    # 2. SciQ train (CC-BY-NC-3.0 — skipped under --commercial-only, ~3,000)
    if not commercial_only:
        sciq_cap = min(3000, max(1, limit // 3) if limit > 0 else 3000)
        sciq_ds = list(load_dataset("allenai/sciq", split="train"))
        rng.shuffle(sciq_ds)
        for r in sciq_ds[:sciq_cap]:
            opts = [str(r["correct_answer"]), str(r["distractor1"]), str(r["distractor2"]), str(r["distractor3"])]
            order = list(range(4))
            rng.shuffle(order)
            shuffled = [opts[i] for i in order]
            gold_idx = order.index(0)
            prob = _format_mcq_prompt(str(r["question"]), shuffled)
            rows.append({
                "id": _stable_id("sciq", prob),
                "problem": prob,
                "answer": f"__MCQ__:4:{LETTERS[gold_idx]}",
                "domain": "stem_mcq",
                "source": "sciq",
            })
    else:
        print("[prepare_data:stage3_stem] --commercial-only skipped SciQ (CC-BY-NC-3.0)", flush=True)

    # 3. MMLU auxiliary_train (MIT, up to 8,000)
    mmlu_cap = max(0, (limit - len(rows)) if limit > 0 else 8000)
    if mmlu_cap > 0:
        mmlu_stream = load_dataset("cais/mmlu", "auxiliary_train", split="train", streaming=True)
        n_m = 0
        for r in mmlu_stream:
            # Handle nested `train` dict in some HF revisions of cais/mmlu auxiliary_train
            rec = r["train"] if isinstance(r.get("train"), dict) else r
            q = str(rec.get("question", "")).strip()
            choices = list(rec.get("choices") or [])
            ans_idx = rec.get("answer")
            if not q or len(choices) < 2 or ans_idx is None or not (0 <= int(ans_idx) < len(choices)):
                continue
            prob = _format_mcq_prompt(q, choices)
            rows.append({
                "id": _stable_id("mmlu_aux", prob),
                "problem": prob,
                "answer": f"__MCQ__:{len(choices)}:{LETTERS[int(ans_idx)]}",
                "domain": "stem_mcq",
                "source": "mmlu_aux",
            })
            n_m += 1
            if n_m >= mmlu_cap:
                break

    rng.shuffle(rows)
    out = out_dir / "stage3c_stem_rl.jsonl"
    _write_jsonl(out, rows)
    return out


def build_tsd(out_dir: Path, limit: int, seed: int) -> Path:
    """Stage 5: Balanced 1/3 Math + 1/3 Code + 1/3 STEM prompt pool for TSD."""
    rng = random.Random(seed)
    pools = []
    for fn in ["stage3a_math_rl.jsonl", "stage3b_code_rl.jsonl", "stage3c_stem_rl.jsonl"]:
        p = out_dir / fn
        if p.exists():
            data = [json.loads(l) for l in p.open("r", encoding="utf-8") if l.strip()]
            rng.shuffle(data)
            pools.append(data)
    if not pools:
        raise RuntimeError("Run stage3_math / stage3_code / stage3_stem before `tsd` (or pass --stages all).")
    per_dom = min(min(len(x) for x in pools), (limit // len(pools)) if limit > 0 else 4000)
    rows: list[dict] = []
    for x in pools:
        rows.extend(x[:per_dom])
    rng.shuffle(rows)
    out = out_dir / "stage5_tsd_prompts.jsonl"
    _write_jsonl(out, rows)
    return out


def build_decay(out_dir: Path, traces_repo: str, commercial_only: bool, limit: int) -> Path:
    """Export the non-HF decay traces (`decay_self_and_qwen_traces`) and manifest for `cm2` + `stem` decay."""
    ds_traces = load_dataset(traces_repo, "decay_self_and_qwen_traces", split="train")
    resolver = _UpstreamPromptResolver()
    rows: list[dict] = []
    skipped_nc = 0
    for r in ds_traces:
        if commercial_only and _is_nc_license(r.get("upstream_prompt_license")):
            skipped_nc += 1
            continue
        rec = dict(r)
        if "upstream_repo" in rec and rec["upstream_repo"]:
            prompt = resolver.get(
                str(rec["upstream_repo"]),
                str(rec.get("upstream_config", "")),
                str(rec.get("upstream_split", "train")),
                int(rec["upstream_row_idx"]),
            )
            rec["prompt"] = prompt
            rec["reasoning"] = unmask_prompt_spans(str(rec.get("reasoning", "")), prompt)
            rec["answer"] = unmask_prompt_spans(str(rec.get("answer", "")), prompt)
        rows.append(rec)
        if limit > 0 and len(rows) >= limit:
            break
    if skipped_nc:
        print(f"[prepare_data:decay] --commercial-only dropped {skipped_nc:,} CC-BY-NC rows", flush=True)
    out = out_dir / "decay_self_and_qwen_traces.jsonl"
    _write_jsonl(out, rows)

    manifest = {
        "traces_repo": traces_repo,
        "commercial_only": commercial_only,
        "non_hf_configs": {
            "decay_self_and_qwen_traces": {"rows_exported": len(rows), "file": str(out.name)},
            "decay_qwen_code_plans": {
                "hf_config": "decay_qwen_code_plans",
                "total_rows": 842239,
                "join_key": "id",
                "upstream_sources": {
                    "kodcode": "KodCode/KodCode-V1-SFT-4o (CC-BY-NC-4.0)",
                    "oci": "nvidia/OpenCodeInstruct (CC-BY-4.0)",
                    "opc": "OpenCoder-LLM/opc-sft-stage2 (MIT)",
                },
            },
        },
        "public_hf_decay_sources": {
            "science_v2": "nvidia/Nemotron-SFT-Science-v2 (3.422B tokens)",
            "short_math": ["nvidia/OpenMathInstruct-2", "AI-MO/NuminaMath-CoT"],
            "short_code": ["nvidia/OpenCodeInstruct", "KodCode/KodCode-V1-SFT-4o", "OpenCoder-LLM/opc-sft-stage2"],
            "algorithmic_python": "OpenCoder-LLM/opc-annealing-corpus",
        },
    }
    mp = out_dir / "decay_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_data] Wrote decay manifest -> {mp}", flush=True)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Rebuild Basil-1B decay & post-training datasets from Hugging Face.")
    ap.add_argument(
        "--stages",
        default="stage1,stage2,stage3_math,stage3_code,stage3_code_s2,stage3_stem,tsd",
        help="Comma-separated stages or `all` (includes `decay`).",
    )
    ap.add_argument("--out-dir", default="data", help="Output directory for rebuilt JSONL files.")
    ap.add_argument("--traces-repo", default=DEFAULT_TRACES_REPO, help="HF dataset repo hosting non-HF traces.")
    ap.add_argument(
        "--commercial-only",
        action="store_true",
        help="Drop all rows whose upstream prompt dataset carries a CC-BY-NC license (KodCode, SciQ).",
    )
    ap.add_argument("--limit", type=int, default=0, help="Optional per-stage row cap for quick smoke tests (0 = full).")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stages.strip().lower() == "all":
        stages = ["stage1", "stage2", "stage3_math", "stage3_code", "stage3_code_s2", "stage3_stem", "tsd", "decay"]
    else:
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    for st in stages:
        if st == "stage1":
            build_stage1(out_dir, args.limit, args.seed)
        elif st == "stage2":
            build_stage2(out_dir, args.traces_repo, args.commercial_only, args.limit, args.seed)
        elif st == "stage3_math":
            build_stage3_math(out_dir, args.limit, args.seed)
        elif st == "stage3_code":
            build_stage3_code(out_dir, args.commercial_only, args.limit, args.seed)
        elif st == "stage3_code_s2":
            build_stage3_code_s2(out_dir, args.limit, args.seed)
        elif st == "stage3_stem":
            build_stage3_stem(out_dir, args.commercial_only, args.limit, args.seed)
        elif st == "tsd":
            build_tsd(out_dir, args.limit, args.seed)
        elif st == "decay":
            build_decay(out_dir, args.traces_repo, args.commercial_only, args.limit)
        else:
            raise ValueError(f"Unknown stage: {st!r}")


if __name__ == "__main__":
    main()
