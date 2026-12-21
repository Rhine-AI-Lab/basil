"""Regenerate the answers of a synthetic SFT source whose answers the recipe does not publish.

`reproduce` prepares a job folder for such a source (`DATA_ROOT/generate/<source>/`): `job.json` (the model, its
pinned revision and the sampling settings Basil-1B's data was made with) and `prompts.parquet` (each prompt,
read from upstream, with its seed). This script answers them with vLLM, one model copy per GPU, and runs in the
model's own environment, not in Basil's (scripts/regenerate_violetto.sh sets it up and runs everything):

    PYTHONPATH=src uv run --project limite-violetto --locked --with pyarrow \\
        python -m basil_train.preprocessing.generate DATA_ROOT/generate/violetto-sft-v1-math --gpus 0,1,2,3

Generation is the one Basil-1B's data went through: the model's chat template, the job's temperature and top_p,
each request seeded with its prompt's seed, and max_tokens = max_model_len minus the prompt length (prompts
leaving fewer than min_answer_tokens are skipped). Only complete generations are kept: finish reason "stop" and
one clean <think>...</think> pair; reasoning = the text inside it, answer = the text after it. Sampling also
depends on the vLLM version, the GPU and the batching, so the answers are new ones, not copies of ours; a prompt
whose generation is cut off or malformed is dropped, as it was in our run.

Each GPU claims chunks of --chunk-size prompts and keeps up to --max-in-flight requests in the engine. A finished
chunk is written as parts/chunk_NNNNNN.parquet (position, reasoning, answer) and then chunk_NNNNNN.json (its
counts), which marks it complete. Rerun the same command to resume: complete chunks are skipped, unfinished ones
are redone. Ctrl-C or SIGTERM stops after the current step; finished chunks are kept.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

COUNT_KEYS = ("prompts", "kept", "truncated", "bad_think_tags", "skipped_prompt_too_long", "output_tokens")


def chunk_paths(job: Path, c: int) -> tuple[Path, Path]:
    base = job / "parts" / f"chunk_{c:06d}"
    return base.with_suffix(".parquet"), base.with_suffix(".json")


def done_chunks(job: Path) -> set[int]:
    return {int(p.stem.split("_")[1]) for p in (job / "parts").glob("chunk_*.json")}


def status(job: Path) -> dict:
    """Counts over the complete chunks, and whether every chunk is complete."""
    spec = json.loads((job / "job.json").read_text())
    n_chunks = -(-spec["num_prompts"] // spec["chunk_size"])
    total = dict.fromkeys(COUNT_KEYS, 0)
    done = done_chunks(job)
    for c in done:
        counts = json.loads(chunk_paths(job, c)[1].read_text())
        for k in COUNT_KEYS:
            total[k] += counts[k]
    return {**total, "chunks": n_chunks, "chunks_done": len(done), "complete": len(done) == n_chunks}


def split_output(text: str) -> tuple[str, str] | None:
    """(reasoning, answer) of a generation, or None unless its think tags are one clean pair. The chat template
    may already open <think>, so the output can start inside the reasoning."""
    if text.count("</think>") != 1 or text.count("<think>") > 1:
        return None
    reasoning, answer = text.split("</think>", 1)
    if "<think>" in reasoning:
        before, reasoning = reasoning.split("<think>", 1)
        if before.strip():
            return None
    elif "<think>" in answer:
        return None
    reasoning, answer = reasoning.strip(), answer.strip()
    return (reasoning, answer) if reasoning and answer else None


def chat_token_ids(tokenizer, prompt: str) -> list[int]:
    """Token ids of the prompt in the model's chat template, generation prompt added."""
    out = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                        tokenize=True)
    if hasattr(out, "keys"):  # transformers >= 5 returns a BatchEncoding
        out = out["input_ids"]
    ids = list(out)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def write_chunk(job: Path, c: int, rows: list[dict], counts: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet, meta = chunk_paths(job, c)
    rows.sort(key=lambda r: r["position"])
    table = pa.table({"position": pa.array([r["position"] for r in rows], pa.int64()),
                      "reasoning": pa.array([r["reasoning"] for r in rows], pa.large_string()),
                      "answer": pa.array([r["answer"] for r in rows], pa.large_string())})
    pq.write_table(table, parquet.with_suffix(".parquet.tmp"), compression="zstd")
    parquet.with_suffix(".parquet.tmp").rename(parquet)
    meta.with_suffix(".json.tmp").write_text(json.dumps(counts) + "\n")
    meta.with_suffix(".json.tmp").rename(meta)  # last: marks the chunk complete


class Stop(Exception):
    pass


def _stop(*_):
    raise Stop


def run_worker(job: Path, args) -> None:
    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = json.loads((job / "job.json").read_text())
    s = spec["sampling"]
    prompts = pq.read_table(job / "prompts.parquet", columns=["position", "prompt", "seed"])
    n, size = prompts.num_rows, spec["chunk_size"]
    llm = LLM(model=spec["model"], revision=spec["revision"], trust_remote_code=True,
              max_model_len=s["max_model_len"], gpu_memory_utilization=args.gpu_memory_utilization)
    tokenizer, engine = llm.get_tokenizer(), llm.llm_engine
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    def claims():
        done = done_chunks(job)
        for c in range(-(-n // size)):
            if c in done:
                continue
            try:
                os.close(os.open(job / "claims" / f"chunk_{c:06d}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            yield c

    queue = claims()
    chunks = {}  # chunk -> {"left": requests not finished, "rows": kept rows, "counts": ...}
    in_flight = {}  # request id -> (chunk, position)
    exhausted = False
    try:
        while True:
            if not exhausted and len(in_flight) < args.max_in_flight:
                c = next(queue, None)
                if c is None:
                    exhausted = True
                else:
                    part = prompts.slice(c * size, size).to_pylist()
                    state = chunks[c] = {"left": 0, "rows": [], "counts": dict.fromkeys(COUNT_KEYS, 0)}
                    for row in part:
                        ids = chat_token_ids(tokenizer, row["prompt"])
                        state["counts"]["prompts"] += 1
                        if len(ids) >= s["max_model_len"] - s["min_answer_tokens"]:
                            state["counts"]["skipped_prompt_too_long"] += 1
                            continue
                        params = SamplingParams(temperature=s["temperature"], top_p=s["top_p"],
                                                max_tokens=s["max_model_len"] - len(ids), seed=int(row["seed"]))
                        rid = f"p{row['position']}"
                        internal = engine.add_request(rid, TokensPrompt(prompt_token_ids=ids), params)
                        in_flight[rid] = (c, row["position"])
                        if internal is not None and not isinstance(internal, str):
                            internal = getattr(internal, "request_id", None)
                        if internal and internal != rid:
                            in_flight[internal] = (c, row["position"])
                        state["left"] += 1
                    if state["left"] == 0:
                        write_chunk(job, c, state["rows"], state["counts"])
                        del chunks[c]
                    continue
            if not in_flight:
                break
            for res in engine.step():
                if not res.finished or res.request_id not in in_flight:
                    continue
                c, pos = in_flight[res.request_id]
                for k in [k for k, v in in_flight.items() if v == (c, pos)]:
                    del in_flight[k]
                state, o = chunks[c], res.outputs[0]
                counts = state["counts"]
                counts["output_tokens"] += len(o.token_ids)
                if o.finish_reason != "stop":
                    counts["truncated"] += 1
                elif (parts := split_output(o.text)) is None:
                    counts["bad_think_tags"] += 1
                else:
                    counts["kept"] += 1
                    state["rows"].append({"position": pos, "reasoning": parts[0], "answer": parts[1]})
                state["left"] -= 1
                if state["left"] == 0:
                    write_chunk(job, c, state["rows"], counts)
                    del chunks[c]
                    print(f"[gpu {gpu}] chunk {c}: {counts['kept']}/{counts['prompts']} kept", flush=True)
    except (Stop, KeyboardInterrupt):
        print(f"[gpu {gpu}] stopping; {len(chunks)} unfinished chunks are redone on the next run", flush=True)


def coordinate(job: Path, args) -> None:
    pid_file = job / "run.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), 0)
            raise SystemExit(f"{job} is already being generated (pid {pid_file.read_text().strip()})")
        except (ProcessLookupError, ValueError):
            pass
    pid_file.write_text(f"{os.getpid()}\n")
    (job / "claims").mkdir(exist_ok=True)
    (job / "parts").mkdir(exist_ok=True)
    (job / "logs").mkdir(exist_ok=True)
    done = done_chunks(job)
    for lock in (job / "claims").glob("chunk_*.lock"):  # left by an interrupted run: redo those chunks
        if int(lock.stem.split("_")[1]) not in done:
            lock.unlink()
    for tmp in (job / "parts").glob("*.tmp"):
        tmp.unlink()
    before = status(job)
    print(f"{job.name}: {before['chunks_done']}/{before['chunks']} chunks done; generating on GPUs {args.gpus}",
          flush=True)
    procs = []
    try:
        for gpu in args.gpus.split(","):
            log = open(job / "logs" / f"gpu{gpu}.log", "a")
            cmd = [sys.executable, "-m", "basil_train.preprocessing.generate", str(job), "--worker",
                   "--max-in-flight", str(args.max_in_flight),
                   "--gpu-memory-utilization", str(args.gpu_memory_utilization)]
            procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True))
        last = time.time()
        while any(p.poll() is None for p in procs):
            time.sleep(5)
            if time.time() - last >= 600:
                st = status(job)
                print(f"  {st['chunks_done']}/{st['chunks']} chunks, {st['kept']:,}/{st['prompts']:,} kept",
                      flush=True)
                last = time.time()
    except KeyboardInterrupt:
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            p.wait()
    finally:
        pid_file.unlink(missing_ok=True)
    st = status(job)
    failed = [p.returncode for p in procs if p.returncode not in (0, None)]
    print(f"{job.name}: {st['chunks_done']}/{st['chunks']} chunks; {st['kept']:,} of {st['prompts']:,} prompts kept "
          f"({st['truncated']:,} cut off, {st['bad_think_tags']:,} malformed, "
          f"{st['skipped_prompt_too_long']:,} prompts too long)", flush=True)
    if failed:
        raise SystemExit(f"a GPU worker failed (exit codes {failed}); see {job / 'logs'}")
    if not st["complete"]:
        raise SystemExit("not complete yet: rerun the same command to resume")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", type=Path, help="job folder made by reproduce (DATA_ROOT/generate/<source>)")
    parser.add_argument("--gpus", default="0", help="comma-separated GPU ids, one model copy per GPU")
    parser.add_argument("--max-in-flight", type=int, default=2048, help="requests kept in the engine per GPU")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--status", action="store_true", help="print the progress and exit")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (args.job / "job.json").exists():
        raise SystemExit(f"{args.job}: no job.json; run reproduce_data.py first to prepare the prompts")
    if args.status:
        print(json.dumps(status(args.job), indent=1))
    elif args.worker:
        run_worker(args.job, args)
    else:
        coordinate(args.job, args)


if __name__ == "__main__":
    main()
