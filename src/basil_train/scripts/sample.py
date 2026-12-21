"""Decode from a trained checkpoint: a few prompts to the terminal, or a prompt
file to a file of generations.

    uv run python src/basil_train/scripts/sample.py outputs/<run> [--checkpoint DIR] [--step last] \
        "What is 2 + 3?" ["another prompt" ...]

    uv run python src/basil_train/scripts/sample.py outputs/<run> --prompts-file prompts/ \
        --output generations.parquet [--max-new-tokens 3072] [--no-think] \
        [--think-budget 2048] [--dry-multiplier 0.8] [--num-samples 4 --temperature 0.6] \
        [--gpus 0,1,2,3]

The defaults are the evals' (src/basil_train/configs/eval/final.toml): EMA weights, 4 loops,
the confidence decoder (top-1, one position per pass, greedy), 8,192 new
tokens, think mode, 48 engine slots.

`outputs/<run>` is the run's dump folder: its `config.json` restates what the
checkpoint does not record (block size, masks, loop settings, alignment, the
tokenizer). `--checkpoint` defaults to the run's `checkpoint.folder`.

Input (`--prompts-file`): `.txt` (one prompt per line), `.jsonl`, `.parquet`,
or a folder of `.parquet` files (read in name order). JSONL and parquet rows
need a `prompt`; every other column is carried to the output unchanged. The
row's `uuid` names it (when null or repeated: `<source_file>#<source_row>`,
else `id`, else its index); with `--num-samples K > 1`
each prompt is decoded K times and its copies are named `<uuid>-0 ..
<uuid>-<K-1>` (the original goes to `source_uuid`), so `uuid` stays unique.

Output (`--output`, `.parquet` or `.jsonl`): the input columns plus

    student_response   the raw text after `<|im_start|>assistant\\n`, special
                       tokens kept: the no-think pre-fill or the generated
                       `<think>`, `</think>`, and the final `<|im_end|>` when the
                       model produced it (absent when it hit the budget); never
                       cleaned or trimmed
    answer             the text after `</think>`, without `<|im_end|>`; None if
                       the think block never closed
    stopped            the model emitted `<|im_end|>`
    hit_limit          it ran to --max-new-tokens instead
    generated_tokens, prompt_tokens, prompt_truncated (the prompt was cut from
    the left to fit the context), think_forced_close, sample_index, mode, and
    generation_settings (JSON: checkpoint, weights, loops, decoder, ...)

This is the `generations.parquet` that `synth/repair_trajectories.py` (data
repo) reads: `uuid`, `prompt`, `student_response`, plus the carried columns.

Prompts decode on the continuous-batching engine (`duo.engine.DecodeEngine`,
`--batch-size` slots) in chunks of `--chunk-size`, each appended to
`<output>.part*.jsonl` as it finishes; a rerun with the same arguments skips
what is there. With `--output`, the rows are sharded over every idle GPU (no
memory in use; or the `--gpus` list), one process per GPU taking every N-th row,
and merged in input order. Without `--output` (printing), one idle GPU is used.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

from basil_train.duo.inference import DuoInference, load_model, load_run_config, load_tokenizer
from basil_train.evaluation.output import finalize
from basil_train.titan.components.checkpoint import resolve_checkpoint_folder

THINK_END = "</think>"
STOP = "<|im_end|>"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("prompts", nargs="*")
    p.add_argument("--prompts-file",
                   help=".txt (one per line), .jsonl, .parquet, or a folder of .parquet")
    p.add_argument("--output", help="write the generations here (.parquet or .jsonl)")
    p.add_argument("--num-samples", type=int, default=1, help="generations per prompt")
    p.add_argument("--checkpoint")
    p.add_argument("--step", default="last")
    p.add_argument("--weights", choices=["raw", "ema"], default="ema")
    p.add_argument("--loops", type=int, default=4, help="loop count S at every forward")
    p.add_argument("--decoder", choices=["ancestral", "confidence"], default="confidence")
    p.add_argument("--max-new-tokens", type=int, default=8192)
    p.add_argument("--steps-per-block", type=int, default=32)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--commit-k", type=int, default=1)
    p.add_argument("--score", choices=["top1", "margin", "entropy"], default="top1")
    p.add_argument(
        "--no-think", action="store_true",
        help="no-think mode: pre-fill the empty think block <think>\\n\\n</think>\\n\\n "
             "so the model answers directly (default: think mode, nothing pre-filled; "
             "the model generates <think> itself)",
    )
    p.add_argument("--think-budget", type=int, default=0,
                   help="think mode: close the think block after this many tokens (engine only)")
    p.add_argument("--dry-multiplier", type=float, default=0.0,
                   help="confidence decoder: DRY repetition penalty, 0 is off (engine only)")
    p.add_argument("--dry-base", type=float, default=1.75)
    p.add_argument("--dry-allowed-length", type=int, default=4)
    p.add_argument("--dry-window", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=48, help="engine slots decoding at once")
    p.add_argument("--chunk-size", type=int, default=1024,
                   help="prompts per engine call; each chunk is saved as it finishes")
    p.add_argument("--gpus", default="auto",
                   help="comma-separated GPU ids, or \"auto\": every idle GPU (default)")
    p.add_argument("--shard", help="i/N: decode every N-th row from the i-th (set by --gpus)")
    p.add_argument("--part", help=argparse.SUPPRESS)  # a shard's own part file
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def read_rows(args) -> list[dict]:
    """Input rows `{"prompt", "uuid", ...}`, one per generation, in input order."""
    rows = [{"prompt": text} for text in args.prompts]
    if args.prompts_file:
        path = Path(args.prompts_file)
        if path.is_dir() or path.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
            if not files:
                raise SystemExit(f"{path}: no .parquet files")
            table = pa.concat_tables([pq.read_table(f) for f in files],
                                     promote_options="default")
            rows.extend(table.to_pylist())
        elif path.suffix == ".jsonl":
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        else:
            rows.extend({"prompt": line} for line in path.read_text().splitlines() if line.strip())
    if not rows:
        raise SystemExit("no prompts: pass them as arguments or with --prompts-file")
    for index, row in enumerate(rows):
        if not isinstance(row.get("prompt"), str):
            raise SystemExit(f"row {index} has no string \"prompt\"")
        if row.get("uuid") is None:  # some source datasets have no uuid
            if row.get("source_file") is not None and row.get("source_row") is not None:
                row["uuid"] = f"{row['source_file']}#{row['source_row']}"
            else:
                row["uuid"] = str(row["id"] if row.get("id") is not None else index)
    counts = Counter(r["uuid"] for r in rows)
    repeated = {u for u, n in counts.items() if n > 1}
    if repeated:
        # e.g. a source whose missing uuids were written as the string "None"
        for row in rows:
            if row["uuid"] in repeated:
                if row.get("source_file") is None or row.get("source_row") is None:
                    raise SystemExit(f"uuid {row['uuid']!r} repeats and the row has no "
                                     "source_file/source_row to name it by")
                row["uuid"] = f"{row['source_file']}#{row['source_row']}"
        print(f"warning: {sum(counts[u] for u in repeated)} rows with repeated uuids "
              f"{sorted(repeated)[:5]} renamed to <source_file>#<source_row>", file=sys.stderr)
        if len({r["uuid"] for r in rows}) != len(rows):
            raise SystemExit("uuids are still not unique after renaming the repeated ones")
    if args.num_samples > 1:
        rows = [{**row, "uuid": f"{row['uuid']}-{k}", "source_uuid": row["uuid"],
                 "sample_index": k}
                for row in rows for k in range(args.num_samples)]
    else:
        for row in rows:
            row["sample_index"] = 0
    for index, row in enumerate(rows):
        row["_index"] = index
    return rows


def part_path(output: str, shard: str | None) -> Path:
    out = Path(output)
    tag = "" if not shard else "." + shard.replace("/", "of")
    return out.with_name(f"{out.name}.part{tag}.jsonl")


def read_part(path: Path) -> dict[int, dict]:
    """The records a previous run of this part already wrote, by input index."""
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:  # a line cut by a crash
                continue
            done[rec["_index"]] = rec
    return done


def write_output(records: list[dict], output: str):
    records = sorted(records, key=lambda r: r["_index"])
    for rec in records:
        rec.pop("_index", None)
    out = Path(output)
    if out.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(records), out, compression="zstd")
    else:
        with open(out, "w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} generations to {out}", file=sys.stderr)


def launch_shards(args, gpus: list[str]):
    """One `--shard i/N` process per GPU, then their parts merged in input order."""
    argv, skip = [], False
    for a in sys.argv[1:]:
        if skip or a.startswith("--gpus="):
            skip = False
        elif a == "--gpus":
            skip = True
        else:
            argv.append(a)
    procs = []
    for shard, gpu in enumerate(gpus):
        tag = f"{shard}/{len(gpus)}"
        part = part_path(args.output, tag)
        log_path = part.with_suffix(".log")
        log = open(log_path, "a")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        cmd = [sys.executable, __file__, *argv, "--shard", tag, "--part", str(part)]
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT),
                      part, log, gpu))
        print(f"shard {tag} -> GPU {gpu} (log {log_path})", file=sys.stderr)
    failed = []
    for proc, _, log, gpu in procs:
        if proc.wait() != 0:
            failed.append(gpu)
        log.close()
    if failed:
        raise SystemExit(f"shards on GPUs {failed} failed; see their logs. Finished chunks "
                         "are kept: rerun the same command to resume.")
    records = [rec for _, part, _, _ in procs for rec in read_part(part).values()]
    write_output(records, args.output)
    for _, part, _, _ in procs:
        part.unlink()
        part.with_suffix(".log").unlink()


def idle_gpus() -> list[str]:
    """GPUs with no memory in use (the node is shared: never take a busy one)."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return [i.strip() for i, used in (line.split(",") for line in out.strip().splitlines())
            if int(used) < 100]


def main():
    args = parse_args()
    if not args.shard:  # a shard runs on the GPU its launcher gave it
        gpus = idle_gpus() if args.gpus == "auto" else args.gpus.split(",")
        if not gpus:
            raise SystemExit("no idle GPU (pass --gpus to choose)")
        if args.output and len(gpus) > 1:
            launch_shards(args, gpus)
            return
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
        print(f"GPU {gpus[0]}", file=sys.stderr)
    temperature = args.temperature
    if temperature is None:
        temperature = 1.0 if args.decoder == "ancestral" else 0.0
    if args.num_samples > 1 and temperature == 0.0:
        print("warning: --num-samples > 1 at temperature 0 gives identical copies",
              file=sys.stderr)

    rows = read_rows(args)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        rows = rows[i::n]
    part = None
    if args.output:
        part = Path(args.part) if args.part else part_path(args.output, None)
        done = read_part(part)
        todo = [r for r in rows if r["_index"] not in done]
        print(f"{len(rows) - len(todo)} of {len(rows)} already in {part}", file=sys.stderr)
    else:
        todo = rows

    config = load_run_config(args.run)
    tokenizer = load_tokenizer(config)
    checkpoint = args.checkpoint or resolve_checkpoint_folder(
        config.checkpoint.folder, config.job.dump_folder
    )
    overrides = {} if args.loops is None else {"loop_inference_loops": args.loops}
    model, resolved = load_model(
        checkpoint, config, tokenizer=tokenizer, step=args.step, weights=args.weights,
        **overrides,
    )
    loops = int(model.backbone.inference_loops)
    print(f"loaded {resolved} ({args.weights} weights, {loops} loops)", file=sys.stderr)
    inference = DuoInference(model, tokenizer)
    think = not args.no_think

    settings = {
        "checkpoint": str(resolved), "weights": args.weights, "loops": loops,
        "think": think, "decoder": args.decoder, "max_new_tokens": args.max_new_tokens,
        "temperature": temperature, "top_p": args.top_p, "seed": args.seed,
        "think_budget": args.think_budget,
    }
    if args.decoder == "ancestral":
        settings["steps_per_block"] = args.steps_per_block
    else:
        settings.update(commit_k=args.commit_k, score=args.score,
                        dry_multiplier=args.dry_multiplier)
        if args.dry_multiplier:
            settings.update(dry_base=args.dry_base, dry_allowed_length=args.dry_allowed_length,
                            dry_window=args.dry_window)
    settings_json = json.dumps(settings, sort_keys=True)

    from tqdm import tqdm

    from basil_train.duo.engine import DecodeEngine, RepetitionPenalty

    engine = DecodeEngine(inference, max_batch=args.batch_size, cuda_graphs=True)
    repetition = None
    if args.decoder == "confidence" and args.dry_multiplier:
        repetition = RepetitionPenalty(
            multiplier=args.dry_multiplier, base=args.dry_base,
            allowed_length=args.dry_allowed_length, window=args.dry_window)
    bar = tqdm(total=len(todo), desc="generate", file=sys.stderr)

    def decode(prompts):
        common = dict(max_new_tokens=args.max_new_tokens, temperature=temperature,
                      top_p=args.top_p, think_budget=args.think_budget or None,
                      progress=bar.update)
        if args.decoder == "ancestral":
            answers = engine.generate(prompts, steps_per_block=args.steps_per_block, **common)
        else:
            answers = engine.generate_l2r(prompts, score=args.score, commit_k=args.commit_k,
                                          repetition=repetition, **common)
        return answers, set(engine.forced_close)

    # The prompt fits when its training encoding, its alignment room and the
    # budget fit the context; otherwise build_prompt cuts it from the left.
    tail = 0 if think else len(tokenizer.no_think_prefill())
    room = inference.align_block - 1 if inference.align_block else 0
    out = open(part, "a") if part else None
    chunk = args.chunk_size if out else len(todo)
    for start in range(0, len(todo), max(1, chunk)):
        batch = todo[start:start + chunk]
        prompt_ids = [tokenizer.prompt_ids(r["prompt"]) for r in batch]
        prompts = [inference.build_prompt(r["prompt"], args.max_new_tokens, think=think)
                   for r in batch]
        # Seeded per chunk by the first row's input index: a resumed run
        # decodes the same chunks with the same seeds.
        torch.manual_seed(args.seed + batch[0]["_index"])
        answers, forced = decode(prompts)
        for index, (row, ids, answer) in enumerate(zip(batch, prompt_ids, answers)):
            generated = tokenizer.decode(list(answer), skip_special_tokens=False)
            hit_limit = len(answer) >= args.max_new_tokens
            # The decoders drop the stop token from the answer; put it back.
            student = finalize(generated, think, None) + ("" if hit_limit else STOP)
            end = student.find(THINK_END)
            answer_text = None
            if end != -1:
                answer_text = student[end + len(THINK_END):]
                answer_text = answer_text.removesuffix(STOP).strip()
            rec = {
                **{k: v for k, v in row.items() if k != "_index"},
                "student_response": student,
                "answer": answer_text,
                "stopped": not hit_limit,
                "hit_limit": hit_limit,
                "generated_tokens": len(answer),
                "prompt_tokens": len(ids),
                "prompt_truncated": len(ids) + tail + room + args.max_new_tokens
                                    > inference.seq_len,
                "think_forced_close": index in forced if args.think_budget else None,
                "mode": "think" if think else "no-think",
                "generation_settings": settings_json,
                "_index": row["_index"],
            }
            if out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                print(f"\n### {row['prompt']}\n{student}")
        if out:
            out.flush()
    bar.close()
    if out:
        out.close()
        if not args.shard:  # a shard's part is merged by its launcher
            write_output(list(read_part(part).values()), args.output)
            part.unlink()


if __name__ == "__main__":
    main()
