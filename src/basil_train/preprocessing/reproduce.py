"""Rebuild a stage of Basil-1B's training mixture from its recipe and the upstream datasets.

A recipe (`Rhine-AI/basil-1b-data/<stage>/`, or a local copy) holds references, never content:

    lists/<source>.parquet             per document, in storage order: upstream `file`, `row`, `id`, `split`,
                                       `hash` (blake2b-128 of its token ids)
    documents/<source>/manifest.json   upstream repo, pinned revision, id / text columns; per shard: documents,
                                       tokens, SHA-256 of tokens_NNNNN.bin and index_NNNNN.npy
    stages/<stage>/plan.json, documents.npy, validation.npy   the training and validation order

The rebuild downloads the listed upstream files at the pinned revision with the user's own Hugging Face login
(gated datasets: accept their terms on the Hub first), reads the listed rows, checks each row's id, formats it
as in training (`format_row`, the released tokenizer), checks each document's hash, writes the shards and checks
their SHA-256. The result is byte for byte the stage Basil-1B trained on.

A source whose manifest has `generate` instead is synthetic data whose answers are not published: the recipe
holds its prompt references, the model that answered them and the sampling settings. The rebuild prepares a job
(`DATA_ROOT/generate/<source>/`: the prompts read from upstream, each with its seed), `generate` answers them in
the model's environment, and a rerun formats the new answers into the source's shards. Those documents are new
ones, so they are not checked against hashes; documents longer than the stage's max_document_length are dropped,
as in the mixture, and so are prompts whose generation was dropped. The stage order is then rewritten for the
source: each entry points at the new document of the same prompt, and entries whose prompt has none are removed;
every other source keeps its entries, in the same order.
"""

import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import numpy as np

from basil_train.preprocessing.layout import ShardWriter, doc_hash, sha256_file

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

UNIT_ROWS = 20_000  # listed rows per work unit (within one upstream row group)
GENERATE_CHUNK = 4096  # prompts per generation chunk (and per row group of a job's prompts.parquet)
READ_ROWS = 4096  # rows per streamed batch
_TOK = None


class RecipeError(RuntimeError):
    pass


# ---------------------------------------------------------------- recipe


def fetch_recipe(recipe: str, stage: str) -> Path:
    """The recipe folder of `stage`: `recipe` is a local folder (holding `<stage>/`, or the stage folder itself)
    or a Hugging Face dataset `org/name[@revision]`."""
    local = Path(recipe).expanduser()
    if local.exists():
        for d in (local / stage, local):
            if (d / "stages" / stage / "plan.json").exists():
                return d
        raise RecipeError(f"{local}: no {stage}/stages/{stage}/plan.json")
    from huggingface_hub import snapshot_download

    repo, _, revision = recipe.partition("@")
    root = snapshot_download(repo_id=repo, repo_type="dataset", revision=revision or None,
                             allow_patterns=[f"{stage}/*", f"{stage}/**"])
    return Path(root) / stage


def load_sources(recipe_dir: Path, stage: str, only: list[str] | None) -> tuple[dict, list[dict]]:
    """The stage plan and the manifests of its sources (of `only`, when given)."""
    plan = json.loads((recipe_dir / "stages" / stage / "plan.json").read_text())
    names = [s["name"] for s in plan["sources"]]
    unknown = set(only or []) - set(names)
    if unknown:
        raise RecipeError(f"unknown sources {sorted(unknown)}; the stage has {names}")
    sources = []
    for s in sorted(plan["sources"], key=lambda s: s["id"]):
        if only and s["name"] not in only:
            continue
        path = recipe_dir / "documents" / s["name"] / "manifest.json"
        if not path.exists():
            raise RecipeError(f"{path}: missing from the recipe")
        sources.append({**json.loads(path.read_text()), "id": s["id"], "documents_dir": s["documents_dir"]})
    return plan, sources


# ---------------------------------------------------------------- workers


def _init(tokenizer_file: str, special: dict):
    global _TOK
    from basil_train.duo.data.formatting import ChatTokenizer

    _TOK = ChatTokenizer(tokenizer_file, special)


def _document(where: str, render: str, row: dict, want_hash: bytes | None) -> tuple[np.ndarray, int]:
    """A row formatted as in training, checked against its hash (unless None): (token ids, scored_from).

    text: `{text}<|endoftext|>`, every token scored (scored_from 0). chat: the chat template of prompt /
    reasoning / answer; scored_from is the template's `<think>`, where the reply starts (the loader lays the
    document out in think or no-think mode from there)."""
    from basil_train.duo.data.formatting import format_row

    if render == "text":
        doc, scored_from = format_row(_TOK, "pretrain", {"text": row.get("text")}), 0
    elif render == "chat":
        doc = format_row(_TOK, "sft", row)
        scored_from = list(doc.tokens).index(_TOK.ids["think"]) if doc is not None else 0
    else:
        raise RecipeError(f"{where}: render {render!r} is not supported")
    if doc is None:
        raise RecipeError(f"{where}: the row lacks the fields of a {render} document")
    tokens = np.asarray(doc.tokens, dtype=np.int64)
    if want_hash is not None and doc_hash(tokens) != want_hash:
        raise RecipeError(f"{where}: the formatted document differs from the one in the recipe")
    return tokens, scored_from


def _data_unit(args):
    """Format one row group of a published data file (prompt / reasoning / answer), checking each hash. When
    the prompts are not published, `prompts` holds the ones read from upstream for this row group."""
    import pyarrow.parquet as pq

    from basil_train.preprocessing.transforms import unmask_prompt_copies

    name, path, rg, first, render, prompts = args
    columns = ["hash", "reasoning", "answer"] + (["reasoning_spans", "answer_spans"] if prompts else ["prompt"])
    t = pq.ParquetFile(path).read_row_group(rg, columns=columns)
    docs = []
    for k, row in enumerate(t.to_pylist()):
        if prompts:  # the prompt read upstream, and the copies of it cut out of the reasoning and answer
            p = row["prompt"] = prompts[k]
            for col in ("reasoning", "answer"):
                cuts = [(c["pass"], c["at"], c["start"], c["length"]) for c in row.pop(col + "_spans") or []]
                row[col] = unmask_prompt_copies(row[col], p, cuts)
        docs.append(_document(f"{name}: document {first + k}", render, row, row.pop("hash")))
    return docs


def _prompt_unit(args):
    """Prompts of the listed rows of one upstream row group -> [(position in the data file, prompt)]."""
    from basil_train.preprocessing.transforms import TRANSFORMS

    name, path, rg, first, positions, rows, ids, ref = args
    columns, transform = TRANSFORMS[ref["transform"]]
    id_col = ref["id_column"]
    got = _read_rows(path, rg, first, rows, [id_col] + [c for c in columns if c != id_col])
    if len(got) != len(rows):
        raise RecipeError(f"{name}: {Path(path).name} has fewer rows than the recipe expects")
    out = []
    for pos, row, want_id, rec in zip(positions, rows, ids, got):
        where = f"{name}: document {pos} (prompt from {Path(path).name} row {row}, id {want_id})"
        if str(rec[id_col]) != want_id:
            raise RecipeError(f"{where}: the upstream row has id {rec[id_col]!r}")
        sample = transform(rec)
        if sample is None:
            raise RecipeError(f"{where}: the upstream row does not have the expected shape")
        out.append((pos, sample["prompt"]))
    return out


def _generated_unit(args):
    """Format the kept generations of one chunk with their prompts -> [(position, token ids, scored_from)],
    leaving out documents longer than max_len."""
    import pyarrow.parquet as pq

    name, chunk_path, prompts_path, c, render, max_len = args
    prompts = pq.ParquetFile(prompts_path).read_row_group(c, columns=["position", "prompt"])
    first = prompts.column("position")[0].as_py()
    prompt_of = prompts.column("prompt").to_pylist()
    docs = []
    for row in pq.read_table(chunk_path).to_pylist():
        pos = row["position"]
        sample = {"prompt": prompt_of[pos - first], "reasoning": row["reasoning"], "answer": row["answer"]}
        tokens, scored_from = _document(f"{name}: generation for prompt {pos}", render, sample, None)
        if len(tokens) <= max_len:
            docs.append((pos, tokens, scored_from))
    return docs


def upstream_prompts(name: str, path: Path, ref: dict, local_files: dict, pool) -> list[str]:
    """The prompt of every row of a published data file whose prompts are referenced (prompt_file, prompt_row,
    prompt_id) instead of published, read from the downloaded upstream files, in the data file's order."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["prompt_file", "prompt_row", "prompt_id"])
    files = np.asarray(t.column("prompt_file").to_pylist(), dtype=object)
    rows = t.column("prompt_row").to_numpy()
    ids = t.column("prompt_id").to_pylist()
    units = []
    for f in dict.fromkeys(files.tolist()):
        pos = np.flatnonzero(files == f)
        pos = pos[np.argsort(rows[pos], kind="stable")]
        md = pq.ParquetFile(local_files[f]).metadata
        bounds = np.cumsum([md.row_group(g).num_rows for g in range(md.num_row_groups)])
        rg_of = np.searchsorted(bounds, rows[pos], side="right")
        for g in np.unique(rg_of):
            sel = pos[rg_of == g]
            first = int(bounds[g - 1]) if g else 0
            for a in range(0, len(sel), UNIT_ROWS):
                chunk = sel[a:a + UNIT_ROWS]
                units.append((name, str(local_files[f]), int(g), first, chunk.tolist(), rows[chunk].tolist(),
                              [ids[i] for i in chunk], ref))
    prompts = [None] * len(files)
    for found in pool.imap_unordered(_prompt_unit, units):
        for pos, prompt in found:
            prompts[pos] = prompt
    return prompts


def _read_rows(path: str, rg: int | None, first: int, rows: list[int], columns: list[str]) -> list[dict]:
    """The listed rows (row numbers in the file, increasing) of one parquet row group, streamed in batches so
    memory stays bounded whatever its size; or of a jsonl file (row = line number), parsing only those lines."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    want = np.asarray(rows, dtype=np.int64) - first
    out = []
    if path.endswith(".jsonl"):
        wanted = iter(want.tolist())
        nxt = next(wanted, None)
        with open(path, "rb") as f:
            for line_no, line in enumerate(f):
                if line_no == nxt:
                    rec = json.loads(line)
                    out.append({c: rec.get(c) for c in columns})
                    nxt = next(wanted, None)
                    if nxt is None:
                        break
        return out
    at = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=READ_ROWS, row_groups=[rg], columns=columns):
        lo, hi = np.searchsorted(want, [at, at + batch.num_rows])
        if hi > lo:
            out += batch.take(pa.array(want[lo:hi] - at)).to_pylist()
        at += batch.num_rows
        if hi == len(want):
            break
    return out


def _unit(args):
    """Format the listed rows of one slice of one upstream file; check ids and document hashes."""
    from basil_train.preprocessing.transforms import TRANSFORMS

    name, path, rg, first, positions, rows, ids, hashes, upstream, render = args
    id_col = upstream["id_column"]
    if upstream.get("transform"):
        columns, transform = TRANSFORMS[upstream["transform"]]
    else:  # pretraining text: the text column as it is
        columns, transform = [upstream["text_column"]], lambda r: {"text": r[upstream["text_column"]]}
    got = _read_rows(path, rg, first, rows, [id_col] + [c for c in columns if c != id_col])
    if len(got) != len(rows):
        raise RecipeError(f"{name}: {Path(path).name} has fewer rows than the list expects")
    docs = []
    for pos, row, want_id, want_hash, rec in zip(positions, rows, ids, hashes, got):
        where = f"{name}: document {pos} ({Path(path).name} row {row}, id {want_id})"
        if str(rec[id_col]) != want_id:
            raise RecipeError(f"{where}: the upstream row has id {rec[id_col]!r}")
        sample = transform(rec)
        if sample is None:
            raise RecipeError(f"{where}: the upstream row does not have the expected shape")
        docs.append(_document(where, render, sample, want_hash))
    return docs


def _units(name: str, table, local_files: dict, upstream: dict, render: str) -> list:
    """Work units in list order: runs of consecutive list rows in one upstream row group (parquet), or at most
    UNIT_ROWS * 10 rows of one jsonl file."""
    import pyarrow.parquet as pq

    files = table.column("file").to_pylist()
    rows = table.column("row").to_numpy()
    ids = table.column("id").to_pylist()
    hashes = table.column("hash").to_pylist()
    units, i, n = [], 0, len(files)
    bounds = {}
    while i < n:
        f = files[i]
        jsonl = str(local_files[f]).endswith(".jsonl")
        if jsonl:
            rg, first, end, cap = None, 0, None, UNIT_ROWS * 10
        else:
            if f not in bounds:
                md = pq.ParquetFile(local_files[f]).metadata
                bounds = {f: np.cumsum([md.row_group(g).num_rows for g in range(md.num_row_groups)])}
            b = bounds[f]
            rg = int(np.searchsorted(b, rows[i], side="right"))
            first, end, cap = (int(b[rg - 1]) if rg else 0), int(b[rg]), UNIT_ROWS
        j = i
        while j < n and files[j] == f and (end is None or rows[j] < end) and j - i < cap:
            if j > i and rows[j] <= rows[j - 1]:
                raise RecipeError(f"{name}: list rows of {f} are not in increasing order")
            j += 1
        units.append((name, str(local_files[f]), rg, first, list(range(i, j)), rows[i:j].tolist(), ids[i:j],
                      hashes[i:j], upstream, render))
        i = j
    return units


# ---------------------------------------------------------------- rebuild


def download(upstream: dict, files: list[str], into: Path) -> dict:
    """Download the listed upstream files at the pinned revision; returns file -> local path."""
    from huggingface_hub import hf_hub_download

    out = {}
    for f in files:
        print(f"  downloading {upstream['repo_id']}@{upstream['revision'][:10]} {f}", flush=True)
        out[f] = hf_hub_download(repo_id=upstream["repo_id"], repo_type=upstream.get("repo_type", "dataset"),
                                 revision=upstream["revision"], filename=f, local_dir=into / upstream["repo_id"])
    return out


def prepare_generation(src: dict, recipe_dir: Path, out_root: Path, pool, downloads: Path,
                       keep_downloads: bool) -> Path:
    """The job folder of a `generate` source: job.json and prompts.parquet (position, prompt, seed), made once."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    name, gen = src["name"], src["generate"]
    job = out_root / "generate" / name
    spec = {"source": name, "model": gen["model"], "revision": gen["revision"], "runtime": gen["runtime"],
            "sampling": gen["sampling"], "num_prompts": src["documents"], "chunk_size": GENERATE_CHUNK,
            "prompts_sha256": gen["sha256"]}
    if (job / "job.json").exists() and (job / "prompts.parquet").exists():
        if json.loads((job / "job.json").read_text()) != spec:
            raise RecipeError(f"{job}: made for different settings than the recipe's; move it away to start over")
        return job
    path = recipe_dir / gen["file"]
    if sha256_file(path) != gen["sha256"]:
        raise RecipeError(f"{path}: SHA-256 differs from the recipe's manifest")
    n = pq.ParquetFile(path).metadata.num_rows
    if n != src["documents"]:
        raise RecipeError(f"{name}: {path.name} has {n:,} rows, the manifest {src['documents']:,} prompts")
    ref = gen["prompts"]
    local = download(ref, ref["files"], downloads)
    print(f"[{name}] reading {n:,} prompts from {ref['repo_id']}", flush=True)
    prompts = upstream_prompts(name, path, ref, local, pool)
    job.mkdir(parents=True, exist_ok=True)
    positions = np.arange(n, dtype=np.int64)
    table = pa.table({"position": positions, "prompt": pa.array(prompts, pa.large_string()),
                      "seed": positions})  # each request is seeded with its prompt's position
    pq.write_table(table, job / "prompts.parquet.tmp", compression="zstd", row_group_size=GENERATE_CHUNK)
    (job / "prompts.parquet.tmp").rename(job / "prompts.parquet")
    (job / "job.json").write_text(json.dumps(spec, indent=1) + "\n")
    if not keep_downloads:
        for p in local.values():
            Path(p).unlink(missing_ok=True)
    return job


def rebuild_generated(src: dict, recipe_dir: Path, out_root: Path, pool, downloads: Path, keep_downloads: bool,
                      max_len: int) -> None:
    """Prepare the generation job of a `generate` source or, once it is complete, write the source's shards."""
    from basil_train.preprocessing.generate import chunk_paths, status

    name = src["name"]
    folder = out_root / src["documents_dir"]
    done = folder / "rebuilt.json"
    if done.exists() and "regenerated" in json.loads(done.read_text()):
        print(f"[{name}] already rebuilt from regenerated answers, skipping", flush=True)
        return
    job = prepare_generation(src, recipe_dir, out_root, pool, downloads, keep_downloads)
    st = status(job)
    if not st["complete"]:
        gen = src["generate"]
        print(f"[{name}] answers are not published: regenerate them with {gen['model']} "
              f"({st['chunks_done']}/{st['chunks']} chunks done), then rerun this command. The job is in {job};\n"
              f"  run it with src/basil_train/scripts/regenerate_violetto.sh (see src/basil_train/DATA.md)", flush=True)
        return
    # Written next to the source's folder and moved in place when complete: a stage with a partial folder for
    # this source would train on documents the order does not describe.
    tmp = folder.with_name(folder.name + ".partial")
    for d in (folder, tmp):
        if d.exists():
            shutil.rmtree(d)
    print(f"[{name}] formatting {st['kept']:,} regenerated answers (of {st['prompts']:,} prompts)", flush=True)
    units = [(name, str(chunk_paths(job, c)[0]), str(job / "prompts.parquet"), c, src["render"], max_len)
             for c in range(st["chunks"])]
    writer = ShardWriter(tmp, src["shard_tokens"])
    n_docs = n_tokens = 0
    for docs in pool.imap(_generated_unit, units, chunksize=1):
        for pos, tokens, scored_from in docs:
            writer.add(tokens, scored_from, row=pos)  # manifest_row = the prompt's position
            n_docs += 1
            n_tokens += len(tokens)
    shards = writer.close()
    summary = {"prompts": st["prompts"], "generated": st["kept"], "documents": n_docs, "tokens": n_tokens,
               "dropped_overlength": st["kept"] - n_docs, "truncated": st["truncated"],
               "bad_think_tags": st["bad_think_tags"], "skipped_prompt_too_long": st["skipped_prompt_too_long"],
               "recipe_documents": src["documents"], "recipe_tokens": src["tokens"]}
    (tmp / "rebuilt.json").write_text(json.dumps({"regenerated": summary, "shards": shards}, indent=1) + "\n")
    tmp.rename(folder)
    print(f"[{name}] {n_docs:,} documents ({n_tokens / 1e9:.2f}B tokens) from regenerated answers; Basil-1B's had "
          f"{src['documents']:,} ({src['tokens'] / 1e9:.2f}B)", flush=True)


def remap_regenerated(stage_dir: Path, src: dict, out_root: Path) -> dict:
    """Point the stage order's entries of a regenerated source at its new documents (by prompt position) and
    drop the entries whose prompt has none. Rewrites documents.npy / validation.npy in place."""
    from basil_train.preprocessing.layout import ENTRY_DTYPE, INDEX_DTYPE

    folder = out_root / src["documents_dir"]
    n = src["documents"]
    new_shard = np.full(n, -1, np.int64)
    new_doc = np.zeros(n, np.int64)
    new_len = np.zeros(n, np.int64)
    for s in json.loads((folder / "rebuilt.json").read_text())["shards"]:
        index = np.load(folder / f"index_{s['shard']:05d}.npy")
        assert index.dtype == INDEX_DTYPE
        rows = index["manifest_row"].astype(np.int64)
        new_shard[rows], new_doc[rows], new_len[rows] = s["shard"], np.arange(len(index)), index["length"]
    first = np.concatenate([[0], np.cumsum([s["documents"] for s in src["shards"]])])  # Basil-1B's shards
    counts = {}
    for split, f in (("train", "documents.npy"), ("valid", "validation.npy")):
        entries = np.load(stage_dir / f)
        assert entries.dtype == ENTRY_DTYPE
        mine = entries["source"] == src["id"]
        if (entries["start"][mine] != 0).any():
            raise RecipeError(f"{src['name']}: split documents cannot be remapped")
        pos = first[entries["shard"][mine].astype(np.int64)] + entries["doc"][mine]
        keep = np.ones(len(entries), bool)
        keep[np.flatnonzero(mine)[new_shard[pos] < 0]] = False
        ok = new_shard[pos] >= 0
        sel = np.flatnonzero(mine)[ok]
        entries["shard"][sel], entries["doc"][sel] = new_shard[pos[ok]], new_doc[pos[ok]]
        entries["length"][sel] = new_len[pos[ok]]
        entries = entries[keep]
        with open(stage_dir / (f + ".tmp"), "wb") as h:
            np.save(h, entries)
        (stage_dir / (f + ".tmp")).rename(stage_dir / f)
        counts[split] = {"entries": int(len(sel)), "tokens": int(new_len[pos[ok]].sum()),
                         "removed": int((~ok).sum())}
    return counts


def rebuild_source(src: dict, recipe_dir: Path, out_root: Path, pool, downloads: Path, keep_downloads: bool) -> None:
    import pyarrow.parquet as pq

    name = src["name"]
    folder = out_root / src["documents_dir"]
    done = folder / "rebuilt.json"
    if done.exists() and json.loads(done.read_text()).get("shards") == src["shards"]:
        print(f"[{name}] already rebuilt and verified, skipping", flush=True)
        return
    local = {}
    if "data" in src:  # published with the recipe: the rows themselves
        path = recipe_dir / src["data"]["file"]
        if sha256_file(path) != src["data"]["sha256"]:
            raise RecipeError(f"{path}: SHA-256 differs from the recipe's manifest")
        md = pq.ParquetFile(path).metadata
        if md.num_rows != src["documents"]:
            raise RecipeError(f"{name}: {path.name} has {md.num_rows:,} rows, the manifest {src['documents']:,} documents")
        firsts = np.concatenate([[0], np.cumsum([md.row_group(g).num_rows for g in range(md.num_row_groups)])])
        prompts = None
        if "prompts" in src["data"]:  # our answers, to prompts the recipe points at upstream
            ref = src["data"]["prompts"]
            local = download(ref, ref["files"], downloads)
            print(f"[{name}] reading {src['documents']:,} prompts from {ref['repo_id']}", flush=True)
            prompts = upstream_prompts(name, path, ref, local, pool)
        worker = _data_unit
        units = [(name, str(path), g, int(firsts[g]), src["render"],
                  prompts[firsts[g]:firsts[g + 1]] if prompts else None) for g in range(md.num_row_groups)]
        if folder.exists():
            shutil.rmtree(folder)
    else:  # upstream rows, listed
        list_path = recipe_dir / src["list"]
        if sha256_file(list_path) != src["list_sha256"]:
            raise RecipeError(f"{list_path}: SHA-256 differs from the recipe's manifest")
        table = pq.read_table(list_path, columns=["file", "row", "id", "hash"])
        if table.num_rows != src["documents"]:
            raise RecipeError(f"{name}: the list has {table.num_rows:,} rows, the manifest {src['documents']:,} documents")
        if folder.exists():
            shutil.rmtree(folder)
        local = download(src["upstream"], src["upstream"]["files"], downloads)
        worker, units = _unit, _units(name, table, local, src["upstream"], src["render"])

    print(f"[{name}] formatting {src['documents']:,} documents ({src['tokens'] / 1e9:.2f}B tokens)", flush=True)
    writer = ShardWriter(folder, src["shard_tokens"])
    done_docs = 0
    for docs in pool.imap(worker, units, chunksize=1):
        for tokens, scored_from in docs:
            writer.add(tokens, scored_from)
        done_docs += len(docs)
        if done_docs % 1_000_000 < len(docs):
            print(f"  {done_docs:,} / {src['documents']:,} documents", flush=True)
    shards = writer.close()
    if shards != src["shards"]:
        for got, want in zip(shards, src["shards"]):
            if got != want:
                raise RecipeError(f"{name}: shard {want['shard']} differs from the recipe: {got} != {want}")
        raise RecipeError(f"{name}: {len(shards)} shards written, the recipe has {len(src['shards'])}")
    done.write_text(json.dumps({"shards": shards}, indent=1) + "\n")
    print(f"[{name}] {len(shards)} shards, all SHA-256 match the recipe", flush=True)
    if not keep_downloads:
        for path in local.values():
            Path(path).unlink(missing_ok=True)


def rebuild(recipe: str, stage: str, out_root: Path, workers: int, only: list[str] | None = None,
            downloads: Path | None = None, keep_downloads: bool = False) -> tuple[Path, list[str]]:
    """Rebuild `stage` into `out_root` (documents/, stages/ and tokenizer/); returns the stage folder for
    `data.tokenized_stage`, and the sources still missing from it."""
    from huggingface_hub import hf_hub_download

    recipe_dir = fetch_recipe(recipe, stage)
    plan, sources = load_sources(recipe_dir, stage, only)
    tok = plan["tokenizer"]
    tok_file = hf_hub_download(tok["repo_id"], tok["file"], revision=tok.get("revision"))
    if sha256_file(tok_file) != tok["sha256"]:
        raise RecipeError(f"{tok_file}: not the tokenizer of the recipe (SHA-256 differs)")
    # The tokenizer the data was made with, next to it: TOKENIZER_PATH for a run that starts from scratch.
    (out_root / "tokenizer").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tok_file, out_root / "tokenizer" / "tokenizer.json")
    downloads = downloads or out_root / ".downloads"
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(tok_file, plan["special_tokens"])) as pool:
        for src in sources:
            if "generate" in src:
                rebuild_generated(src, recipe_dir, out_root, pool, downloads, keep_downloads,
                                  plan["max_document_length"])
            else:
                rebuild_source(src, recipe_dir, out_root, pool, downloads, keep_downloads)

    stage_dir = out_root / "stages" / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    for f in ("plan.json", "documents.npy", "validation.npy"):
        shutil.copyfile(recipe_dir / "stages" / stage / f, stage_dir / f)
    missing = [s["name"] for s in plan["sources"] if not (out_root / s["documents_dir"] / "rebuilt.json").exists()]
    if not missing:  # every source is there: point the order at the regenerated sources' new documents
        _, all_sources = load_sources(recipe_dir, stage, None)
        regenerated = {}
        for src in all_sources:
            if "generate" in src:
                regenerated[src["name"]] = remap_regenerated(stage_dir, src, out_root)
                print(f"[{src['name']}] stage order rewritten: {regenerated[src['name']]}", flush=True)
        if regenerated:
            local_plan = json.loads((stage_dir / "plan.json").read_text())
            local_plan["regenerated"] = {
                "note": "these sources were rebuilt from regenerated answers: their entries point at the new "
                        "documents of the same prompts, entries whose prompt has none were removed; the counts "
                        "below are Basil-1B's",
                "sources": regenerated}
            (stage_dir / "plan.json").write_text(json.dumps(local_plan, indent=1) + "\n")
    return stage_dir, missing


def main():
    import argparse

    parser = argparse.ArgumentParser(description=CLI_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", help="stage of the recipe: pretrain or sft")
    parser.add_argument("out", type=Path, help="data root (gets documents/ and stages/)")
    parser.add_argument("--recipe", default="Rhine-AI/basil-1b-data",
                        help="Hugging Face dataset org/name[@revision], or a local recipe folder")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--source", action="append", dest="only", help="rebuild only this source (repeatable)")
    parser.add_argument("--downloads", type=Path, help="where upstream files go (default DATA_ROOT/.downloads)")
    parser.add_argument("--keep-downloads", action="store_true", help="keep them once a source is verified")
    args = parser.parse_args()
    try:
        stage_dir, missing = rebuild(args.recipe, args.stage, args.out, args.workers, args.only, args.downloads,
                            args.keep_downloads)
    except RecipeError as e:
        raise SystemExit(f"error: {e}")
    if missing:
        print(f"{stage_dir}: rebuilt sources verified; still missing {missing} (rerun without --source, or "
              f"after regenerating the answers they need)")
        return
    root = stage_dir.parent.parent.resolve()
    regenerated = "regenerated" in json.loads((stage_dir / "plan.json").read_text())
    print(f"{stage_dir}: complete and verified{' (with regenerated sources)' if regenerated else ''}. Train with:")
    print(f"  export TOKENIZED_ROOT={root}")
    print(f"  export TOKENIZER_PATH={root / 'tokenizer'}")
    print(f"  (data.tokenized_stage = \"{stage_dir.resolve()}\"; see src/basil_train/DATA.md)")


CLI_DOC = """Rebuild a stage of Basil-1B's training mixture, byte for byte, from the upstream datasets.

    uv run --extra train python src/basil_train/scripts/reproduce_data.py pretrain DATA_ROOT [--workers 32]

Downloads the listed upstream files at their pinned revisions with your Hugging Face login (accept the gated
datasets' terms on the Hub first) into DATA_ROOT/.downloads/ (deleted once a source is verified, unless
--keep-downloads), tokenizes the listed rows as in training, and checks every document and shard against the
recipe. A rerun skips sources already rebuilt. The tokenizer the data was made with is saved in
DATA_ROOT/tokenizer/. Then train with TOKENIZED_ROOT=DATA_ROOT TOKENIZER_PATH=DATA_ROOT/tokenizer and the
stage's config. See src/basil_train/DATA.md.

Sources whose answers are not published (synthetic data on restricted prompts) are regenerated instead: the
first run prepares DATA_ROOT/generate/<source>/ and lists them as missing; answer them with
src/basil_train/scripts/regenerate_violetto.sh (or preprocessing/generate.py) and rerun this command.
"""
