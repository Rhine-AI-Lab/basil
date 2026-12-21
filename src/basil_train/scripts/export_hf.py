"""Export a trainer checkpoint as a release-format checkpoint that `basil-infer` loads.

    uv run --extra train python src/basil_train/scripts/export_hf.py OUT_DIR \\
        --run outputs/<run> [--checkpoint DIR] [--step last] [--weights ema|raw]

Writes what `Rhine-AI/basil-1b` holds:

    OUT_DIR/config.json          the model config (`basil_infer.model.BasilConfig`)
    OUT_DIR/model.safetensors    the weights in bf16 (buffers keep their dtype)
    OUT_DIR/tokenizer/           the run's tokenizer folder

and runs on CPU. `--run` is the run's dump folder (`outputs/<run>`, holding the
`config.json` the trainer writes); the checkpoint defaults to that run's
`checkpoint.folder` and its latest step. Then:

    uv run basil-infer --ckpt OUT_DIR --mode gated_of --precision bf16

Upload OUT_DIR as is to publish it on the Hugging Face Hub.
"""

import argparse
import dataclasses
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from basil_infer.model import BasilConfig
from basil_train.duo.inference import load_model, load_run_config, load_tokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def tokenizer_folder(path: str) -> Path:
    p = Path(path).expanduser()
    return p.parent if p.is_file() else p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="output folder")
    parser.add_argument("--run", required=True, help="the run's dump folder (outputs/<run>) or its config.json")
    parser.add_argument("--checkpoint", help="checkpoint folder (default: the run's checkpoint.folder)")
    parser.add_argument("--step", default="last", help="step number, or last (default)")
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema",
                        help="the EMA shadow (default) or the live weights; a run without [ema] has raw only")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--name", help="`name` in config.json (default: the run's folder name)")
    parser.add_argument("--max-seq-len", type=int,
                        help="the context basil-infer allows (default: the run's; Basil-1B's SFT trained "
                             "at 16384, so a fine-tune of it at shorter rows can keep 16384)")
    args = parser.parse_args()

    config = load_run_config(args.run)
    tok = load_tokenizer(config)
    checkpoint = args.checkpoint or config.checkpoint.folder
    if not os.path.isabs(checkpoint) and not os.path.isdir(checkpoint):
        checkpoint = os.path.join(config.job.dump_folder, checkpoint)
    model, step_dir = load_model(checkpoint, config, tokenizer=tok, step=args.step,
                                 device="cpu", weights=args.weights)
    print(f"loaded {args.weights} weights from {step_dir}")

    buffers = {name for name, _ in model.named_buffers()}
    dtype = DTYPES[args.dtype]
    weights = {
        name: (t if name in buffers or not t.is_floating_point() else t.to(dtype)).contiguous()
        for name, t in model.state_dict().items()
    }

    margs = model.model_args
    fields = [f.name for f in dataclasses.fields(BasilConfig)]
    model_config = {
        "model_type": "basil_duodit",
        "name": args.name or Path(os.path.normpath(config.job.dump_folder)).name,
        **{name: getattr(margs, name) for name in fields if hasattr(margs, name)},
        "special_tokens": dict(vars(config.tokenizer.special)),
    }
    if args.max_seq_len:
        if args.max_seq_len % margs.block_size:
            raise SystemExit(f"--max-seq-len must be a multiple of block_size ({margs.block_size})")
        model_config["max_seq_len"] = args.max_seq_len

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(model_config, indent=1) + "\n")
    shutil.copytree(tokenizer_folder(config.model.tokenizer_path), out / "tokenizer", dirs_exist_ok=True)
    print(f"wrote {out}: {len(weights)} tensors ({args.dtype}), config.json, tokenizer/")


if __name__ == "__main__":
    main()
