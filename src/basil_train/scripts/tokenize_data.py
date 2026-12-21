"""Tokenize your own jsonl / parquet files into a training stage: see `basil_train.preprocessing.tokenize`.

    uv run --extra train python src/basil_train/scripts/tokenize_data.py OUT_ROOT --stage finetune \\
        --seq-len 8192 --source mydata='data/train-*.jsonl' [--source other=sft:more.parquet ...]
"""

from basil_train.preprocessing.tokenize import main

if __name__ == "__main__":
    main()
