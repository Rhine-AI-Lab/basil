"""Data preprocessing: turning text into the tokenized stages the trainer reads.

    layout      the on-disk format of a tokenized stage (`duo.data.tokenized` reads it) and its shard writer
    tokenize    your own jsonl / parquet files -> a stage        (scripts/tokenize_data.py)
    reproduce   Basil-1B's training mixture, rebuilt byte for byte from its recipe and the upstream
                datasets                                         (scripts/reproduce_data.py)
"""
