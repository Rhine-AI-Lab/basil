"""Rebuild a stage of Basil-1B's training mixture from its recipe: see `basil_train.preprocessing.reproduce`
and src/basil_train/DATA.md.

    uv run --extra train python src/basil_train/scripts/reproduce_data.py pretrain DATA_ROOT [--workers 32]
"""

from basil_train.preprocessing.reproduce import main

if __name__ == "__main__":
    main()
