"""Unit tests for unified verifiable rewards: Math, Code (IO & unit tests), and STEM MCQ."""
import json

from rl.rewards import (
    CODE_FUNC_PREFIX,
    CODE_IO_PREFIX,
    MCQ_PREFIX,
    math_reward,
    reward_batch,
    unified_reward,
)


def test_math_reward_think_and_nothink():
    good = "<think>\n2 + 2 = 4\n</think>\n\n\\boxed{4}"
    unclosed = "<think>\n2 + 2 = 4 \\boxed{4}"
    assert math_reward(good, "4", think=True)["reward"] == 1.0
    assert math_reward(unclosed, "4", think=True)["reward"] == 0.0
    assert math_reward(unclosed, "4", think=True)["closed"] == 0.0
    assert math_reward("The answer is \\boxed{4}.", "4", think=False)["reward"] == 1.0


def test_mcq_reward():
    gold = f"{MCQ_PREFIX}4:C"
    assert unified_reward("<think>check</think>\n\\boxed{C}", gold, think=True)["reward"] == 1.0
    assert unified_reward("<think>check</think>\nThe answer is (C).", gold, think=True)["reward"] == 1.0
    assert unified_reward("<think>check</think>\n\\boxed{A}", gold, think=True)["reward"] == 0.0
    assert unified_reward("<think>unclosed \\boxed{C}", gold, think=True)["reward"] == 0.0


def test_code_func_and_io_rewards():
    func_spec = json.dumps({"prelude": "", "test": "assert add(2, 3) == 5\nassert add(-1, 1) == 0", "call": ""})
    gold_func = f"{CODE_FUNC_PREFIX}{func_spec}"
    good_code = "<think>sum two ints</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    bad_code = "<think>wrong</think>\n```python\ndef add(a, b):\n    return a - b\n```"
    assert unified_reward(good_code, gold_func, think=True)["reward"] == 1.0
    assert unified_reward(bad_code, gold_func, think=True)["reward"] == 0.0

    io_spec = json.dumps({"inputs": ["3 4\n", "10 5\n"], "outputs": ["7\n", "15\n"]})
    gold_io = f"{CODE_IO_PREFIX}{io_spec}"
    good_io = "<think>read ints</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    assert unified_reward(good_io, gold_io, think=True)["reward"] == 1.0

    batch = reward_batch([good_code, bad_code], [gold_func, gold_func], think=True, workers=0)
    assert [b["reward"] for b in batch] == [1.0, 0.0]
