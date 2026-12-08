"""Documents to `(tokens, labels)`: pretraining text and single-turn SFT.

Replaces duo-titan's `hrm_chat.py`: no condition tokens and no `boq/eoq/eoa`
markers. The SFT layout is the tokenizer's own chat template (ChatML turns plus
a `<think>` block, `chat_template.jinja` beside `tokenizer.json`):

    pretrain   {text}<eos>                                       all scored
    sft, think [pad x k]<|im_start|>user\\n{prompt}<|im_end|>\\n
               <|im_start|>assistant\\n                           context
               <think>\\n{reasoning}\\n</think>\\n\\n{answer}<|im_end|>    scored
    sft, no-think
               [pad x k]<|im_start|>user\\n{prompt}<|im_end|>\\n
               <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n      context
               {answer}<|im_end|>                                scored

`labels = -100` marks clean context: never noised, never scored. Two modes,
selected at inference by what is pre-filled (decided 2026-10-20):

- think: the target opens with `<think>`, so after `assistant\\n` the model
  always learns to reason. No scored target ever holds an empty think block,
  so the model never learns to skip reasoning on its own.
- no-think: a row with empty reasoning (or one whose reasoning is dropped,
  `drop`) has the whole empty block `<think>\\n\\n</think>\\n\\n` -- the
  template's `enable_thinking=false` generation prompt -- in its context, and
  only the answer is scored. Pre-filling that block at inference selects it.

The stored token sequence is the same in both modes (the template's render);
`sft_layout` only moves the context/target boundary, or removes the reasoning
for a dropped row. The turn separator newline the template writes after the
final `<|im_end|>` is not part of the document: the `<|im_end|>` is the stop
token, and what follows it in its block is alignment pad, which the model
learns to emit after the stop.

Text is encoded with a TEXT-ONLY copy of the tokenizer (its added tokens
removed), and control tokens are inserted by id. So a literal `<|im_end|>` or
`<think>` inside a document is encoded as the characters it is, never as
markup -- the tokenizer README's rule. Encoding each run of text between
control tokens separately is exactly what the tokenizer does to a rendered
template string, since added tokens split the input before pre-tokenization;
`tests/test_formatting.py` checks the two agree.

`align_block` left-pads the context with `k = -len(context) mod block_size`
pad tokens before `<|im_start|>`, so the target (`<think>` in think mode, the
answer in no-think mode) opens a block of its own and no diffusion block mixes
context and target. It is computed after the mode is fixed. Documents start on
the block grid (`duo.packing`), so a context of a multiple of `block_size` is
enough. Training (`format_sft`, `duo.data.tokenized`) and inference
(`generation_prompt`) share these functions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

IGNORE_INDEX = -100

SPECIAL_NAMES = ("im_start", "im_end", "think", "think_end", "eos", "pad")


def resolve_tokenizer_file(path: str | Path) -> Path:
    """`tokenizer.json` itself, or the folder holding it."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"no tokenizer.json at {path}")
    return path


class ChatTokenizer:
    """The tokenizer, its text-only twin, and the six template token ids.

    `special` maps the names in `SPECIAL_NAMES` to their strings (the run's
    `[tokenizer.special]`). Each must be exactly one id in the tokenizer, and
    pad must be distinct from eos; both are checked here, at startup, rather
    than discovered as garbage in a packed row.
    """

    def __init__(self, path: str | Path, special: dict[str, str]):
        self.path = resolve_tokenizer_file(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.tokenizer = Tokenizer.from_str(raw.decode())
        spec = json.loads(raw)
        spec["added_tokens"] = []
        self.text_tokenizer = Tokenizer.from_str(json.dumps(spec))

        missing = [name for name in SPECIAL_NAMES if not special.get(name)]
        if missing:
            raise ValueError(f"tokenizer.special is missing {missing}")
        self.special = {name: special[name] for name in SPECIAL_NAMES}
        self.ids: dict[str, int] = {}
        for name, text in self.special.items():
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            token_id = self.tokenizer.token_to_id(text)
            if len(ids) != 1 or token_id is None or ids[0] != token_id:
                raise ValueError(
                    f"tokenizer.special.{name} = {text!r} is not a single token "
                    f"of {self.path} (encodes to {ids})"
                )
            self.ids[name] = token_id
        if len(set(self.ids.values())) != len(self.ids):
            raise ValueError(f"tokenizer.special ids are not distinct: {self.ids}")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self.ids["pad"]

    @property
    def eos_id(self) -> int:
        return self.ids["eos"]

    def encode_text(self, text: str) -> list[int]:
        """Plain text, never markup."""
        if not text:
            return []
        return self.text_tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    # ---- the template ----

    def prompt_ids(self, prompt: str, align_block: int | None = None) -> list[int]:
        """`<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n`,
        left-padded to a multiple of `align_block` when given."""
        ids = self.ids
        tokens = (
            [ids["im_start"]] + self.encode_text("user\n" + prompt)
            + [ids["im_end"]] + self.encode_text("\n")
            + [ids["im_start"]] + self.encode_text("assistant\n")
        )
        if align_block:
            tokens = [ids["pad"]] * (-len(tokens) % align_block) + tokens
        return tokens

    @property
    def separator_ids(self) -> list[int]:
        """`\\n\\n`, the template's text around and after an empty think block."""
        return self.encode_text("\n\n")

    def no_think_prefill(self) -> list[int]:
        """`<think>\\n\\n</think>\\n\\n`: the template's generation prompt tail
        with `enable_thinking=false`, pre-filled to select no-think mode."""
        sep = self.separator_ids
        return [self.ids["think"]] + sep + [self.ids["think_end"]] + sep

    def generation_prompt(
        self, context: list[int], think: bool, align_block: int | None = None
    ) -> list[int]:
        """What the decoder is given: the unaligned `context` (user turn and
        assistant header) laid out exactly as a training row of that mode.

        think: the aligned context alone; the model generates `<think>`, the
        first token of every scored target, itself. no-think: the aligned
        context plus the empty block, so the answer starts a block, as trained."""
        if think:
            return align_tokens(context, self.pad_id, align_block)
        return align_tokens(context + self.no_think_prefill(), self.pad_id, align_block)

    def target_ids(self, reasoning: str, answer: str) -> list[int]:
        """`<think>\\n{reasoning}\\n</think>\\n\\n{answer}<|im_end|>`."""
        ids = self.ids
        reasoning = reasoning.strip()
        inner = "\n" + reasoning + "\n" if reasoning else "\n\n"
        return (
            [ids["think"]] + self.encode_text(inner) + [ids["think_end"]]
            + self.encode_text("\n\n" + answer) + [ids["im_end"]]
        )


@dataclass(frozen=True)
class Document:
    tokens: list[int]
    labels: list[int]


def format_pretrain(tok: ChatTokenizer, text: str) -> Document:
    tokens = tok.encode_text(text) + [tok.eos_id]
    return Document(tokens, list(tokens))


def align_tokens(tokens: list[int], pad_id: int, align_block: int | None) -> list[int]:
    """Left-pad so `len` is a multiple of `align_block` (no-op without it)."""
    if not align_block:
        return list(tokens)
    return [pad_id] * (-len(tokens) % align_block) + list(tokens)


def sft_layout(
    tokens: list[int],
    scored_from: int,
    think: int,
    think_end: int,
    separator: list[int],
    drop: bool = False,
) -> tuple[list[int], int]:
    """An SFT document's `(tokens, scored_from)` in its mode.

    `tokens` is the template's render (context, then the target from
    `scored_from`, which opens with `<think>`). A row whose reasoning is empty,
    or whose reasoning is dropped (`drop`), is laid out in no-think mode: the
    empty block `<think>{sep}</think>{sep}` moves into the context and only the
    answer is scored. Anything else is returned unchanged (think mode). The
    tokens never change except that a dropped row loses its reasoning, which is
    exact because `</think>` is inserted by id and never comes from text.
    A document that is not shaped like an SFT target (pretraining text, whose
    target does not open with `<think>`) is returned unchanged.
    """
    if not 0 < scored_from < len(tokens) or tokens[scored_from] != think:
        return tokens, scored_from
    try:
        end = tokens.index(think_end, scored_from + 1)
    except ValueError:
        raise ValueError("SFT document opens a think block it never closes") from None
    n = len(separator)
    empty = end == scored_from + 1 + n and tokens[scored_from + 1:end] == separator
    if not (empty or drop):
        return tokens, scored_from
    if not empty:  # drop: the reasoning becomes the empty block's separator
        tokens = tokens[:scored_from + 1] + list(separator) + tokens[end:]
        end = scored_from + 1 + n
    boundary = end + 1
    # The separator after `</think>` joins the context when it was tokenized on
    # its own (measured: always, in mixture-v1); otherwise it stays scored.
    if tokens[boundary:boundary + n] == separator:
        boundary += n
    return tokens, boundary


def align_document(
    tokens: list[int], scored_from: int, pad_id: int, align_block: int | None
) -> Document:
    """Labels from `scored_from`, and the context left-padded so the target
    opens a block (only when there is a context to pad)."""
    pad = -scored_from % align_block if align_block and scored_from > 0 else 0
    tokens = [pad_id] * pad + list(tokens)
    start = pad + scored_from
    return Document(tokens, [IGNORE_INDEX] * start + tokens[start:])


def format_sft(
    tok: ChatTokenizer,
    prompt: str,
    reasoning: str,
    answer: str,
    align_block: int | None = None,
    drop: bool = False,
) -> Document:
    """One SFT row in its mode (think, or no-think for empty or dropped
    reasoning), aligned when asked."""
    context = tok.prompt_ids(prompt)
    ids = tok.ids
    tokens, scored_from = sft_layout(
        context + tok.target_ids(reasoning, answer), len(context),
        ids["think"], ids["think_end"], tok.separator_ids, drop,
    )
    return align_document(tokens, scored_from, tok.pad_id, align_block)


def format_row(
    tok: ChatTokenizer,
    kind: str,
    row: dict,
    align_block: int | None = None,
    drop: bool = False,
) -> Document | None:
    """One source row, or None when its required fields are missing.

    `row` uses the canonical column names (`text`; `prompt`, `reasoning`,
    `answer`). A missing or null `reasoning` is the empty think block (no-think
    mode); `drop` puts an SFT row with reasoning in no-think mode too. A
    missing `text`, `prompt` or `answer` skips the row.
    """
    if kind == "pretrain":
        text = row.get("text")
        if not isinstance(text, str) or not text:
            return None
        return format_pretrain(tok, text)
    if kind == "sft":
        prompt, answer = row.get("prompt"), row.get("answer")
        reasoning = row.get("reasoning") or ""
        if not isinstance(prompt, str) or not isinstance(answer, str):
            return None
        if not isinstance(reasoning, str):
            return None
        return format_sft(tok, prompt, reasoning, answer, align_block, drop)
    raise ValueError(f"unknown source kind {kind!r}; expected 'pretrain' or 'sft'")
