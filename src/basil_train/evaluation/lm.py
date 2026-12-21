"""`DuoLM`: lm-evaluation-harness's model interface over this repo's decoder.

Generation: lm-eval hands over each task's RAW prompt (its chat template
is off, few-shot examples are inside the prompt text); the prompt is formatted
exactly as training formatted SFT rows -- `DuoInference.build_prompt(think=...)`:
ChatML user turn, block alignment, think / no-think pre-fill -- then decoded with
the [inference] settings, stopping at `<|im_end|>` or the budget: by
`duo.engine.DecodeEngine` (`engine = true`, every request of the job queued at
once over `batch_size` slots) or by the reference `duo.sampler`, `batch_size`
at a time. The task's stop strings cut only the answer (`evaluation.output.finalize`)
and the full output is returned.

Multiple choice: `loglikelihood` is a Monte-Carlo estimate of the DUO ELBO
(`duo.likelihood.ElboScorer`, `inference.elbo_samples` samples per option), on
lm-eval's raw context and continuation -- no chat template, as these tasks are
run -- tokenized as lm-eval's own HF backend splits them; or, with
`inference.elbo_format = "chat"`, each option as a no-think SFT row
(`_chat_pair`). `loglikelihood_rolling` (perplexity tasks) is not supported.
"""

from __future__ import annotations

import torch
from lm_eval.api.model import LM
from tqdm import tqdm

from basil_train.duo.packing import IGNORE_INDEX
from basil_train.evaluation.config import EvalConfig
from basil_train.evaluation.output import finalize


class DuoLM(LM):
    def __init__(self, cfg: EvalConfig, device: str = "cuda"):
        super().__init__()
        from basil_train.duo.inference import DuoInference, load_model, load_run_config, load_tokenizer
        from basil_train.titan.components.checkpoint import resolve_checkpoint_folder

        self.cfg = cfg
        run_config = load_run_config(cfg.model.run)
        self.tokenizer = load_tokenizer(run_config)
        checkpoint = cfg.model.checkpoint or resolve_checkpoint_folder(
            run_config.checkpoint.folder, run_config.job.dump_folder
        )
        overrides = {}
        if cfg.inference.loops is not None:
            overrides["loop_inference_loops"] = int(cfg.inference.loops)
        model, self.resolved_checkpoint = load_model(
            checkpoint, run_config, tokenizer=self.tokenizer, step=cfg.model.step,
            device=device, weights=cfg.model.weights, **overrides,
        )
        self.inference = DuoInference(model, self.tokenizer, device=device)
        self.inference_loops = int(model.backbone.inference_loops)
        # Built on first use: the engine casts the model's Linear weights to
        # bf16, which generation does not notice and the likelihood path's
        # training kernel need not see.
        self.engine = None
        self._scorer = None
        self._loaded = True
        self.records: list[dict] = []
        self._progress = None

    def _ensure_engine(self):
        if (getattr(self, "engine", None) is None and getattr(self, "_loaded", False)
                and self.cfg.inference.engine):
            from basil_train.duo.engine import DecodeEngine

            self.engine = DecodeEngine(
                self.inference, max_batch=self.cfg.inference.batch_size,
                cuda_graphs=self.inference.device.type == "cuda",
            )

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """lm-eval's HF split: trailing whitespace moves from the context to the
        continuation, the pair is encoded whole, and the continuation is what
        follows the context's own encoding."""
        spaces = len(context) - len(context.rstrip())
        if spaces:
            continuation = context[-spaces:] + continuation
            context = context[:-spaces]
        whole = self.tokenizer.encode_text(context + continuation)
        context_ids = self.tokenizer.encode_text(context) if context else []
        return context_ids, whole[len(context_ids):]

    def _chat_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """The option as a no-think SFT row (`format_sft`, empty reasoning):
        the context as the user turn, without lm-eval's "Question:" prefix and
        trailing "Answer:" cue, the option as the answer; the context is
        left-padded so the answer opens a block, and the scored part is the
        answer plus `<|im_end|>`, as SFT scored it."""
        from basil_train.duo.data.formatting import format_sft

        prompt = context.strip()
        if prompt.startswith("Question:"):
            prompt = prompt[len("Question:"):].lstrip()
        if prompt.endswith("Answer:"):
            prompt = prompt[:-len("Answer:")].rstrip()
        doc = format_sft(self.tokenizer, prompt, "", continuation.strip(),
                         self.inference.align_block)
        start = next(i for i, label in enumerate(doc.labels) if label != IGNORE_INDEX)
        return doc.tokens[:start], doc.tokens[start:]

    # ---- lm-eval interface ----

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        if not requests:
            return []
        if getattr(self, "_scorer", None) is None:
            from basil_train.duo.likelihood import ElboScorer

            inf = self.cfg.inference
            self._scorer = ElboScorer(
                self.inference.model, pad_id=self.inference.pad_id,
                samples=inf.elbo_samples, batch_tokens=inf.elbo_batch_tokens,
                device=self.inference.device,
            )
        chat = self.cfg.inference.elbo_format == "chat"
        encode = self._chat_pair if chat else self._encode_pair
        pairs = [encode(*r.args) for r in requests]
        torch.manual_seed(self.cfg.inference.seed)
        bar = tqdm(total=len(pairs), desc="loglikelihood", disable=disable_tqdm)
        scores = self._scorer.score(pairs, progress=bar.update)
        bar.close()
        # Greedy-ness has no meaning without a token-by-token likelihood.
        return [(score, False) for score in scores]

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError(
            "loglikelihood_rolling (perplexity tasks) is not supported; multiple-choice "
            "loglikelihood is (see loglikelihood)")

    def generate_until(self, requests, disable_tqdm: bool = False):
        inf = self.cfg.inference
        self._ensure_engine()
        engine = getattr(self, "engine", None)
        # The engine takes every request at once and keeps its slots full,
        # reporting each request as it finishes; the sampler goes batch by batch.
        step = max(1, len(requests)) if engine is not None else inf.batch_size
        outputs: list[str] = []
        capped = 0
        bar = tqdm(total=len(requests), desc="generate", disable=disable_tqdm)
        self._progress = bar.update if engine is not None else None
        for start in range(0, len(requests), step):
            batch = requests[start:start + step]
            contexts = [r.args[0] for r in batch]
            kwargs = [dict(r.args[1]) if len(r.args) > 1 else {} for r in batch]
            prompts = [
                self.inference.build_prompt(c, inf.max_new_tokens, think=inf.think)
                for c in contexts
            ]
            torch.manual_seed(inf.seed + start)
            answers = self._decode(prompts)
            forced = set(engine.forced_close) if engine is not None else set()
            passes = list(engine.passes) if engine is not None else None
            capped += sum(len(a) >= inf.max_new_tokens for a in answers)
            for index, (context, kw, prompt, answer) in enumerate(
                    zip(contexts, kwargs, prompts, answers)):
                generated = self.tokenizer.decode(list(answer), skip_special_tokens=False)
                until = kw.get("until")
                if isinstance(until, str):
                    until = [until]
                output = finalize(generated, inf.think, until)
                outputs.append(output)
                self.records.append({
                    "context": context,
                    "formatted_prompt": self.tokenizer.decode(prompt, skip_special_tokens=False),
                    "generated_tokens": len(answer),
                    "think_forced_close": index in forced if inf.think_budget else None,
                    "denoising_passes": passes[index][0] if passes else None,
                    "blocks": passes[index][1] if passes else None,
                    "output": output,
                })
            if engine is None:
                bar.update(len(batch))
            bar.set_postfix(capped=capped, think_closed=len(forced))
        bar.close()
        return outputs

    def _decode(self, prompts: list[list[int]]) -> list[list[int]]:
        from basil_train.duo import sampler

        inf = self.cfg.inference
        if self.engine is not None:
            common = dict(
                max_new_tokens=inf.max_new_tokens, temperature=inf.temperature,
                top_p=inf.top_p, think_budget=inf.think_budget or None,
                progress=self._progress,
            )
            if inf.decoder == "entropy":
                del common["temperature"]  # its own tau schedule; top_p applies
                return self.engine.generate_entropy(
                    prompts, max_passes=inf.max_passes or None, budget=inf.entropy_budget,
                    stop_entropy=inf.stop_entropy, tau_max=inf.tau_max, tau_min=inf.tau_min,
                    noise_level=inf.noise_level, **common)
            if inf.decoder == "ancestral":
                return self.engine.generate(
                    prompts, steps_per_block=inf.steps_per_block, **common)
            repetition = None
            if inf.dry_multiplier:
                from basil_train.duo.engine import RepetitionPenalty

                repetition = RepetitionPenalty(
                    multiplier=inf.dry_multiplier, base=inf.dry_base,
                    allowed_length=inf.dry_allowed_length, window=inf.dry_window)
            return self.engine.generate_l2r(
                prompts, score=inf.score, commit_k=inf.commit_k, repetition=repetition,
                **common)
        if inf.decoder == "ancestral":
            return sampler.generate(
                self.inference, prompts, max_new_tokens=inf.max_new_tokens,
                steps_per_block=inf.steps_per_block,
                temperature=inf.temperature,
                top_p=inf.top_p,
            )
        return sampler.generate_l2r(
            self.inference, prompts, max_new_tokens=inf.max_new_tokens,
            score=inf.score, commit_k=inf.commit_k,
            temperature=inf.temperature, top_p=inf.top_p,
        )
