"""Per-token loss weights: a token mean, or a mean of per-document means."""

import torch


def token_weights(valid, doc_index, reduction):
    """Weights making a loss a token mean or a mean of document means.

    The dense document index is passed in because callers often reuse it for
    multiple objectives with different validity masks. The document buffer is
    sized at the static token-count upper bound, avoiding a device sync for
    ``doc_index.max().item()`` in every training step.
    """
    if reduction == "token":
        return valid.float() / valid.sum().clamp(min=1)
    if reduction != "document":
        raise ValueError(f"unknown loss reduction {reduction!r}")

    flat_index = doc_index.reshape(-1)
    flat_valid = valid.reshape(-1).float()
    per_doc = torch.zeros(
        flat_index.numel(), device=valid.device, dtype=torch.float32
    )
    per_doc.scatter_add_(0, flat_index, flat_valid)
    scored_docs = (per_doc > 0).sum().clamp(min=1)
    denom = per_doc.clamp(min=1).gather(0, flat_index)
    return (flat_valid / denom / scored_docs).view_as(valid)
