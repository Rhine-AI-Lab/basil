"""Memory-efficient Triton implementation of the DUO loss.

Vendored from the diff-gemma-algo-update branch's DiffusionGemma work
(`usdm/ops/duo_loss.py`), with one addition: `fused_linear_duo_loss` takes an
optional output-projection `bias`. DiffusionGemma's decoder reuses a tied,
bias-free embedding table as its output projection; `models.dit.DIT`'s
`DDiTFinalLayer.linear` is untied and carries a (zero-initialized but
trainable) bias, so the fused kernel has to account for it or silently drop
its gradient.

Second addition for duo-titan: `fused_linear_duo_loss` takes optional
`token_weights`. Packed-row token or document weighting has to happen inside
the autograd Function -- see the note on its signature.

Removed in this port: the logit softcap and the `low_var` estimator (which
dropped the `V (1/xbar - 1/y_xt)` term). Neither was on the trained path; the
kernels below compute the full ELBO only.
"""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
  import triton
  import triton.language as tl
except ImportError:  # pragma: no cover - exercised by the runtime fallback
  triton = None
  tl = None


_LINEAR_LOGITS_BUDGET_BYTES = 4096 * 1024 * 1024


def triton_is_available():
  return triton is not None


if triton is not None:
  _CONFIGS = [
    triton.Config({'BLOCK_V': 256}, num_warps=4),
    triton.Config({'BLOCK_V': 256}, num_warps=8),
    triton.Config({'BLOCK_V': 512}, num_warps=4),
    triton.Config({'BLOCK_V': 512}, num_warps=8),
    triton.Config({'BLOCK_V': 1024}, num_warps=4),
    triton.Config({'BLOCK_V': 1024}, num_warps=8),
    triton.Config({'BLOCK_V': 2048}, num_warps=8),
  ]

  @triton.autotune(configs=_CONFIGS, key=['vocab_size'])
  @triton.jit
  def _duo_loss_forward(
      logits, xt, x0, alpha, dalpha, valid,
      losses, log_norms, sum_qs, q_xts, q_x0s, inv_y_xts,
      vocab_size: tl.constexpr, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    is_valid = tl.load(valid + row).to(tl.int1)

    running_max = -float('inf')
    running_sum = 0.0
    for start in tl.range(0, vocab_size, BLOCK_V):
      cols = start + tl.arange(0, BLOCK_V)
      mask = cols < vocab_size
      z = tl.load(logits + row * vocab_size + cols, mask=mask,
                  other=-float('inf')).to(tl.float32)
      block_max = tl.max(z, axis=0)
      new_max = tl.maximum(running_max, block_max)
      running_sum = (
        running_sum * tl.exp(running_max - new_max)
        + tl.sum(tl.exp(z - new_max), axis=0))
      running_max = new_max
    log_norm = running_max + tl.log(running_sum)

    a = tl.load(alpha + row).to(tl.float32)
    da = tl.load(dalpha + row).to(tl.float32)
    one_minus_a = 1.0 - a
    va = vocab_size * a
    sum_log_y = 0.0
    sum_q = 0.0
    for start in tl.range(0, vocab_size, BLOCK_V):
      cols = start + tl.arange(0, BLOCK_V)
      mask = cols < vocab_size
      z = tl.load(logits + row * vocab_size + cols, mask=mask,
                  other=-float('inf')).to(tl.float32)
      p = tl.exp(z - log_norm)
      y = one_minus_a + va * p
      sum_log_y += tl.sum(tl.where(mask, tl.log(y), 0.0), axis=0)
      sum_q += tl.sum(tl.where(mask, va * p / y, 0.0), axis=0)

    xt_i = tl.load(xt + row)
    x0_i = tl.load(x0 + row)
    p_xt = tl.exp(tl.load(logits + row * vocab_size + xt_i).to(
      tl.float32) - log_norm)
    p_x0 = tl.exp(tl.load(logits + row * vocab_size + x0_i).to(
      tl.float32) - log_norm)
    y_xt = one_minus_a + va * p_xt
    y_x0 = one_minus_a + va * p_x0
    inv_y_xt = 1.0 / y_xt
    q_xt = va * p_xt * inv_y_xt
    q_x0 = va * p_x0 / y_x0

    equal = (xt_i == x0_i).to(tl.float32)
    not_equal = 1.0 - equal
    xbar_xt = one_minus_a + va * equal
    coeff = da / va
    term1 = vocab_size * (1.0 / xbar_xt - inv_y_xt)
    const = one_minus_a / (va + one_minus_a)
    term2_coef = equal * const + not_equal
    term2_offset = (
      (vocab_size - 1.0) * const * equal
      - not_equal / const) * tl.log(const)
    term2_theta = -term2_coef * (
      sum_log_y - vocab_size * tl.log(y_xt))
    term2_theta -= va / one_minus_a * (
      tl.log(y_x0) - tl.log(y_xt)) * not_equal
    loss = coeff * (term1 - term2_theta - term2_offset)

    tl.store(losses + row, tl.where(is_valid, loss, 0.0))
    tl.store(log_norms + row, log_norm)
    tl.store(sum_qs + row, sum_q)
    tl.store(q_xts + row, q_xt)
    tl.store(q_x0s + row, q_x0)
    tl.store(inv_y_xts + row, inv_y_xt)


  # `grad_logits` may alias `logits` -- see `_duo_loss_and_grad`. The loop below
  # reads a block before storing to it, so the aliasing itself is safe, but
  # autotune benchmarks each config by replaying the kernel on the same buffers.
  # Without `restore_value`, every replay after the first would read gradients
  # as if they were logits and the tuning call would return a wrong result.
  # Calls after tuning is cached would look correct, making it a first-call-only
  # bug.
  @triton.autotune(configs=_CONFIGS, key=['vocab_size'],
                   restore_value=['logits'])
  @triton.jit
  def _duo_loss_backward(
      logits, xt, x0, alpha, dalpha, valid, grad_losses,
      log_norms, sum_qs, q_xts, q_x0s, inv_y_xts, grad_logits,
      vocab_size: tl.constexpr, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    is_valid = tl.load(valid + row).to(tl.int1)
    a = tl.load(alpha + row).to(tl.float32)
    da = tl.load(dalpha + row).to(tl.float32)
    va = vocab_size * a
    one_minus_a = 1.0 - a
    coeff = da / va
    xt_i = tl.load(xt + row)
    x0_i = tl.load(x0 + row)
    equal = (xt_i == x0_i).to(tl.float32)
    not_equal = 1.0 - equal
    const = one_minus_a / (va + one_minus_a)
    term2_coef = equal * const + not_equal
    ratio = va / one_minus_a

    base_w = coeff * term2_coef
    xt_delta = coeff * (-term2_coef * vocab_size - ratio * not_equal)
    xt_delta += coeff * vocab_size * tl.load(inv_y_xts + row)
    x0_delta = coeff * ratio * not_equal
    sum_qw = (
      base_w * tl.load(sum_qs + row)
      + xt_delta * tl.load(q_xts + row)
      + x0_delta * tl.load(q_x0s + row))
    upstream = tl.load(grad_losses + row).to(tl.float32)
    log_norm = tl.load(log_norms + row)

    for start in tl.range(0, vocab_size, BLOCK_V):
      cols = start + tl.arange(0, BLOCK_V)
      mask = cols < vocab_size
      z = tl.load(logits + row * vocab_size + cols, mask=mask,
                  other=-float('inf')).to(tl.float32)
      p = tl.exp(z - log_norm)
      y = one_minus_a + va * p
      q = va * p / y
      w = base_w
      w += tl.where(cols == xt_i, xt_delta, 0.0)
      w += tl.where(cols == x0_i, x0_delta, 0.0)
      grad = upstream * (q * w - p * sum_qw)
      # Masked on the stored value, not on `upstream`: a masked row at
      # alpha = 1 computes inf/NaN above, and 0 * inf is still NaN.
      grad = tl.where(is_valid, grad, 0.0)
      tl.store(grad_logits + row * vocab_size + cols, grad, mask=mask)


def _duo_loss_and_grad(
    logits, xt, x0, alpha, dalpha, grad_losses=None, in_place=False):
  """Run both Triton stages with optional per-row upstream gradients.

  With `in_place`, the gradient is written *into* `logits` and the returned
  tensor aliases it. The forward stage has finished reading by then and the
  backward stage reads each block before overwriting it, so no value is lost --
  at vocab 65,536 it is the difference
  between one chunk of logits in flight and two. `logits` is destroyed, so the
  caller must have no further use for it.
  """
  rows, vocab_size = logits.shape
  valid = torch.ones(rows, device=logits.device, dtype=torch.bool)
  outputs = [torch.empty(rows, device=logits.device, dtype=torch.float32)
             for _ in range(6)]
  _duo_loss_forward[(rows,)](
    logits, xt, x0, alpha, dalpha, valid, *outputs, vocab_size=vocab_size)
  losses, log_norms, sum_qs, q_xts, q_x0s, inv_y_xts = outputs
  grad_logits = logits if in_place else torch.empty_like(logits)
  if grad_losses is None:
    grad_losses = torch.ones(
      rows, device=logits.device, dtype=torch.float32)
  else:
    grad_losses = grad_losses.reshape(-1).contiguous().float()
  _duo_loss_backward[(rows,)](
    logits, xt, x0, alpha, dalpha, valid, grad_losses, log_norms, sum_qs,
    q_xts, q_x0s, inv_y_xts, grad_logits, vocab_size=vocab_size)
  return losses, grad_logits


class _TritonDUOLoss(torch.autograd.Function):
  @staticmethod
  def forward(ctx, logits, xt, x0, alpha, dalpha, valid):
    if logits.device.type != 'cuda':
      raise RuntimeError('Triton DUO loss requires CUDA logits')
    if logits.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
      raise RuntimeError(
        'Triton DUO loss requires float16, bfloat16, or float32 logits')
    if logits.stride(-1) != 1:
      raise RuntimeError('Triton DUO loss requires contiguous vocabulary rows')
    if alpha.requires_grad or dalpha.requires_grad:
      raise RuntimeError('Triton DUO loss does not differentiate noise levels')

    shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    logits_2d = logits.reshape(-1, vocab_size)
    xt_1d = xt.expand(shape).reshape(-1).contiguous()
    x0_1d = x0.expand(shape).reshape(-1).contiguous()
    alpha_1d = alpha.expand(shape).reshape(-1).contiguous()
    dalpha_1d = dalpha.expand(shape).reshape(-1).contiguous()
    valid_1d = valid.expand(shape).reshape(-1).contiguous()
    rows = logits_2d.shape[0]
    outputs = [torch.empty(rows, device=logits.device, dtype=torch.float32)
               for _ in range(6)]
    _duo_loss_forward[(rows,)](
      logits_2d, xt_1d, x0_1d, alpha_1d, dalpha_1d, valid_1d,
      *outputs, vocab_size=vocab_size)
    losses, log_norms, sum_qs, q_xts, q_x0s, inv_y_xts = outputs
    ctx.save_for_backward(
      logits_2d, xt_1d, x0_1d, alpha_1d, dalpha_1d, valid_1d,
      log_norms, sum_qs, q_xts, q_x0s, inv_y_xts)
    ctx.logits_shape = logits.shape
    return losses.reshape(shape)

  @staticmethod
  def backward(ctx, grad_losses):
    (logits, xt, x0, alpha, dalpha, valid, log_norms, sum_qs,
     q_xts, q_x0s, inv_y_xts) = ctx.saved_tensors
    vocab_size = logits.shape[-1]
    grad_logits = torch.empty_like(logits)
    _duo_loss_backward[(logits.shape[0],)](
      logits, xt, x0, alpha, dalpha, valid,
      grad_losses.reshape(-1).contiguous(), log_norms, sum_qs, q_xts,
      q_x0s, inv_y_xts, grad_logits, vocab_size=vocab_size)
    return (grad_logits.reshape(ctx.logits_shape), None, None, None, None,
            None)


def triton_duo_loss(logits, xt, x0, alpha, dalpha, valid):
  """Return per-token DUO losses without full-vocabulary intermediates."""
  if triton is None:
    raise RuntimeError('Triton is not installed')
  return _TritonDUOLoss.apply(logits, xt, x0, alpha, dalpha, valid)


def _linear_chunk_rows(num_rows, vocab_size, itemsize=4):
  """Rows per chunk so one chunk of logits fits the budget.

  `itemsize` is the logits element size. The projection now runs in the
  activation dtype (see `_projection_dtype`), so a bf16 run fits twice the rows
  of the fp32 one this budget was written for.
  """
  rows = max(_LINEAR_LOGITS_BUDGET_BYTES // (vocab_size * itemsize), 1)
  if rows >= 128:
    rows = max((rows // 128) * 128, 128)
  return min(num_rows, rows)


def _projection_dtype(hidden, weight):
  """The dtype to run the output projection in.

  DiffusionGemma forced this to fp32 to match `GemmaEmbedding.decode`, and the
  cost is severe here: at vocab 65,536 the projection, its input gradient and
  its weight gradient are three GEMMs that dominate the head, and fp32 gives up
  the tensor cores entirely -- measured 4x slower than bf16 on consumer silicon
  and worse on datacentre parts, where fp32 has no fast path at all. It also
  doubles the logits chunk, which is what the memory budget is spent on.

  The kernels never needed it: every one of them loads logits with
  `.to(tl.float32)` and does all of its arithmetic in fp32 regardless, so the
  only thing fp32 logits buy is the rounding of the projection's own output.
  Measured over a 65,536-vocabulary row, bf16 logits move the DUO loss by 3.5e-3
  relative at worst and leave the logit gradient at cosine similarity 0.9999988
  -- far inside the noise of a bf16 run.

  Promoting to the wider of the two inputs keeps the fp32 callers (the unit
  tests, and any CPU-side reference comparison) bit-for-bit where they were.
  """
  return torch.promote_types(hidden.dtype, weight.dtype)


class _FusedLinearDUOLoss(torch.autograd.Function):
  """Chunk final projection and DUO while retaining only parameter grads."""

  @staticmethod
  def forward(ctx, hidden, weight, bias, xt, x0, alpha, dalpha, valid,
              token_weights):
    if triton is None:
      raise RuntimeError('Triton is not installed')
    if hidden.device.type != 'cuda' or weight.device.type != 'cuda':
      raise RuntimeError('fused linear DUO loss requires CUDA tensors')
    if hidden.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
      raise RuntimeError('unsupported hidden dtype')
    if weight.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
      raise RuntimeError('unsupported output weight dtype')
    if bias is not None and bias.device.type != 'cuda':
      raise RuntimeError('fused linear DUO loss requires CUDA tensors')
    shape = hidden.shape[:-1]
    hidden_size = hidden.shape[-1]
    vocab_size = weight.shape[0]
    if weight.shape[1] != hidden_size:
      raise RuntimeError('hidden and output weight dimensions do not match')
    if bias is not None and bias.shape != (vocab_size,):
      raise RuntimeError('output bias must have shape (vocab_size,)')
    hidden_2d = hidden.reshape(-1, hidden_size)
    valid_1d = valid.expand(shape).reshape(-1).bool()
    valid_rows = valid_1d.nonzero(as_tuple=False).flatten()
    losses = torch.zeros(
      hidden_2d.shape[0], device=hidden.device, dtype=torch.float32)
    hidden_grad = torch.zeros_like(hidden_2d)
    # Parameter gradients accumulate across chunks, so they are kept in fp32 and
    # cast back in the backward. This costs exactly what the fp32 copy of the
    # projection weight used to, and stops a many-chunk run from rounding every
    # partial sum into bf16.
    weight_grad = torch.zeros(weight.shape, device=weight.device,
                              dtype=torch.float32)
    bias_grad = (
      torch.zeros(bias.shape, device=bias.device, dtype=torch.float32)
      if bias is not None else None)

    if valid_rows.numel() != 0:
      selected_hidden = hidden_2d.index_select(0, valid_rows)
      xt_1d = xt.expand(shape).reshape(-1).index_select(0, valid_rows)
      x0_1d = x0.expand(shape).reshape(-1).index_select(0, valid_rows)
      alpha_1d = alpha.expand(shape).reshape(-1).index_select(0, valid_rows)
      dalpha_1d = dalpha.expand(shape).reshape(-1).index_select(0, valid_rows)
      if token_weights is None:
        weights_1d = None
      else:
        weights_1d = (token_weights.expand(shape).reshape(-1)
                      .index_select(0, valid_rows).float())
      compute_dtype = _projection_dtype(hidden, weight)
      chunk_rows = _linear_chunk_rows(
        valid_rows.numel(), vocab_size,
        itemsize=torch.empty((), dtype=compute_dtype).element_size())
      projection_weight = weight.detach().to(compute_dtype)
      projection_bias = (
        bias.detach().to(compute_dtype) if bias is not None else None)
      for start in range(0, valid_rows.numel(), chunk_rows):
        end = min(start + chunk_rows, valid_rows.numel())
        hidden_chunk = selected_hidden[start:end].to(compute_dtype)
        logits = F.linear(hidden_chunk, projection_weight, projection_bias)
        w = None if weights_1d is None else weights_1d[start:end]
        # The logits are not read again, so the gradient overwrites them.
        chunk_losses, grad_logits = _duo_loss_and_grad(
          logits, xt_1d[start:end], x0_1d[start:end],
          alpha_1d[start:end], dalpha_1d[start:end],
          grad_losses=w, in_place=True)
        if w is not None:
          # The vocabulary-sized gradient was weighted inside Triton. Only the
          # row-sized metric values remain to scale here.
          chunk_losses.mul_(w)
        grad_hidden = torch.mm(grad_logits, projection_weight).to(hidden.dtype)
        grad_weight = torch.mm(grad_logits.t(), hidden_chunk)
        rows = valid_rows[start:end]
        losses.index_copy_(0, rows, chunk_losses.detach())
        hidden_grad.index_copy_(0, rows, grad_hidden)
        weight_grad.add_(grad_weight)
        if bias_grad is not None:
          bias_grad.add_(grad_logits.sum(0))

    ctx.save_for_backward(hidden_grad, weight_grad)
    ctx.bias_grad = bias_grad
    ctx.hidden_shape = hidden.shape
    # Autograd requires a parameter's gradient to match the parameter's dtype,
    # so the fp32 accumulators are cast back on the way out.
    ctx.weight_dtype = weight.dtype
    ctx.bias_dtype = None if bias is None else bias.dtype
    losses = losses.reshape(shape)
    ctx.mark_non_differentiable(losses)
    return losses.sum(), losses

  @staticmethod
  @once_differentiable
  def backward(ctx, grad_loss_sum, _grad_losses):
    hidden_grad, weight_grad = ctx.saved_tensors
    bias_grad = ctx.bias_grad
    return (hidden_grad.reshape(ctx.hidden_shape) * grad_loss_sum,
            (weight_grad * grad_loss_sum).to(ctx.weight_dtype),
            None if bias_grad is None
            else (bias_grad * grad_loss_sum).to(ctx.bias_dtype),
            None, None, None, None, None, None)


def fused_linear_duo_loss(
    hidden, weight, bias, xt, x0, alpha, dalpha, valid, token_weights=None):
  """Return differentiable summed DUO and detached per-token metrics.

  `token_weights` broadcasts against `valid` and scales each token's
  contribution inside the differentiable graph. Passing `None` reproduces the
  unweighted sum exactly. Aggregating per document rather than per row needs
  this: the backward multiplies every gradient by a single scalar, so a
  weighting applied to the returned sum would not reach the parameters.

  `bias` may be `None` for a bias-free output projection (e.g. a tied
  embedding table); pass the projection's real bias otherwise so its
  gradient isn't silently dropped.
  """
  return _FusedLinearDUOLoss.apply(
    hidden, weight, bias, xt, x0, alpha, dalpha, valid, token_weights)


def pytorch_duo_loss(logits, xt, x0, alpha, dalpha, valid):
  """Exact pure-PyTorch DUO ELBO fallback (fp32, matches `_duo_loss_forward` on CPU/CUDA)."""
  shape = logits.shape[:-1]
  vocab_size = logits.shape[-1]
  z = logits.reshape(-1, vocab_size).float()
  xt_1d = xt.expand(shape).reshape(-1).long()
  x0_1d = x0.expand(shape).reshape(-1).long()
  a = alpha.expand(shape).reshape(-1).float()
  da = dalpha.expand(shape).reshape(-1).float()
  v = valid.expand(shape).reshape(-1).bool()

  p = torch.softmax(z, dim=-1)
  one_minus_a = (1.0 - a).unsqueeze(-1)
  va = (vocab_size * a).unsqueeze(-1)
  y = one_minus_a + va * p

  sum_log_y = torch.log(y.clamp_min(1e-30)).sum(dim=-1)
  y_xt = y.gather(-1, xt_1d.unsqueeze(-1)).squeeze(-1)
  y_x0 = y.gather(-1, x0_1d.unsqueeze(-1)).squeeze(-1)

  equal = (xt_1d == x0_1d).float()
  not_equal = 1.0 - equal
  a_1d = a
  oma = 1.0 - a_1d
  va_1d = vocab_size * a_1d
  xbar_xt = oma + va_1d * equal
  coeff = da / va_1d.clamp_min(1e-30)

  term1 = vocab_size * (1.0 / xbar_xt.clamp_min(1e-30) - 1.0 / y_xt.clamp_min(1e-30))
  const = oma / (va_1d + oma).clamp_min(1e-30)
  term2_coef = equal * const + not_equal
  term2_offset = ((vocab_size - 1.0) * const * equal - not_equal / const.clamp_min(1e-30)) * torch.log(const.clamp_min(1e-30))
  term2_theta = -term2_coef * (sum_log_y - vocab_size * torch.log(y_xt.clamp_min(1e-30)))
  term2_theta = term2_theta - (va_1d / oma.clamp_min(1e-30)) * (torch.log(y_x0.clamp_min(1e-30)) - torch.log(y_xt.clamp_min(1e-30))) * not_equal
  loss = coeff * (term1 - term2_theta - term2_offset)
  loss = torch.where(v, loss, torch.zeros_like(loss))
  return loss.reshape(shape)


def duo_loss(logits, xt, x0, alpha, dalpha, valid):
  """Compute per-token DUO ELBO: uses fused Triton kernel on CUDA, pure-PyTorch fallback on CPU."""
  if logits.device.type == 'cuda' and triton_is_available():
    return triton_duo_loss(logits, xt, x0, alpha, dalpha, valid)
  return pytorch_duo_loss(logits, xt, x0, alpha, dalpha, valid)
