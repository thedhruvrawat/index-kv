"""Greedy decoding over an explicit (possibly sparse) cache with explicit positions, plus scoring helpers."""
import time

import torch


@torch.inference_mode()
def greedy(model, cache, q_ids, start_pos, max_new=48, stop=(), want_first_logits=False):
    dev = next(model.parameters()).device
    t0 = time.perf_counter()
    x = torch.tensor([q_ids], device=dev)
    pos = torch.arange(start_pos, start_pos + len(q_ids), device=dev)[None]
    out = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    logits = out.logits[:, -1].float()
    first = logits[0].cpu().clone() if want_first_logits else None
    t_first = time.perf_counter() - t0
    gen, p, logprobs = [], start_pos + len(q_ids), []
    stop = set(stop)
    t1 = time.perf_counter()
    for _ in range(max_new):
        nxt = int(logits.argmax(-1))
        if nxt in stop:
            break
        logprobs.append(float(torch.log_softmax(logits, -1)[0, nxt]))
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device=dev), position_ids=torch.tensor([[p]], device=dev),
                    past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
        p += 1
    t_dec = time.perf_counter() - t1
    timing = dict(question_prefill_s=round(t_first, 4), decode_s=round(t_dec, 4), n_new=len(gen),
                  decode_s_per_token=round(t_dec / max(1, len(gen)), 4))
    return gen, timing, logprobs, first


@torch.inference_mode()
def teacher_forced_logprob(model, cache, q_ids, answer_ids, start_pos):
    """Sum and mean log-prob of `answer_ids` given the cache + question (one forward pass)."""
    dev = next(model.parameters()).device
    ids = list(q_ids) + list(answer_ids)
    x = torch.tensor([ids], device=dev)
    pos = torch.arange(start_pos, start_pos + len(ids), device=dev)[None]
    out = model(input_ids=x, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=len(answer_ids) + 1)
    lp = torch.log_softmax(out.logits[0, :-1].float(), -1)   # predictions for each answer token
    tgt = torch.tensor(answer_ids, device=dev)
    tok_lp = lp[torch.arange(len(answer_ids), device=dev), tgt]
    return float(tok_lp.sum()), float(tok_lp.mean())


@torch.inference_mode()
def reference_generate(model, full_ids, max_new=48, stop=()):
    """Ordinary full-context inference through HF generate(): ground truth for the replay check."""
    dev = next(model.parameters()).device
    x = torch.tensor([full_ids], device=dev)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new,
                         do_sample=False, eos_token_id=list(stop) or None,
                         pad_token_id=list(stop)[0] if stop else None)
    gen = out[0, len(full_ids):].tolist()
    while gen and gen[-1] in set(stop):
        gen.pop()
    return gen


def kl_from_logits(p_logits, q_logits):
    """KL(P || Q) for two logit vectors (first-token distributions)."""
    p = torch.log_softmax(p_logits.float(), -1)
    q = torch.log_softmax(q_logits.float(), -1)
    return float((p.exp() * (p - q)).sum())
