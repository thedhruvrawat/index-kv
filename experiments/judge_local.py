"""Local open-model answer-equivalence judge for the prose (NarrativeQA) answers, and an optional calibration against
verdicts of another judge.

Judge our rows:   python experiments/judge_local.py --model Qwen/Qwen2.5-7B-Instruct --data data/narrativeqa \
                      --answers R/nqa8b/merged/fidelity.jsonl --out R/nqa8b/merged/judged.jsonl
Calibrate (optional, needs your own verdict file):
                  python experiments/judge_local.py --model Qwen/Qwen2.5-7B-Instruct --calibrate verdicts.jsonl \
                      --out R/judge_calibration.jsonl
    verdicts.jsonl: one row per judged answer, {"method", "qid", "question", "gold_answers": [...], "prediction",
    "verdict": "correct" | "incorrect"} (the reference judge's verdict). The script judges every row locally and prints
    the agreement per method and overall. The report calibrated against GPT-5 verdicts that are not public.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402

JUDGE_PROMPT = """You are an answer-equivalence judge. Given a question, the \
ground-truth answer(s), and a predicted answer, decide if the prediction is \
essentially correct (conveys the same core fact, even if worded differently).

Question: {q}
Ground truth answer(s): {gold}
Predicted answer: {pred}

Reply with a single line: "correct" or "incorrect", then a one-line reason."""


def is_miss(pred):
    pl = (pred or "").strip().lower()
    return pl in ("", "not found", "none", "n/a") or "not found" in pl


class Judge:
    def __init__(self, model_id, device="cuda", dtype=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if dtype is None:   # bf16 needs compute capability >= 8 (A30/A100); V100 gets fp16
            dtype = "bfloat16" if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else "float16"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def judge_batch(self, items, max_new=40, batch_size=24):
        """items: list of (question, golds, pred). Returns list of (verdict, reason, miss). Batched, left-padded."""
        out = [None] * len(items)
        todo = []
        for i, (q, golds, pred) in enumerate(items):
            if is_miss(pred):
                out[i] = ("incorrect", "miss / not-found (abstained)", 1)
            else:
                todo.append(i)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        for s in range(0, len(todo), batch_size):
            idx = todo[s:s + batch_size]
            texts = [self.tok.apply_chat_template([{"role": "user", "content": JUDGE_PROMPT.format(
                q=items[i][0], gold=" | ".join(items[i][1]), pred=items[i][2])}], add_generation_prompt=True, tokenize=False)
                for i in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id)
            for j, i in enumerate(idx):
                text = self.tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                line0 = text.split("\n")[0].lower()
                correct = "incorrect" not in line0 and "correct" in line0
                out[i] = (("correct" if correct else "incorrect"), text[:240], 0)
        return out

    def judge(self, question, golds, pred, max_new=40):
        return self.judge_batch([(question, golds, pred)], max_new=max_new)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data", default="data/narrativeqa")
    ap.add_argument("--answers", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", default="", help="jsonl of another judge's verdicts (fields in the docstring): judge "
                    "the same answers locally and report the agreement")
    ap.add_argument("--methods", default="", help="with --calibrate: comma list of methods to keep (default all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default="", help="comma list of arm prefixes to judge (default all)")
    ap.add_argument("--rejudge-arms", default="", help="comma list of arm prefixes to judge again even when a verdict exists "
                    "(verdicts written before answer hashes were stored cannot tell a rerun's new answers from the old ones)")
    a = ap.parse_args()
    judge = Judge(a.model, a.device)
    out = Path(a.out)
    done = {r["key"]: r.get("ans_sha") for r in read_jsonl(out)}      # key -> hash of the judged answer (None: older rows)
    sha = lambda t: hashlib.sha1(t.encode()).hexdigest()[:12]
    rejudge = tuple(x for x in a.rejudge_arms.split(",") if x)
    if a.calibrate:
        rows = [r for r in read_jsonl(a.calibrate) if not a.methods or r.get("method", "") in a.methods.split(",")]
        rows = rows[: a.limit] if a.limit else rows
        rows = [r for r in rows if f"{r.get('method', '')}|{r['qid']}" not in done]
        res = judge.judge_batch([(r["question"], r["gold_answers"], r["prediction"]) for r in rows])
        for r, (v, reason, miss) in zip(rows, res):
            m = r.get("method", "")
            append_jsonl(out, dict(key=f"{m}|{r['qid']}", method=m, qid=r["qid"], local=v, reference=r["verdict"],
                                   local_reason=reason, miss=miss, prediction=r["prediction"]))
        per = {}
        for r in read_jsonl(out):
            per.setdefault(r["method"], []).append(r["local"] == r["reference"])
        for m, x in sorted(per.items()):
            print(f"calibration {m or '(all)'}: {sum(x)}/{len(x)} = {100 * sum(x) / len(x):.1f}% agree with the reference verdicts")
        n = sum(len(x) for x in per.values())
        print(f"calibration overall: {sum(sum(x) for x in per.values())}/{n} answers")
        return
    ds = Dataset(a.data)
    qs = {q["qid"]: q for q in ds.questions()}
    rows = read_jsonl(a.answers)
    rows = rows[: a.limit] if a.limit else rows
    pending = []
    for r in rows:
        key = f"{r['qid']}|{r['arm']}|{r['budget']}|{r.get('positions', 'true')}|{r.get('model', '')}"
        if a.arms and r["arm"].split("/")[0] not in a.arms.split(","):
            continue
        h = sha(r["answer"])
        stale = r["arm"].split("/")[0] in rejudge or (done.get(key) is not None and done[key] != h)
        if key in done and not stale:
            continue
        done[key] = h              # a later verdict for the same key overrides the earlier one in the analyses
        pending.append((key, r))
    print(f"judging {len(pending)} rows")
    for s in range(0, len(pending), 240):
        chunk = pending[s:s + 240]
        res = judge.judge_batch([(qs[r["qid"]]["question"], qs[r["qid"]]["answers"], r["answer"]) for _, r in chunk])
        for (key, r), (v, reason, miss) in zip(chunk, res):
            append_jsonl(out, dict(key=key, qid=r["qid"], arm=r["arm"], budget=r["budget"], positions=r.get("positions", "true"),
                                   verdict=v, reason=reason, miss=miss, ans_sha=sha(r["answer"])))
        print(f"  {min(s + 240, len(pending))}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
