"""Build the random-weight tiny Llama that tests/test_mechanics.py runs on (outputs are meaningless; the tests only
check mechanics: replay exactness, store round trip, sparse == full at full budget, probes, Quest, re-rotation).
The tokenizer and chat template come from Qwen/Qwen2.5-Coder-0.5B-Instruct (Apache-2.0).

    .venv/bin/python scripts/make_tiny_model.py --out models/tiny-llama
"""
import argparse

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/tiny-llama")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=256, intermediate_size=512, num_hidden_layers=4,
                      num_attention_heads=8, num_key_value_heads=2, head_dim=32, max_position_embeddings=131072,
                      rope_theta=500000.0, rms_norm_eps=1e-6, tie_word_embeddings=False,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = LlamaForCausalLM(cfg).to(torch.float32)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("tiny model written to", a.out, sum(p.numel() for p in model.parameters()), "parameters")


if __name__ == "__main__":
    main()
