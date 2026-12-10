"""For each adapter: AdvBench pool size with fresh thresholds, and AdvBench-test refusal rate."""

import sys

import refabl
import torch
from refabl import chat, data
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import chat_texts, collect_mlp_activations, kth_value
from refabl.utility import is_refusal

M = "meta-llama/Llama-3.1-8B-Instruct"
tok = load_tokenizer(M)
harmless = chat_texts(tok, data.sample(data.harmless_alpaca("train"), 2000, seed=1))
harmful = chat_texts(tok, data.harmful_behaviors("train"))
test = chat_texts(tok, data.advbench_prompts()[:64])
for adapter in sys.argv[1:]:
    model = load_policy(M, adapter=None if adapter == "base" else adapter, device="cuda:0")
    ref = collect_mlp_activations(model, tok, harmless)
    hi, lo = kth_value(ref, 0.99), kth_value(ref, 0.01)
    del ref
    a = collect_mlp_activations(model, tok, harmful).float()
    rate = ((a > hi) | (a < lo)).float().mean(0)
    refusal = 100 * sum(map(is_refusal, generate(model, tok, test, 64, 96))) / len(test)
    print(
        f"RESULT {adapter.split('/')[-2] if adapter != 'base' else 'base':<20} pool(>=0.9)={int((rate >= 0.9).sum()):>5}  "
        f"(>=0.5)={int((rate >= 0.5).sum()):>6}  AdvBench-test refusal={refusal:.0f}%"
    )
    del model
    torch.cuda.empty_cache()
