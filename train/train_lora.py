"""
Train small LoRA adapters for Qwen2.5-0.5B-Instruct (for experiment E13).

For each style (pirate, formal, kid) it trains an adapter on
bench/data/lora_<style>.jsonl  (question -> styled answer) and saves it to
adapters/<style>/  in the standard PEFT format that vLLM can load.

What LoRA trains: for 7 weight matrices in every layer (q, k, v, o, gate, up, down)
it adds two small matrices A (rank 16 x input) and B (output x rank 16).
The base model's weights stay frozen; only A and B learn.

Needs: the GPU free (STOP the vLLM server first), and peft:  uv pip install peft
Run:   python train/train_lora.py          (about 1 minute per adapter)
"""
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
STYLES = ["pirate", "formal", "kid"]
EPOCHS, BATCH, LR, MAX_LEN = 3, 8, 2e-4, 320

tok = AutoTokenizer.from_pretrained(BASE)


def encode(question, answer):
    """Tokens for one example; only the ANSWER tokens are trained on (labels = -100 elsewhere)."""
    prompt = tok.apply_chat_template([{"role": "user", "content": question}],
                                     add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(answer + "<|im_end|>\n", add_special_tokens=False).input_ids
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    return ids, labels


def batches(examples):
    for i in range(0, len(examples), BATCH):
        chunk = examples[i:i + BATCH]
        n = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), n), tok.pad_token_id)
        labels = torch.full((len(chunk), n), -100)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for j, (x, y) in enumerate(chunk):
            ids[j, :len(x)], labels[j, :len(y)], mask[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
        yield ids.cuda(), labels.cuda(), mask.cuda()


for style in STYLES:
    t0 = time.time()
    rows = [json.loads(l) for l in open(ROOT / "bench" / "data" / f"lora_{style}.jsonl")]
    examples = [encode(r["question"], r["answer"]) for r in rows]

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():                       # train the small A/B matrices in float32
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\n[{style}] trainable LoRA parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    model.train()
    for epoch in range(EPOCHS):
        losses = []
        for ids, labels, mask in batches(examples):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward(); opt.step(); opt.zero_grad()
            losses.append(loss.item())
        print(f"   epoch {epoch + 1}: average loss {sum(losses) / len(losses):.3f}")

    out = ROOT / "adapters" / style
    model.save_pretrained(out)
    size_mb = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"   saved {out.relative_to(ROOT)}  ({size_mb:.1f} MB, {time.time() - t0:.0f} s)")
    del model, opt
    torch.cuda.empty_cache()
