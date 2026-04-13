"""SparseGPT 2:4 + PTQ W4 (group=64) on Llama-3.1-8B-Instruct + PIQA benchmark.

1. Prune model with SparseGPT 2:4 semi-structured
2. Quantize pruned model with simple PTQ (RTN) to int4 weight-only, group size 64
3. Evaluate on PIQA
"""

import os, sys, time, random, gc
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm

HF_TOKEN = os.environ["HF_TOKEN"]
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
HF_CACHE = os.path.expanduser("~/.cache/huggingface")
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
SEQLEN = 1024

# SparseGPT hyperparams (tuned)
SPARSE_CAL_ITERS = 256
SPARSE_BLOCKSIZE = 64
SPARSE_PERCDAMP = 0.1

# PTQ hyperparams
PTQ_BITS = 4
PTQ_GROUP_SIZE = 64

sys.path.insert(0, "/home/ubuntu/sparse_llm/Qlip.Algorithms")
sys.path.insert(0, "/home/ubuntu/sparse_llm/Qlip.Pytorch")

from qlip_algorithms.pruning.sparsegpt import SparseGPT
from qlip_algorithms.quantization.post_training_quantization import PostTrainingQuantization
from qlip.quantization import QuantScheme, QuantGranularity
from lm_eval import tasks, evaluator
from lm_eval.models.huggingface import HFLM


def load_model():
    print(f"\nLoading {MODEL_NAME}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, cache_dir=HF_CACHE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, token=HF_TOKEN, cache_dir=HF_CACHE,
        torch_dtype=DTYPE, attn_implementation="sdpa",
    ).cuda().eval()
    return model, tokenizer


def get_cal_loader(tokenizer, n_samples, batch_size=4):
    traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train", cache_dir=HF_CACHE)
    trainenc = tokenizer(" ".join(traindata["text"]), return_tensors="pt")
    random.seed(0)
    cal_input_ids = []
    for _ in range(n_samples):
        i = random.randint(0, trainenc.input_ids.shape[1] - SEQLEN - 1)
        cal_input_ids.append(trainenc.input_ids[:, i:i + SEQLEN])
    cal_input_ids = torch.cat(cal_input_ids, dim=0)
    cal_attention_mask = torch.ones_like(cal_input_ids)
    cal_dataset = torch.utils.data.TensorDataset(cal_input_ids, cal_attention_mask)
    return torch.utils.data.DataLoader(cal_dataset, batch_size=batch_size, shuffle=False)


def eval_piqa(model, tokenizer, label):
    print(f"\nEvaluating PIQA ({label})...", flush=True)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", device=DEVICE, dtype=DTYPE, batch_size=8)
    result = evaluator.evaluate(lm=lm, task_dict=tasks.get_task_dict(["piqa"]))
    acc = result["results"]["piqa"]["acc,none"]
    acc_norm = result["results"]["piqa"].get("acc_norm,none", "N/A")
    print(f"  [{label}] PIQA acc={acc:.4f}, acc_norm={acc_norm}", flush=True)
    del lm
    return acc, acc_norm


def get_linears(model, skip_lm_head=True):
    skip_ids = set()
    if skip_lm_head:
        skip_ids.add(id(model.lm_head))
    if hasattr(model.model, "embed_tokens"):
        skip_ids.add(id(model.model.embed_tokens))
    return [m for m in model.modules() if isinstance(m, nn.Linear) and id(m) not in skip_ids]


# ═══════════════════════════════════════════════════════════════════════
# STEP 1: SparseGPT 2:4 pruning
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}", flush=True)
print("STEP 1: SparseGPT 2:4 semi-structured pruning", flush=True)
print(f"  blocksize={SPARSE_BLOCKSIZE}, damp={SPARSE_PERCDAMP}, cal_iters={SPARSE_CAL_ITERS}", flush=True)
print(f"{'='*60}", flush=True)

model, tokenizer = load_model()
cal_loader = get_cal_loader(tokenizer, n_samples=SPARSE_CAL_ITERS * 4, batch_size=4)

linears = get_linears(model)
print(f"Pruning {len(linears)} layers", flush=True)

pm, _, _ = SparseGPT.setup_modules(
    modules=linears,
    pruning_type="semi-structured",
    n=2, m=4,
    calibration_iterations=SPARSE_CAL_ITERS,
    block_size=SPARSE_BLOCKSIZE,
    damp_percent=SPARSE_PERCDAMP,
)

t0 = time.time()
with torch.no_grad():
    for i, (input_ids, attention_mask) in tqdm(enumerate(cal_loader), total=SPARSE_CAL_ITERS, desc="SparseGPT cal"):
        if i >= SPARSE_CAL_ITERS:
            break
        model(input_ids=input_ids.to(DEVICE), attention_mask=attention_mask.to(DEVICE))
sparse_time = time.time() - t0
print(f"Pruning time: {sparse_time:.1f}s", flush=True)

# Check sparsity
zeros, total = 0, 0
for m in get_linears(model):
    w = m.weight.detach()
    zeros += (w == 0).sum().item()
    total += w.numel()
print(f"Global sparsity: {zeros/total:.4f}", flush=True)

# Eval after pruning only
acc_sparse, acc_norm_sparse = eval_piqa(model, tokenizer, "SparseGPT 2:4 only")

# ═══════════════════════════════════════════════════════════════════════
# STEP 2: PTQ W4 quantization (group size 64) on pruned model
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}", flush=True)
print(f"STEP 2: PTQ W4 quantization (group_size={PTQ_GROUP_SIZE})", flush=True)
print(f"{'='*60}", flush=True)

linears_for_quant = get_linears(model)
print(f"Quantizing {len(linears_for_quant)} layers to int{PTQ_BITS} (group_size={PTQ_GROUP_SIZE})", flush=True)

t0 = time.time()
qm, _, _ = PostTrainingQuantization.setup_modules(
    modules=linears_for_quant,
    weights_scheme=QuantScheme("int", PTQ_BITS, True),
    weights_granularity=QuantGranularity(type="block", axis=0, block_size=PTQ_GROUP_SIZE),
    # Weight-only: use int32 passthrough for activations
    activations_scheme=QuantScheme("int", 32, True),
    activations_granularity="per-batch",
    calibration_iterations=1,
)
quant_time = time.time() - t0
print(f"Quantization time: {quant_time:.1f}s", flush=True)

# Eval after pruning + quantization
acc_both, acc_norm_both = eval_piqa(model, tokenizer, "SparseGPT 2:4 + PTQ W4")

# ═══════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}", flush=True)
print(f"SparseGPT 2:4 + PTQ W4 (g={PTQ_GROUP_SIZE}) — Llama-3.1-8B-Instruct", flush=True)
print(f"{'='*60}", flush=True)
print(f"  Baseline (FP16):       acc=0.8030, acc_norm=0.8134", flush=True)
print(f"  SparseGPT 2:4 only:    acc={acc_sparse:.4f}, acc_norm={acc_norm_sparse}", flush=True)
print(f"  Sparse 2:4 + PTQ W4:   acc={acc_both:.4f}, acc_norm={acc_norm_both}", flush=True)
print(f"  Sparsity: {zeros/total:.4f}", flush=True)
print(f"  Pruning time: {sparse_time:.1f}s", flush=True)
print(f"  Quantization time: {quant_time:.1f}s", flush=True)
print(f"{'='*60}", flush=True)
