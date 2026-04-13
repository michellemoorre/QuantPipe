"""SparseGPT 2:4 on Meta-Llama-3.1-8B + HellaSwag/MMLU.

1. Prune model with SparseGPT 2:4 semi-structured
2. Evaluate on HellaSwag and MMLU
"""

import os, sys, time, random, gc
import json
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm

HF_TOKEN = os.environ["HF_TOKEN"]
MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B"
HF_CACHE = os.path.expanduser("~/.cache/huggingface")
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
SEQLEN = 1024

# SparseGPT hyperparams (tuned)
SPARSE_CAL_ITERS = 256
SPARSE_BLOCKSIZE = 64
SPARSE_PERCDAMP = 0.1

sys.path.insert(0, "/home/ubuntu/sparse_llm/Qlip.Algorithms")
sys.path.insert(0, "/home/ubuntu/sparse_llm/Qlip.Pytorch")

from qlip_algorithms.pruning.sparsegpt import SparseGPT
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


EVAL_TASKS = ["hellaswag", "mmlu"]


def eval_tasks(model, tokenizer, label):
    print(f"\nEvaluating {', '.join(EVAL_TASKS)} ({label})...", flush=True)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", device=DEVICE, dtype=DTYPE, batch_size=8)
    result = evaluator.evaluate(lm=lm, task_dict=tasks.get_task_dict(EVAL_TASKS))
    metrics = {task_name: result["results"][task_name] for task_name in EVAL_TASKS}
    print(f"  [{label}] {json.dumps(metrics, sort_keys=True)}", flush=True)
    del lm
    return metrics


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

metrics_sparse = eval_tasks(model, tokenizer, "SparseGPT 2:4")

# ═══════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}", flush=True)
print(f"SparseGPT 2:4 — {MODEL_NAME}", flush=True)
print(f"{'='*60}", flush=True)
print(f"  Baseline (FP16):       not recomputed in this script", flush=True)
print(f"  SparseGPT 2:4:         {json.dumps(metrics_sparse, sort_keys=True)}", flush=True)
print(f"  Sparsity: {zeros/total:.4f}", flush=True)
print(f"  Pruning time: {sparse_time:.1f}s", flush=True)
print(f"{'='*60}", flush=True)
