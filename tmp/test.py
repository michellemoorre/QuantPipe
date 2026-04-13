from datasets import load_dataset
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "meta-llama/Llama-3.1-8B"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()

# Грузим WikiText-2
test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(test["text"])
encodings = tokenizer(text, return_tensors="pt")

# Параметры sliding window
max_length = 2048  # >= 1024 важно для Gemma 3 (local attention window = 1024)
stride = 512

seq_len = encodings.input_ids.size(1)
nll_sum = 0.0
n_tokens = 0
prev_end_loc = 0

for begin_loc in tqdm(range(0, seq_len, stride)):
    end_loc = min(begin_loc + max_length, seq_len)
    trg_len = end_loc - prev_end_loc  # только новые токены

    input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
    target_ids = input_ids.clone()
    target_ids[:, :-trg_len] = -100  # контекст не считаем в loss

    with torch.inference_mode():
        outputs = model(input_ids, labels=target_ids)
        nll_sum += outputs.loss.item() * trg_len

    n_tokens += trg_len
    prev_end_loc = end_loc

    if end_loc == seq_len:
        break

ppl = torch.exp(torch.tensor(nll_sum / n_tokens))
print(f"PPL: {ppl.item():.4f}")
