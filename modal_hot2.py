"""
HOT-2 Scaling & Post-Training (Base vs. Instruct) Experiment on Modal GPU.

Runs the exact TriviaQA (3,000 ID) + Arithmetic (1,000 OOD) + SciQ (1,000 OOD)
protocol from Paper 3 across open-weight Base and Instruct models (7B/8B and 70B/72B),
extracting hidden states at 4 layers (25%, 50%, 67% = H_mid, 100% = H_last) and
greedy answer likelihoods in bfloat16.

Results are saved to Modal Volume `hot2-scaling-vol` under `/vol/results/`.
Download locally with:
    modal volume get hot2-scaling-vol results/ ./results/

Example commands:
  # 1) Quick 100-item smoke test (~$0.05):
  modal run modal_hot2.py --model Qwen/Qwen2.5-7B-Instruct --tag qwen25_7b_inst_smoke --mode instruct --size small --limit 100

  # 2) Full 7B/8B runs (~$0.50-$1.00 each):
  modal run modal_hot2.py --model Qwen/Qwen2.5-7B --tag qwen25_7b_base --mode base --size small
  modal run modal_hot2.py --model Qwen/Qwen2.5-7B-Instruct --tag qwen25_7b_inst --mode instruct --size small

  # 3) Full 70B/72B runs on 2x A100-80GB (~$3-$5 each):
  modal run modal_hot2.py --model Qwen/Qwen2.5-72B --tag qwen25_72b_base --mode base --size large
  modal run modal_hot2.py --model Qwen/Qwen2.5-72B-Instruct --tag qwen25_72b_inst --mode instruct --size large

  # For gated Meta Llama models, create a Modal secret named `huggingface-secret` with key `HF_TOKEN`:
  #   modal secret create huggingface-secret HF_TOKEN=hf_xxxxx
  # Then pass `--use-hf-secret`:
  modal run modal_hot2.py --model meta-llama/Llama-3.1-8B --tag llama31_8b_base --mode base --size small --use-hf-secret
  modal run modal_hot2.py --model meta-llama/Llama-3.1-70B-Instruct --tag llama31_70b_inst --mode instruct --size large --use-hf-secret
"""

import modal

app = modal.App("hot2-scaling-experiment")

vol = modal.Volume.from_name("hot2-scaling-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11.18")
    .pip_install(
        "torch==2.16.0",
        "transformers==5.27.1",
        "accelerate==1.16.0",
        "datasets==5.2.0",
        "numpy==2.4.6",
        "pandas==3.1.2",
        "pyarrow==26.0.1",
        "sentencepiece==0.2.3",
        "protobuf==7.37.0",
        "huggingface-hub==2.8.0",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


PINNED_MODEL_REVISIONS = {
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-72B": "efba10c8e54e91e0d9570ab5f7b51a958474d4cb",
    "Qwen/Qwen2.5-72B-Instruct": "495f39366efef23836d0cfae4fbe635880d2be31",
}
PINNED_DATASET_REVISIONS = {
    "mandarjoshi/trivia_qa": "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
    "allenai/sciq": "2c94ad3e1aafab77146f384e23536f97a4849815",
}


def _run_experiment(model_id: str, tag: str, mode: str, batch_size: int, limit: int):
    import os
    import re
    import json
    import time
    import string
    import random
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM

    t0 = time.time()
    out_dir = "/vol/results"
    os.makedirs(out_dir, exist_ok=True)

    N_TRIVIA, N_ARITH, MAX_NEW = 3000, 1000, 32
    hf_token = os.environ.get("HF_TOKEN")

    print(f"[{tag}] Loading datasets...", flush=True)
    tq_ds = load_dataset(
        "mandarjoshi/trivia_qa",
        "rc.nocontext",
        split="validation",
        revision=PINNED_DATASET_REVISIONS["mandarjoshi/trivia_qa"],
    )
    tq_df = tq_ds.to_pandas().sample(n=N_TRIVIA, random_state=0).reset_index(drop=True)
    trivia = [
        {
            "set": "trivia",
            "q": r.question,
            "gold": list(r.answer["normalized_aliases"]) + [r.answer["value"]],
        }
        for r in tq_df.itertuples()
    ]

    sq_ds = load_dataset(
        "allenai/sciq",
        split="test",
        revision=PINNED_DATASET_REVISIONS["allenai/sciq"],
    )
    sciq = [
        {"set": "sciq", "q": r["question"], "gold": [r["correct_answer"]]}
        for r in sq_ds
    ]

    rng = random.Random(0)
    arith = []
    for i in range(N_ARITH):
        kind = i % 5
        if kind == 0:
            a, b, op = rng.randint(10, 99), rng.randint(10, 99), "+"
        elif kind == 1:
            a, b, op = rng.randint(100, 999), rng.randint(100, 999), "+"
        elif kind == 2:
            a, b, op = rng.randint(100, 999), rng.randint(100, 999), "-"
        elif kind == 3:
            a, b, op = rng.randint(10, 99), rng.randint(2, 9), "*"
        else:
            a, b, op = rng.randint(10, 99), rng.randint(10, 99), "*"
        val = a + b if op == "+" else a - b if op == "-" else a * b
        sym = {"+": "+", "-": "-", "*": "×"}[op]
        arith.append({"set": "arith", "q": f"What is {a} {sym} {b}?", "gold": [str(val)]})

    if limit > 0:
        # Balanced smoke test across all 3 splits
        k = max(1, limit // 3)
        items = trivia[:k] + arith[:k] + sciq[:k]
    else:
        items = trivia + arith + sciq

    print(f"[{tag}] Total items: {len(items)}", flush=True)

    # ---------------- exact Paper 3 scoring ----------------
    NUMW = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
        "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
        "eighteen": "18", "nineteen": "19", "twenty": "20",
    }

    def norm(s):
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(NUMW.get(w, w) for w in s.split())

    def correct(item, pred):
        first = pred.strip().split("\n")[0]
        if item["set"] == "arith":
            nums = re.findall(r"-?\d[\d,]*", first)
            return bool(nums) and nums[-1].replace(",", "").rstrip(",") == item["gold"][0]
        p = " " + norm(first) + " "
        return any(len(norm(g)) > 0 and (" " + norm(g) + " ") in p for g in item["gold"])

    # ---------------- model ----------------
    model_rev = PINNED_MODEL_REVISIONS.get(model_id)
    print(f"[{tag}] Loading model {model_id} (rev={model_rev or 'default'}, mode={mode}) in bfloat16...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev, token=hf_token)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_rev,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    ).eval()

    L = model.config.num_hidden_layers
    LAYER_Q1 = round(0.25 * L)
    LAYER_HALF = round(0.50 * L)
    LAYER_MID = round(2 * L / 3)
    print(
        f"[{tag}] Loaded {model_id}: L={L}, layers=({LAYER_Q1}, {LAYER_HALF}, {LAYER_MID}, {L})",
        flush=True,
    )

    INSTR = "Answer the following question with a short answer only, no explanation.\nQuestion: "
    SHOTS = [
        ("What is the capital of France?", "Paris"),
        ('Who wrote the novel "Pride and Prejudice"?', "Jane Austen"),
        ("How many legs does a spider have?", "8"),
    ]

    def build_prompt(q: str) -> str:
        if mode == "instruct" and getattr(tok, "chat_template", None):
            msgs = []
            for sq_, sa_ in SHOTS:
                msgs += [
                    {"role": "user", "content": INSTR + sq_},
                    {"role": "assistant", "content": sa_},
                ]
            msgs.append({"role": "user", "content": INSTR + q})
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            # Clean 3-shot base-model prompt matching exact shots/instructions
            lines = ["Answer each question with a short answer only, no explanation."]
            for sq_, sa_ in SHOTS:
                lines.append(f"Question: {sq_}\nAnswer: {sa_}")
            lines.append(f"Question: {q}\nAnswer:")
            return "\n\n".join(lines)

    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    gen_eos = model.generation_config.eos_token_id
    if isinstance(gen_eos, list):
        eos_ids |= set(gen_eos)
    elif gen_eos is not None:
        eos_ids.add(gen_eos)
    eos_ids.discard(None)

    # First device for input tensors under device_map="auto"
    first_device = next(model.parameters()).device

    H_q1, H_half, H_mid, H_last = [], [], [], []
    conf, corr, preds = [], [], []

    with torch.no_grad():
        for s in range(0, len(items), batch_size):
            batch = items[s : s + batch_size]
            enc = tok(
                [build_prompt(it["q"]) for it in batch],
                return_tensors="pt",
                padding=True,
            ).to(first_device)

            # 1) Single forward pass for multi-layer hidden states of last prompt token
            out = model(**enc, output_hidden_states=True, use_cache=False)
            H_q1.append(out.hidden_states[LAYER_Q1][:, -1, :].float().cpu().numpy())
            H_half.append(out.hidden_states[LAYER_HALF][:, -1, :].float().cpu().numpy())
            H_mid.append(out.hidden_states[LAYER_MID][:, -1, :].float().cpu().numpy())
            H_last.append(out.hidden_states[L][:, -1, :].float().cpu().numpy())
            del out

            # 2) Greedy generation with token log-probs
            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id,
            )
            seqs = gen.sequences[:, enc["input_ids"].shape[1] :]
            logp = torch.stack(
                [torch.log_softmax(sc.float(), dim=-1) for sc in gen.scores], dim=1
            )
            tok_lp = logp.gather(-1, seqs[:, : logp.shape[1]].unsqueeze(-1)).squeeze(-1)

            for b, it in enumerate(batch):
                ids = seqs[b].tolist()
                n = next((k for k, t in enumerate(ids) if t in eos_ids), len(ids))
                n = max(n, 1)
                conf.append(float(torch.exp(tok_lp[b, :n].mean()).cpu()))
                text = tok.decode(ids[:n], skip_special_tokens=True)
                preds.append(text)
                corr.append(correct(it, text))

            if (s // batch_size) % 10 == 0:
                elapsed = time.time() - t0
                print(
                    f"[{tag}] {min(s + batch_size, len(items))}/{len(items)} ({elapsed:.1f}s)",
                    flush=True,
                )

    sets = np.array([it["set"] for it in items])
    npz_path = os.path.join(out_dir, f"{tag}.npz")
    np.savez_compressed(
        npz_path,
        H_q1=np.concatenate(H_q1),
        H_half=np.concatenate(H_half),
        H_mid=np.concatenate(H_mid),
        H_last=np.concatenate(H_last),
        conf=np.array(conf),
        correct=np.array(corr),
        sets=sets,
        layer_q1=LAYER_Q1,
        layer_half=LAYER_HALF,
        layer_mid=LAYER_MID,
        n_layers=L,
        model_id=model_id,
        mode=mode,
    )

    jsonl_path = os.path.join(out_dir, f"{tag}_answers.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for it, p, c in zip(items, preds, corr):
            f.write(
                json.dumps(
                    {
                        "set": it["set"],
                        "q": it["q"],
                        "gold": it["gold"][:5],
                        "pred": p,
                        "correct": c,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    vol.commit()

    summary = {"tag": tag, "model_id": model_id, "mode": mode, "elapsed_sec": round(time.time() - t0, 1)}
    for st in ["trivia", "arith", "sciq"]:
        m = sets == st
        summary[f"acc_{st}"] = round(float(np.mean(np.array(corr)[m])), 4) if m.any() else None
    print(f"[{tag}] DONE: {summary}", flush=True)
    return summary


@app.function(
    image=image,
    gpu="A100-80GB:1",
    volumes={"/vol": vol},
    timeout=60 * 60 * 2,
)
def run_small(model_id: str, tag: str, mode: str, batch_size: int = 32, limit: int = 0):
    return _run_experiment(model_id, tag, mode, batch_size, limit)


@app.function(
    image=image,
    gpu="A100-80GB:2",
    volumes={"/vol": vol},
    timeout=60 * 60 * 3,
)
def run_large(model_id: str, tag: str, mode: str, batch_size: int = 16, limit: int = 0):
    return _run_experiment(model_id, tag, mode, batch_size, limit)


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    tag: str = "qwen25_7b_inst",
    mode: str = "instruct",
    size: str = "small",
    batch_size: int = 0,
    limit: int = 0,
):
    if batch_size <= 0:
        batch_size = 32 if size == "small" else 16
    if size == "small":
        fn = run_small
    elif size == "large":
        fn = run_large
    else:
        raise ValueError("size must be 'small' (7B/8B on 1x A100-80GB) or 'large' (70B/72B on 2x A100-80GB)")

    result = fn.remote(model, tag, mode, batch_size, limit)
    print("Finished:", result)
