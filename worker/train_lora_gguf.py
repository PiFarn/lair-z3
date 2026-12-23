import ast
import json
import os
import sys
from typing import Dict, List

LAIR_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if LAIR_REPO not in sys.path:
    sys.path.insert(0, LAIR_REPO)

from lair_z3 import LairEngine

MEMORY_FILE = os.path.join(LAIR_REPO, "worker", "lair_memory.jsonl")
DATASET_OUT = os.path.join(LAIR_REPO, "worker", "pifarn_lair_dataset.jsonl")
DPO_OUT = os.path.join(LAIR_REPO, "worker", "pifarn_lair_dpo.jsonl")
MODELFILE_OUT = os.path.join(LAIR_REPO, "worker", "Modelfile.PiFarn-Lair-3B")

SYSTEM_PROMPT = (
    "You are PiFarn-Lair-Coder, a formal-verification-aware Python engineer. "
    "Write pure, exhaustive Python functions free of dead branches, division-by-zero risks, "
    "or regime bypasses, verified by Z3 SMT."
)


def bootstrap_verified_functions(scan_dirs: List[str]) -> List[Dict]:
    """Scans Python files in scan_dirs and extracts functions proven VALID by LairEngine (Z3)."""
    bootstrapped: List[Dict] = []
    seen_sigs = set()

    for base_dir in scan_dirs:
        if not os.path.isdir(base_dir):
            continue
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in (".venv", "__pycache__", ".git", "tests", "archives")]
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    src = open(fpath, "r", encoding="utf-8").read()
                    tree = ast.parse(src)
                except Exception:
                    continue

                for node in ast.walk(tree):
                    if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                        continue
                    has_if = any(isinstance(sub, ast.If) for sub in ast.walk(node))
                    has_ret = any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(node))
                    if not (has_if and has_ret):
                        continue

                    fn_src = ast.get_source_segment(src, node) or ""
                    if not fn_src or (node.name, len(fn_src)) in seen_sigs:
                        continue

                    # Dedent if it is a class method
                    lines = fn_src.splitlines()
                    indent = len(lines[0]) - len(lines[0].lstrip())
                    clean_fn = "\n".join(l[indent:] for l in lines if not l.strip().startswith("@"))

                    try:
                        eng = LairEngine()
                        sketches = eng.extract_ast_sketches(clean_fn, node.name, source_obj=node.name)
                        if not sketches:
                            continue
                        verdict = eng.audit_patchwork(sketches)
                        if verdict["status"] != "VALID":
                            continue
                    except Exception:
                        continue

                    seen_sigs.add((node.name, len(fn_src)))
                    args_str = ast.unparse(node.args)
                    ret_ann = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                    user_prompt = (
                        f"Write a self-contained pure Python function `def {node.name}({args_str}){ret_ann}:` "
                        f"covering {len(sketches)} mutually exclusive decision paths with zero dead branches "
                        f"and zero division-by-zero risks."
                    )
                    bootstrapped.append({
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": f"```python\n{clean_fn}\n```"},
                        ]
                    })
    return bootstrapped


def export_dataset(
    memory_path: str = MEMORY_FILE,
    out_path: str = DATASET_OUT,
    extra_scan_dirs: List[str] = None,
) -> int:
    samples: List[Dict] = []

    # 1. Load live episodes proven VALID from lair_memory.jsonl
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ep = json.loads(line)
                if ep.get("passed") and ep.get("completion"):
                    samples.append({
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": ep["prompt"]},
                            {"role": "assistant", "content": f"```python\n{ep['completion']}\n```"},
                        ]
                    })

    # 2. Bootstrap from existing Z3-verified functions across requested directories
    scan_targets = [LAIR_REPO] + (extra_scan_dirs or [])
    boot_samples = bootstrap_verified_functions(scan_targets)
    samples.extend(boot_samples)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for s in samples:
            out.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(MODELFILE_OUT, "w", encoding="utf-8") as mf:
        mf.write(
            'FROM ./PiFarn-Lair-3B.gguf\n'
            'PARAMETER temperature 0.15\n'
            'PARAMETER num_ctx 4096\n'
            'PARAMETER num_thread 3\n'
            f'SYSTEM """{SYSTEM_PROMPT}"""\n'
        )
    print(f"Exported {len(samples)} Z3-verified samples ({len(boot_samples)} bootstrapped) -> {out_path}")
    fence = chr(96) * 3
    dpo_pairs = []
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ep = json.loads(line)
                if ep.get("passed") and ep.get("completion") and ep.get("rejected_completion"):
                    dpo_pairs.append({
                        "prompt": ep["prompt"],
                        "chosen": f"{fence}python\n{ep['completion']}\n{fence}",
                        "rejected": f"{fence}python\n{ep['rejected_completion']}\n{fence}",
                    })
    with open(DPO_OUT, "w", encoding="utf-8") as dout:
        for p in dpo_pairs:
            dout.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Exported {len(samples)} SFT samples + {len(dpo_pairs)} DPO preference pairs -> {out_path}")
    return len(samples)



def run_unsloth_lora_to_gguf(dataset_path: str = "pifarn_lair_dataset.jsonl") -> None:
    """Run on a free T4 GPU (Colab / Kaggle) after: pip install unsloth datasets trl"""
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    base_model = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=4096,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    raw_ds = load_dataset("json", data_files=dataset_path, split="train")

    def format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    train_ds = raw_ds.map(format_chat, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=4096,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            num_train_epochs=3,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=5,
            output_dir="outputs_lora",
            optim="adamw_8bit",
        ),
    )
    trainer.train()

    model.save_pretrained_gguf("PiFarn-Lair-3B", tokenizer, quantization_method="q4_k_m")
    print("Done! Download 'PiFarn-Lair-3B/unsloth.Q4_K_M.gguf' -> rename to 'PiFarn-Lair-3B.gguf'")


if __name__ == "__main__":
    if "--export-only" in sys.argv:
        extra_dirs = []
        for idx, arg in enumerate(sys.argv):
            if arg == "--scan" and idx + 1 < len(sys.argv):
                extra_dirs.append(sys.argv[idx + 1])
        export_dataset(extra_scan_dirs=extra_dirs)
    else:
        run_unsloth_lora_to_gguf()

