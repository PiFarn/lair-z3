import collections
import json
import os
import sys

USE_COLOR = sys.stdout.isatty() or os.environ.get("FORCE_COLOR") == "1"
Z = "\033[0m" if USE_COLOR else ""
B = "\033[1m" if USE_COLOR else ""
C = "\033[1;38;5;75m" if USE_COLOR else ""
G = "\033[1;32m" if USE_COLOR else ""
Y = "\033[1;33m" if USE_COLOR else ""
R = "\033[1;31m" if USE_COLOR else ""

LAIR_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER_DIR = os.path.join(LAIR_REPO, "worker")
MEMORY_FILE = os.path.join(WORKER_DIR, "lair_memory.jsonl")
STATE_FILE = os.path.join(WORKER_DIR, ".dataset_state.json")
READY_FILE = os.path.join(WORKER_DIR, "READY_FOR_LORA_TRAIN.json")
TRAIN_SCRIPT = os.path.join(WORKER_DIR, "run_lora_train.sh")

def show_ai_dashboard() -> None:
    print(f"{C}" + "=" * 66)
    print("  LAIR NEURO-SYMBOLIC AI - COGNITIVE DASHBOARD")
    print("=" * 66 + f"{Z}")

    if not os.path.exists(MEMORY_FILE):
        print(f"  {Y}Episodic memory: empty (waiting for first cycle).{Z}")
        return

    rows = [json.loads(l) for l in open(MEMORY_FILE, encoding="utf-8") if l.strip()]
    total = len(rows)
    passed = [r for r in rows if r.get("passed")]
    dpo = [r for r in rows if r.get("passed") and r.get("rejected_completion")]

    by_cat = collections.Counter()
    ok_by_cat = collections.Counter()
    err_reasons = collections.Counter()

    for r in rows:
        tgt = r.get("target", "")
        cat = tgt.split(":", 1)[0] if ":" in tgt else "SELF_IMPROVE"
        by_cat[cat] += 1
        if r.get("passed"):
            ok_by_cat[cat] += 1
        else:
            first_line = (r.get("diag") or "Unknown").splitlines()[0][:65]
            err_reasons[first_line] += 1

    win_rate = (len(passed) / total * 100.0) if total else 0.0
    wr_col = G if win_rate >= 20.0 else Y
    print(f"\n{C}[1] EPISODIC MEMORY & LEARNING{Z}")
    print(f"  Total episodes    : {total} | Proven {G}VALID{Z} : {G}{len(passed)}{Z} ({wr_col}{win_rate:.1f}%{Z}) | DPO Pairs : {len(dpo)}")
    for cat in sorted(by_cat.keys()):
        c_tot = by_cat[cat]
        c_ok = ok_by_cat[cat]
        pct = c_ok / c_tot * 100.0
        col = G if pct >= 50.0 else (Y if pct > 0.0 else "")
        end_c = Z if col else ""
        print(f"  - {cat:<15} : {col}{c_ok}/{c_tot} verified ({pct:.0f}%){end_c}")

    last_exp = 0
    if os.path.exists(STATE_FILE):
        try:
            last_exp = int(json.load(open(STATE_FILE, encoding="utf-8")).get("last_passed_count", 0))
        except Exception:
            last_exp = 0
    remaining = max(0, (last_exp + 50) - len(passed))
    print(f"\n{C}[2] LORA / DPO TRAINING LIFECYCLE (PiFarn-Lair-3B.gguf){Z}")
    print(f"  Last export at    : {last_exp} proofs | Next auto-export in : {B}{remaining} proofs{Z}")
    if os.path.exists(READY_FILE):
        info = json.load(open(READY_FILE, encoding="utf-8"))
        print(f"  DATASET STATUS    : {G}READY FOR TRAINING ({info.get('samples')} SFT samples){Z}")
        print(f"  Train command     : {B}{TRAIN_SCRIPT}{Z}")
        print(f"  Dry-run check     : {TRAIN_SCRIPT} --dry-run")
    else:
        print("  DATASET STATUS    : Collecting Z3-verified proofs...")
        print(f"  Dry-run check     : {TRAIN_SCRIPT} --dry-run")

    if err_reasons:
        print(f"\n{C}[3] TOP PREVENTED Z3 / UNITTEST REJECTIONS{Z}")
        for reason, cnt in err_reasons.most_common(3):
            print(f"  {R}({cnt}x){Z} {reason}")

    print(f"\n{C}[4] LATEST Z3-VERIFIED PROOFS{Z}")
    for r in passed[-3:]:
        print(f"  [{r['ts']}] {G}{r['target']}{Z} ({r['model']})")
    print(f"{C}" + "=" * 66 + f"{Z}")

if __name__ == "__main__":
    show_ai_dashboard()
