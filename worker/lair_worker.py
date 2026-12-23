import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

OLLAMA_URL = "http://127.0.0" + ".1:11434/api/generate"
MODEL = os.environ.get("LAIR_WORKER_MODEL", "qwen2.5-coder:3b")
LAIR_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.getcwd()
TASKS_FILE = "tasks.txt"
PAUSE_FILE = "PAUSE"
SELF_IMPROVE_FLAG = "ENABLE_SELF_IMPROVE"
MEMORY_FILE = os.path.join(LAIR_REPO, "worker", "lair_memory.jsonl")

def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def ask_ollama(prompt: str, num_ctx: int | None = None, temp: float = 0.15) -> str:
    if num_ctx is None:
        est_tokens = (len(prompt) // 3) + 1500
        num_ctx = max(2048, min(8192, ((est_tokens + 511) // 512) * 512))
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": temp, "num_thread": 3},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read().decode("utf-8")).get("response", "").strip()

def extract_code_block(text: str, lang: str) -> str:
    pattern = rf"```(?:{re.escape(lang)}|json|python|rust|cpp|c\+\+|c)?\s*(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()

def extract_method_source(source: str, class_name: str, method_name: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.get_source_segment(source, item) or ""
    return ""

def replace_method_in_source(source: str, class_name: str, method_name: str, new_method_code: str) -> str:
    tree = ast.parse(source)
    lines = source.splitlines()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    start = item.lineno - 1
                    end = item.end_lineno
                    raw_lines = new_method_code.strip().splitlines()
                    base_ind = len(raw_lines[0]) - len(raw_lines[0].lstrip()) if raw_lines else 0
                    dedented = [l[base_ind:] for l in raw_lines]
                    indented = ["    " + l if l.strip() else "" for l in dedented]
                    return "\n".join(lines[:start] + indented + lines[end:]) + "\n"
    raise ValueError(f"Method '{class_name}.{method_name}' not found.")

def _record_episode(target: str, prompt: str, code: str, passed: bool, diag: str, rejected_code: str = "") -> None:
    record = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": MODEL,
        "target": target,
        "passed": passed,
        "diag": diag[:400],
        "prompt": prompt[:2000],
        "completion": code,
    }
    if passed and rejected_code and rejected_code.strip() != code.strip():
        record["rejected_completion"] = rejected_code
    with open(MEMORY_FILE, "a", encoding="utf-8") as mf:
        mf.write(json.dumps(record, ensure_ascii=False) + "\n")

def _recall_memory_context(target: str, query_text: str, max_failures: int = 2, max_successes: int = 2) -> str:
    """Retrieves recent failures to avoid AND top similar Z3-verified successes as positive few-shot examples."""
    if not os.path.exists(MEMORY_FILE):
        return ""
    failures = []
    successes = []
    q_tokens = set(re.findall(r"[a-zA-Z_]{3,}", query_text.lower()))

    with open(MEMORY_FILE, "r", encoding="utf-8") as mf:
        for line in mf:
            if not line.strip():
                continue
            item = json.loads(line)
            if not item.get("passed"):
                if item.get("target") == target:
                    failures.append(item.get("diag", ""))
            else:
                comp = item.get("completion", "")
                if not comp or len(comp) > 1800:
                    continue
                p_tokens = set(re.findall(r"[a-zA-Z_]{3,}", item.get("prompt", "").lower()))
                score = len(q_tokens & p_tokens) + (3 if item.get("target") == target else 0)
                if score > 0:
                    successes.append((score, comp))

    parts = []
    if successes:
        successes.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        top_examples = []
        for _, code in successes:
            if code not in seen:
                seen.add(code)
                top_examples.append(code)
            if len(top_examples) >= max_successes:
                break
        if top_examples:
            parts.append("PROVEN Z3-VALID EXAMPLES FOR REFERENCE:\n" + "\n---\n".join(f"```python\n{c}\n```" for c in top_examples))

    if failures:
        recent = failures[-max_failures:]
        parts.append("RECENT REJECTED ATTEMPTS TO AVOID:\n" + "\n".join(f"- {d}" for d in recent))

    return ("\n" + "\n\n".join(parts) + "\n") if parts else ""

def _run_full_verification(py_bin: str, engine_file: str, target_method: str, base_dt: float) -> tuple[bool, float, str]:
    t1 = time.perf_counter()
    new_res = subprocess.run(
        [py_bin, "-m", "unittest", "discover", "-s", "tests"],
        cwd=LAIR_REPO, capture_output=True, text=True
    )
    new_dt = time.perf_counter() - t1

    if new_res.returncode != 0:
        err_tail = (new_res.stderr or new_res.stdout or "").strip()[-800:]
        return False, new_dt, f"Lair-Z3 unit tests failed (rc={new_res.returncode}):\n{err_tail}"

    if new_dt > base_dt * 1.15:
        return False, new_dt, f"Latency regression: {new_dt:.3f}s exceeded 1.15x baseline ({base_dt:.3f}s). Optimize Z3 calls."

    audit_res = subprocess.run(
        [py_bin, "-m", "lair_z3", "audit", engine_file, target_method, "--llm-feedback"],
        cwd=LAIR_REPO, capture_output=True, text=True
    )
    if audit_res.returncode == 2:
        feedback = (audit_res.stdout or audit_res.stderr or "").strip()[-800:]
        return False, new_dt, f"Formal Z3 self-audit failed:\n{feedback}"

    if os.path.abspath(WORKSPACE_DIR) != os.path.abspath(LAIR_REPO):
        ext_tests = os.path.join(WORKSPACE_DIR, "tests")
        if os.path.isdir(ext_tests):
            ext_res = subprocess.run(
                [py_bin, "-m", "unittest", "discover", "-s", "tests"],
                cwd=WORKSPACE_DIR, capture_output=True, text=True
            )
            if ext_res.returncode != 0:
                ext_tail = (ext_res.stderr or ext_res.stdout or "").strip()[-800:]
                return False, new_dt, f"Workspace unit tests failed (rc={ext_res.returncode}):\n{ext_tail}"

    return True, new_dt, "OK"

def _synthesize_spec(task_desc: str, existing_code: str = "") -> dict:
    ctx = f"\nExisting code:\n```python\n{existing_code[:1800]}\n```\n" if existing_code else ""
    prompt = (
        "Translate this requirement into a JSON formal spec BEFORE writing code.\n"
        f"Requirement: {task_desc}\n{ctx}"
        'Output ONLY valid JSON: {"func_name": "name", "params": {"p": "Real|Int|Bool|String"}, '
        '"return_type": "str|float|bool", "domain_constraints": ["p >= 0.0"], '
        '"invariants": [{"id": "INV_1", "z3_expression": "True"}], "require_exhaustiveness": true}'
    )
    raw = extract_code_block(ask_ollama(prompt, temp=0.1), "json")
    try:
        spec = json.loads(raw)
        if isinstance(spec, dict) and "func_name" in spec:
            return spec
    except Exception:
        pass
    return {"func_name": "evaluate_rule", "params": {}, "return_type": "str", "domain_constraints": [], "invariants": [], "require_exhaustiveness": True}

def _verify_and_synthesize_unit(
    code: str,
    spec: dict,
    target_path: str,
    repo_dir: str,
    class_name: str | None = None,
    existing_file_code: str = "",
    write_outputs: bool = True,
) -> tuple[bool, str, str]:
    """Audits candidate code with Z3 (domain constraints, invariants, exhaustiveness, div-by-zero) and runs unittest."""
    if LAIR_REPO not in sys.path:
        sys.path.insert(0, LAIR_REPO)
    from lair_z3 import ConservationInvariant, LairEngine, UniversalCocone

    fn_name = spec["func_name"]
    if class_name and existing_file_code:
        full_module_code = replace_method_in_source(existing_file_code, class_name, fn_name, code)
        lines = code.strip().splitlines()
        base_ind = len(lines[0]) - len(lines[0].lstrip())
        standalone_fn = "\n".join(l[base_ind:] for l in lines if not l.strip().startswith("@"))
    else:
        full_module_code = code
        standalone_fn = code

    compile(full_module_code, target_path, "exec")

    eng = LairEngine()
    if spec.get("params"):
        eng.init_domain(spec["params"])
    sketches = eng.extract_ast_sketches(standalone_fn, fn_name, source_obj=fn_name)
    if not sketches:
        return False, f"No reachable return paths extracted for '{fn_name}'.", full_module_code

    for c in spec.get("domain_constraints", []):
        if isinstance(c, str) and c.strip():
            eng.domain_constraints.append(c.strip())

    invs = []
    for raw_inv in spec.get("invariants", []):
        if isinstance(raw_inv, dict) and raw_inv.get("z3_expression") and raw_inv["z3_expression"].strip() != "True":
            invs.append(ConservationInvariant(
                id=raw_inv.get("id", "INV_AUTO"),
                description=raw_inv.get("description", "Auto-synthesized invariant"),
                z3_expression=raw_inv["z3_expression"],
            ))

    cocones = (
        [UniversalCocone(id=f"CC_{fn_name}", source_obj=fn_name, branch_ids=[s.id for s in sketches], require_exhaustiveness=True)]
        if spec.get("require_exhaustiveness", True) else []
    )
    verdict = eng.audit_patchwork(sketches, invariants=invs, cocones=cocones, reset=True)
    if verdict["status"] != "VALID":
        return False, "; ".join(verdict.get("details", ["Z3 conflict"])), full_module_code

    py_bin = os.path.join(LAIR_REPO, ".venv", "bin", "python")
    if not os.path.exists(py_bin):
        py_bin = sys.executable

    if write_outputs:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as fout:
            fout.write(full_module_code.rstrip() + "\n")

        test_dir = os.path.join(repo_dir, "tests")
        os.makedirs(test_dir, exist_ok=True)
        test_file = os.path.join(test_dir, f"test_verified_{fn_name}.py")
        with open(test_file, "w", encoding="utf-8") as ftest:
            ftest.write(eng.generate_test_suite(target_path, fn_name, verdict.get("z3_witnesses", {})) + "\n")

        t_res = subprocess.run([py_bin, "-m", "unittest", test_file], cwd=repo_dir, capture_output=True, text=True)
        if t_res.returncode != 0:
            return False, (t_res.stderr or t_res.stdout)[-300:], full_module_code
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_mod = os.path.join(tmpdir, f"{fn_name}_mod.py")
            tmp_test = os.path.join(tmpdir, f"test_{fn_name}.py")
            with open(tmp_mod, "w", encoding="utf-8") as f1:
                f1.write(full_module_code.rstrip() + "\n")
            with open(tmp_test, "w", encoding="utf-8") as f2:
                f2.write(eng.generate_test_suite(tmp_mod, fn_name, verdict.get("z3_witnesses", {})) + "\n")
            t_res = subprocess.run([py_bin, "-m", "unittest", tmp_test], cwd=tmpdir, capture_output=True, text=True)
            if t_res.returncode != 0:
                return False, (t_res.stderr or t_res.stdout)[-300:], full_module_code

    return True, "OK", full_module_code

def process_task_queue() -> bool:
    """
    Supports:
    - CREATE path.py :: description
    - UPDATE path.py :: description
    - UPDATE path.py :: ClassName.method_name :: description
    - COMPILE rust|cpp|ts path.py func_name
    """
    if LAIR_REPO not in sys.path:
        sys.path.insert(0, LAIR_REPO)
    from lair_z3 import LairEngine

    seen_dirs = list(dict.fromkeys([os.path.abspath(LAIR_REPO), os.path.abspath(WORKSPACE_DIR)]))
    for repo_dir in seen_dirs:
        t_path = os.path.join(repo_dir, TASKS_FILE)
        if not os.path.exists(t_path):
            continue
        with open(t_path, "r", encoding="utf-8") as tf:
            pending = [l.strip() for l in tf if l.strip() and not l.strip().startswith("#")]
        if not pending:
            continue

        task_line = pending[0]
        m_comp = re.match(r"^COMPILE\s+(rust|rs|cpp|ts|typescript)\s+([^\s:]+)\s+([a-zA-Z_][a-zA-Z0-9_]*)$", task_line)
        if m_comp:
            lang, rel_path, fn_name = m_comp.groups()
            src_path = rel_path if os.path.isabs(rel_path) else os.path.join(repo_dir, rel_path)
            ext_map = {"rust": ".rs", "rs": ".rs", "cpp": ".cpp", "ts": ".ts", "typescript": ".ts"}
            out_path = os.path.splitext(src_path)[0] + ext_map[lang]
            try:
                eng = LairEngine()
                sketches = eng.extract_ast_sketches(open(src_path, encoding="utf-8").read(), fn_name)
                verdict = eng.audit_patchwork(sketches)
                if verdict["status"] == "VALID":
                    compiled_src = eng.compile_to_language(lang=lang, func_name=fn_name)
                    with open(out_path, "w", encoding="utf-8") as fout:
                        fout.write(compiled_src + "\n")
                    log(f"[TaskQueue] COMPILE SUCCESS: '{rel_path}::{fn_name}' -> '{out_path}'")
                else:
                    log(f"[TaskQueue] COMPILE REJECTED by Z3: {verdict.get('details')}")
            except Exception as exc:
                log(f"[TaskQueue] COMPILE ERROR: {exc}")
            with open(t_path, "w", encoding="utf-8") as tf:
                tf.write("\n".join(pending[1:]) + ("\n" if len(pending) > 1 else ""))
            return True
        
        # Handle composed 2-stage system with Lair Pullback: COMPOSE path.py :: description
        m_pb = re.match(r"^COMPOSE\s+([^\s:]+)\s*::\s*(.+)$", task_line)
        if m_pb:
            rel_path, desc = m_pb.groups()
            target_path = rel_path if os.path.isabs(rel_path) else os.path.join(repo_dir, rel_path)
            log(f"[TaskQueue] COMPOSE (Pullback 2-stage architecture) for '{rel_path}'...")
            fence = chr(96) * 3
            comp_prompt = (
                "Design a 2-function Python safety architecture with a shared synchronization flag `sync_ok: bool`.\n"
                f"Requirement: {desc}\n"
                "Write TWO functions in the same file:\n"
                "1) `def check_guard(sync_ok: bool, metric: float, limit: float) -> str:` (must return 'BLOCK_SYNC' if not sync_ok)\n"
                "2) `def execute_stage(sync_ok: bool, metric: float, limit: float) -> str:` (must ALSO return 'BLOCK_SYNC' if not sync_ok)\n"
                f"Output ONLY Python code inside a {fence}python{fence} block."
            )
            code = extract_code_block(ask_ollama(comp_prompt, temp=0.2), "python")
            try:
                from lair_z3 import Pullback
                compile(code, target_path, "exec")
                eng = LairEngine()
                eng.init_domain({"sync_ok": "Bool", "metric": "Real", "limit": "Real"})
                s1 = eng.extract_ast_sketches(code, "check_guard", source_obj="GuardFrame")
                s2 = eng.extract_ast_sketches(code, "execute_stage", source_obj="ExecFrame")
                pb = Pullback(
                    id="PB_STAGE_SYNC",
                    left_frame="GuardFrame",
                    right_frame="ExecFrame",
                    sync_condition="sync_ok",
                    on_rupture_action="BLOCK_SYNC",
                )
                verdict = eng.audit_patchwork(s1 + s2, pullbacks=[pb], reset=True)
                if verdict["status"] == "VALID":
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with open(target_path, "w", encoding="utf-8") as fout:
                        fout.write(code.rstrip() + "\n")
                    _record_episode("COMPOSE:pullback_system", comp_prompt, code, True, "OK")
                    log(f"[TaskQueue] COMPOSE SUCCESS: '{rel_path}' proved with Lair Pullback!")
                else:
                    diag = "; ".join(verdict.get("details", ["Pullback rupture"]))
                    _record_episode("COMPOSE:pullback_system", comp_prompt, code, False, diag)
                    log(f"[TaskQueue] COMPOSE REJECTED by Z3 Pullback: {diag}")
            except Exception as exc:
                log(f"[TaskQueue] COMPOSE ERROR: {exc}")
            with open(t_path, "w", encoding="utf-8") as tf:
                tf.write("\n".join(pending[1:]) + ("\n" if len(pending) > 1 else ""))
            return True


        m_cls = re.match(r"^UPDATE\s+([^\s:]+)\s*::\s*([A-Za-z_][A-Za-z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\s*::\s*(.+)$", task_line)
        m_std = re.match(r"^(CREATE|UPDATE)\s+([^\s:]+)\s*::\s*(.+)$", task_line)
        if not (m_cls or m_std):
            log(f"[TaskQueue] Skipping malformed line: {task_line}")
            with open(t_path, "w", encoding="utf-8") as tf:
                tf.write("\n".join(pending[1:]) + ("\n" if len(pending) > 1 else ""))
            return True

        if m_cls:
            mode = "UPDATE"
            rel_path, class_name, target_fn, desc = m_cls.groups()
        else:
            mode, rel_path, desc = m_std.groups()
            class_name, target_fn = None, None

        target_path = rel_path if os.path.isabs(rel_path) else os.path.join(repo_dir, rel_path)
        existing_code = open(target_path, "r", encoding="utf-8").read() if os.path.exists(target_path) else ""
        context_slice = extract_method_source(existing_code, class_name, target_fn) if (class_name and target_fn and existing_code) else existing_code

        log(f"[TaskQueue] Spec-First synthesis for '{rel_path}' in '{repo_dir}'...")
        spec = _synthesize_spec(desc, context_slice)
        if target_fn:
            spec["func_name"] = target_fn
        fn_name = spec["func_name"]
        py_types = {"Real": "float", "Int": "int", "Bool": "bool", "String": "str"}
        sig = ", ".join(f"{k}: {py_types.get(v, 'float')}" for k, v in spec.get("params", {}).items())
        if class_name and not sig.startswith("self"):
            sig = f"self, {sig}" if sig else "self"
        ret_t = spec.get("return_type", "str")

        mem_examples = _recall_memory_context(f"TASK:{fn_name}", desc, max_failures=1, max_successes=1)
        last_err = ""
        first_rejected = ""

        for idx, temp in enumerate((0.1, 0.35, 0.6), start=1):
            err_hint = f"\nPrevious candidate rejected by Z3: {last_err}\nFix it.\n" if last_err else ""
            prompt = (
                f"Write self-contained pure Python code (NO external imports like lair_z3) implementing:\n"
                f"def {fn_name}({sig}) -> {ret_t}:\n"
                f"Requirement: {desc}\nDomain constraints: {spec.get('domain_constraints', [])}\n"
                f"Ensure EVERY path returns an explicit value and NO division by zero is possible.\n"
                f"{mem_examples}{err_hint}"
                f"Output ONLY Python code inside a ```python``` block."
            )
            if existing_code and mode == "UPDATE" and not class_name:
                prompt += f"\nPreserve existing functions:\n```python\n{existing_code}\n```"

            code = extract_code_block(ask_ollama(prompt, temp=temp), "python")
            try:
                ok, diag, _ = _verify_and_synthesize_unit(
                    code, spec, target_path, repo_dir,
                    class_name=class_name, existing_file_code=existing_code, write_outputs=True
                )
                if ok:
                    _record_episode(f"TASK:{fn_name}", prompt, code, True, "OK", rejected_code=first_rejected)
                    log(f"[TaskQueue] SUCCESS on candidate #{idx}/3: '{rel_path}' proved by Z3 + unittest!")
                    break
                if not first_rejected:
                    first_rejected = code
                last_err = diag
                _record_episode(f"TASK:{fn_name}", prompt, code, False, last_err)
                log(f"[TaskQueue] Candidate #{idx}/3 rejected by Z3: {last_err}")
            except Exception as exc:
                if not first_rejected:
                    first_rejected = code
                last_err = f"{type(exc).__name__}: {exc}"
                _record_episode(f"TASK:{fn_name}", prompt, code, False, last_err)
                log(f"[TaskQueue] Candidate #{idx}/3 error: {last_err}")

        with open(t_path, "w", encoding="utf-8") as tf:
            tf.write("\n".join(pending[1:]) + ("\n" if len(pending) > 1 else ""))
        return True
    return False

CURRICULUM_TOPICS = [
    "an industrial reactor pressure & temperature safety interlock returning ALLOW, VENT_VALVE, or EMERGENCY_SCRAM",
    "a multi-tier cloud API quota & burst arbiter returning ALLOW, DEGRADE_PRIORITY, or REJECT_429",
    "an autonomous drone battery & wind-gust return-to-home controller returning CONTINUE_MISSION, HOVER_HOLD, or RTL_ABORT",
    "a financial settlement escrow & margin solvency gate returning SETTLE, HOLD_COLLATERAL, or REJECT_INSOLVENT",
    "a distributed consensus quorum & network partition guard returning COMMIT, STEP_DOWN, or FENCE_NODE",
    "a medical infusion pump dosage & rate-of-change safety limiter returning INFUSE, CLAMP_RATE, or ALARM_STOP",
]

def run_curriculum_challenge() -> None:
    """Autonomous Curriculum Learning: generates & proves formal logic challenges in a sandbox to grow Z3 training data."""
    topic = random.choice(CURRICULUM_TOPICS)
    log(f"[Curriculum] Generating self-challenge on: {topic}...")
    spec = _synthesize_spec(f"Design a deterministic safety decision function for {topic}. Include division-by-zero safe ratios and strict bounds.")
    fn_name = spec["func_name"]
    py_types = {"Real": "float", "Int": "int", "Bool": "bool", "String": "str"}
    sig = ", ".join(f"{k}: {py_types.get(v, 'float')}" for k, v in spec.get("params", {}).items())
    ret_t = spec.get("return_type", "str")
    mem_examples = _recall_memory_context(f"CURRICULUM:{fn_name}", topic, max_failures=1, max_successes=1)

    first_rejected = ""
    last_err = ""
    fence = chr(96) * 3
    for attempt in range(1, 4):
        err_hint = f"\nPrevious attempt failed Z3 verification: {last_err}\nFix the bug.\n" if last_err else ""
        prompt = (
            f"Write self-contained pure Python code implementing:\n"
            f"def {fn_name}({sig}) -> {ret_t}:\n"
            f"Scenario: {topic}\nDomain constraints: {spec.get('domain_constraints', [])}\n"
            f"Ensure EVERY possible path returns an explicit string and NO division by zero is possible. Use a clean, flat 3-to-4 branch if/elif/else structure (no nested ifs, at most 3 parameters). Order conditions from MOST restrictive/critical to LEAST restrictive so NO branch is shadowed (zero dead branches).\n"
            f"{mem_examples}{err_hint}"
            f"Output ONLY Python code inside a {fence}python{fence} block."
        )
        code = extract_code_block(ask_ollama(prompt, temp=0.25 if attempt == 1 else 0.45), "python")
        try:
            ok, diag, _ = _verify_and_synthesize_unit(code, spec, f"/tmp/{fn_name}.py", "/tmp", write_outputs=False)
            if ok:
                _record_episode(f"CURRICULUM:{fn_name}", prompt, code, True, "OK", rejected_code=first_rejected)
                log(f"[Curriculum] SUCCESS on '{fn_name}' (attempt {attempt}/3) -> added Z3-verified sample to memory!")
                return
            if not first_rejected:
                first_rejected = code
            last_err = diag
            _record_episode(f"CURRICULUM:{fn_name}", prompt, code, False, diag)
            log(f"[Curriculum] Attempt {attempt}/2 rejected on '{fn_name}': {diag[:160]}")
        except Exception as exc:
            if not first_rejected:
                first_rejected = code
            last_err = f"{type(exc).__name__}: {exc}"
            _record_episode(f"CURRICULUM:{fn_name}", prompt, code, False, last_err)

def run_safe_self_improvement() -> None:
    """Improves one targeted method of LairEngine per cycle with 2-pass Z3/unittest feedback loop & episodic memory."""
    engine_file = os.path.join(LAIR_REPO, "lair_z3", "engine.py")
    trusted_tests = os.path.join(LAIR_REPO, "tests", "test_lair_z3.py")
    py_bin = os.path.join(LAIR_REPO, ".venv", "bin", "python")
    if not os.path.exists(py_bin):
        py_bin = sys.executable
    if not os.path.exists(engine_file) or not os.path.exists(trusted_tests):
        return

    log("Idle with ENABLE_SELF_IMPROVE active -> starting targeted self-improvement on LairEngine...")
    subprocess.run(["git", "-C", LAIR_REPO, "checkout", "-B", "self-improve"], check=False)
    orig_engine = open(engine_file, "r", encoding="utf-8").read()
    orig_tests = open(trusted_tests, "r", encoding="utf-8").read()

    t0 = time.perf_counter()
    base_res = subprocess.run(
        [py_bin, "-m", "unittest", "discover", "-s", "tests"],
        cwd=LAIR_REPO, capture_output=True, text=True
    )
    base_dt = time.perf_counter() - t0
    if base_res.returncode != 0:
        log("Self-improve aborted: baseline unit tests failed.")
        return

    target_methods = ["_eval_z3_expr", "extract_ast_sketches", "extract_brace_lang_sketches"]
    target_method = target_methods[int(time.time()) % len(target_methods)]
    method_slice = extract_method_source(orig_engine, "LairEngine", target_method) or orig_engine
    mem_ctx = _recall_memory_context(target_method, method_slice, max_failures=2, max_successes=1)
    fence = chr(96) * 3

    base_prompt = (
        f"You are a senior Python formal-verification engineer optimizing `{target_method}` in `LairEngine`.\n"
        f"Available attributes on `self`: var_types, vars_before, vars_after, domain_constraints, div_guards, patchwork, invariants, pullbacks, diagrams, cocones, meta_rules, regimes.\n"
        f"Provide ONE safe improvement (e.g., faster Z3 caching, tighter type inference, or cleaner parsing).\n"
        f"CRITICAL: Keep exact method signature, behavior, and return types. Output ONLY `def {target_method}(...):` inside a {fence}python{fence} block.\n"
        f"{mem_ctx}\n"
        f"Current method:\n{fence}python\n{method_slice}\n{fence}"
    )

    feedback_history = ""
    last_candidate = ""
    first_rejected = ""
    max_attempts = 2

    for attempt in range(1, max_attempts + 1):
        prompt = base_prompt
        if feedback_history:
            prompt += (
                f"\n\nPREVIOUS ATTEMPT FAILED VERIFICATION:\n{feedback_history}\n\n"
                f"Previous rejected code:\n{fence}python\n{last_candidate}\n{fence}\n"
                f"Fix the exact issue reported above and output ONLY the corrected `def {target_method}(...):` inside a {fence}python{fence} block."
            )

        log(f"  -> Optimizing LairEngine.{target_method} (attempt {attempt}/{max_attempts})...")
        candidate_method = extract_code_block(ask_ollama(prompt), "py")
        last_candidate = candidate_method

        try:
            updated_engine = replace_method_in_source(orig_engine, "LairEngine", target_method, candidate_method)
            compile(updated_engine, engine_file, "exec")
        except Exception as exc:
            if not first_rejected:
                first_rejected = candidate_method
            feedback_history = f"Syntax/AST replacement error: {type(exc).__name__}: {exc}"
            _record_episode(target_method, prompt, candidate_method, False, feedback_history)
            log(f"Self-improve attempt {attempt}/{max_attempts} syntax error on `{target_method}`: {exc}")
            continue

        with open(engine_file, "w", encoding="utf-8") as f:
            f.write(updated_engine)

        if open(trusted_tests, "r", encoding="utf-8").read() != orig_tests:
            with open(engine_file, "w", encoding="utf-8") as f:
                f.write(orig_engine)
            log("Self-improve REJECTED: trusted test suite was altered.")
            return

        passed, new_dt, diag = _run_full_verification(py_bin, engine_file, target_method, base_dt)
        if passed:
            _record_episode(target_method, prompt, candidate_method, True, "OK", rejected_code=first_rejected)
            log(f"SELF-IMPROVE SUCCESS on `{target_method}` at attempt {attempt}/{max_attempts} ({new_dt:.3f}s vs {base_dt:.3f}s baseline).")
            subprocess.run(["git", "-C", LAIR_REPO, "add", "lair_z3/engine.py"], check=False)
            subprocess.run(["git", "-C", LAIR_REPO, "commit", "-m", f"self-improve: refine LairEngine.{target_method}"], check=False)
            subprocess.run(["git", "-C", LAIR_REPO, "push", "-u", "origin", "self-improve"], check=False)
            return

        if not first_rejected:
            first_rejected = candidate_method
        with open(engine_file, "w", encoding="utf-8") as f:
            f.write(orig_engine)
        feedback_history = diag
        _record_episode(target_method, prompt, candidate_method, False, diag)
        log(f"Self-improve attempt {attempt}/{max_attempts} REJECTED on `{target_method}` (dt={new_dt:.3f}s): {diag.splitlines()[0]}")

def check_model_lifecycle() -> None:
    global MODEL
    worker_dir = os.path.join(LAIR_REPO, "worker")
    gguf_path = os.path.join(worker_dir, "PiFarn-Lair-3B.gguf")
    modelfile_path = os.path.join(worker_dir, "Modelfile.PiFarn-Lair-3B")
    state_path = os.path.join(worker_dir, ".dataset_state.json")

    if os.path.exists(gguf_path) and os.path.exists(modelfile_path):
        log("[ModelLifecycle] New 'PiFarn-Lair-3B.gguf' detected -> importing into Ollama...")
        res = subprocess.run(["ollama", "create", "pifarn-lair:3b", "-f", modelfile_path], cwd=worker_dir, capture_output=True, text=True)
        if res.returncode == 0:
            os.replace(gguf_path, os.path.join(worker_dir, f"PiFarn-Lair-3B_{time.strftime('%Y%m%d_%H%M')}.gguf.loaded"))
            MODEL = "pifarn-lair:3b"
            log("[ModelLifecycle] SUCCESS: switched active worker model to 'pifarn-lair:3b'!")

    if not os.path.exists(MEMORY_FILE):
        return
    passed_count = sum(1 for l in open(MEMORY_FILE, encoding="utf-8") if l.strip() and '"passed": true' in l)
    last_exported = 0
    if os.path.exists(state_path):
        try:
            last_exported = int(json.load(open(state_path, encoding="utf-8")).get("last_passed_count", 0))
        except Exception:
            last_exported = 0

    if passed_count >= last_exported + 50:
        from train_lora_gguf import export_dataset
        extra = [WORKSPACE_DIR] if os.path.abspath(WORKSPACE_DIR) != os.path.abspath(LAIR_REPO) else []
        total = export_dataset(extra_scan_dirs=extra)
        with open(state_path, "w", encoding="utf-8") as sf:
            json.dump({"last_passed_count": passed_count, "total_exported": total, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, sf)
        with open(os.path.join(worker_dir, "READY_FOR_LORA_TRAIN.json"), "w", encoding="utf-8") as rf:
            json.dump({"ready": True, "samples": total, "dataset": os.path.join(worker_dir, "pifarn_lair_dataset.jsonl")}, rf, indent=2)
        log(f"[ModelLifecycle] Dataset auto-exported ({total} Z3-verified samples) -> READY_FOR_LORA_TRAIN.json")

def main() -> None:
    log(f"Lair Agnostic 24/7 Worker active (model={MODEL}, workspace={WORKSPACE_DIR}). Watching '{TASKS_FILE}' + Curriculum + Self-Improve...")
    cycle = 0
    while True:
        try:
            if os.path.exists(PAUSE_FILE):
                time.sleep(10)
                continue
            check_model_lifecycle()
            if not process_task_queue() and os.path.exists(SELF_IMPROVE_FLAG):
                cycle += 1
                if cycle % 2 == 1:
                    run_curriculum_challenge()
                else:
                    run_safe_self_improvement()
            time.sleep(20)
        except Exception as exc:
            log(f"Worker loop error: {exc}")
            time.sleep(15)

if __name__ == "__main__":
    main()


