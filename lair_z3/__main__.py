import ast
import json
import os
import re
import sys
from rich.console import Console
from rich.panel import Panel
from .engine import LairEngine, LairMorphism, ConservationInvariant, Pullback

console = Console()

def main():
    llm_feedback = "--llm-feedback" in sys.argv
    belnap_mode = "--belnap" in sys.argv
    clean_args = [a for a in sys.argv if a not in ("--llm-feedback", "--belnap")]

    if len(clean_args) < 3:
        console.print(
            "[bold red]Usage:[/bold red]\n"
            "  lair-z3 audit <file.(py|rs|cpp|c|ts|js|go|java)> [function] [--llm-feedback]\n"
            "  lair-z3 graph <file.(py|rs|cpp|c|ts|js|go|java)> [function]\n"
            "  lair-z3 export <file.(py|rs|cpp|c|ts|js|go|java)> [function]\n"
            "  lair-z3 testgen <file.py> [function]\n"
            "  lair-z3 merge <frame1.lair.json> <frame2.lair.json> [--belnap]\n"
            "  lair-z3 compile <frame.lair.json> --lang <rust|cpp|ts|python>"
        )
        sys.exit(1)

    cmd = clean_args[1].lower()
    exit_code = 0

    if cmd == "compile":
        json_file = clean_args[2]
        if not os.path.exists(json_file):
            console.print(f"[bold red]Error: file '{json_file}' not found.[/bold red]")
            sys.exit(1)
        lang = "rust"
        if "--lang" in clean_args:
            idx = clean_args.index("--lang")
            if idx + 1 < len(clean_args):
                lang = clean_args[idx + 1]
        engine = LairEngine()
        with open(json_file, "r", encoding="utf-8") as fp:
            d = json.load(fp)
        engine.init_domain(d.get("variable_types", {}))
        engine.patchwork = {x["id"]: LairMorphism(**x) for x in d.get("patchwork_n0", [])}
        compiled = engine.compile_to_language(lang=lang)
        console.print(Panel(compiled, title=f"Lair Realization Functor -> {lang.upper()}", border_style="cyan"))
        return

    if cmd == "merge":
        if len(clean_args) < 4:
            console.print("[bold red]Usage: lair-z3 merge <frame1.json> <frame2.json> [--belnap][/bold red]")
            sys.exit(1)
        f1, f2 = clean_args[2], clean_args[3]
        for fpath in (f1, f2):
            if not os.path.exists(fpath):
                console.print(f"[bold red]Error: file '{fpath}' not found.[/bold red]")
                sys.exit(1)
        engine = LairEngine()
        with open(f1, "r", encoding="utf-8") as fp:
            d1 = json.load(fp)
        engine.init_domain(d1.get("variable_types", {}))
        engine.domain_constraints = d1.get("domain_constraints", [])
        engine.audit_patchwork(
            fragments=[LairMorphism(**x) for x in d1.get("patchwork_n0", [])],
            invariants=[ConservationInvariant(**x) for x in d1.get("invariants", [])],
            pullbacks=[Pullback(**x) for x in d1.get("pullbacks", [])],
            belnap_mode=belnap_mode,
            reset=True,
        )
        with open(f2, "r", encoding="utf-8") as fp:
            d2 = json.load(fp)
        for k, t in d2.get("variable_types", {}).items():
            engine._register_auto_var(k, t)
        verdict = engine.audit_patchwork(
            fragments=[LairMorphism(**x) for x in d2.get("patchwork_n0", [])],
            invariants=[ConservationInvariant(**x) for x in d2.get("invariants", [])],
            pullbacks=[Pullback(**x) for x in d2.get("pullbacks", [])],
            belnap_mode=belnap_mode,
            reset=False,
        )
        color = "green" if verdict["status"].startswith("VALID") else "yellow"
        console.print(Panel(json.dumps(verdict, indent=2), title=f"Patchwork (Colimit): {f1} + {f2}", border_style=color))
        if verdict["status"] == "CONFLICT":
            sys.exit(2)
        return

    filepath = clean_args[2]
    if not os.path.exists(filepath):
        console.print(f"[bold red]Error: file '{filepath}' not found.[/bold red]")
        sys.exit(1)

    target_fn = clean_args[3] if len(clean_args) > 3 else None
    ext = os.path.splitext(filepath)[1].lower().lstrip(".") or "py"

    with open(filepath, "r", encoding="utf-8") as f:
        src = f.read()

    if target_fn:
        functions = [target_fn]
    elif ext == "py":
        tree = ast.parse(src)
        functions = [
            n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not n.name.endswith("_old")
            and any(isinstance(sub, ast.If) for sub in ast.walk(n))
            and any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(n))
        ]
    else:
        patterns = [
            r'\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:<[^>]+>)?\s*\(',
            r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:<[^>]+>)?\s*\(',
            r'\bfunc\s+(?:\([^)]+\)\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
            r'\b(?:bool|int|int64_t|double|float|void|char\s*\*|std::string|String)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
        ]
        found = []
        for pat in patterns:
            found.extend(re.findall(pat, src))
        functions = [fn for fn in dict.fromkeys(found) if fn not in ("if", "while", "for", "switch", "main")]

    if not functions:
        console.print(f"[bold red]Error: no branching functions found in '{filepath}'.[/bold red]")
        sys.exit(1)

    for fn in functions:
        engine = LairEngine()
        try:
            sketches = engine.extract_sketches(src, fn, lang=ext, source_obj=fn)
            verdict = engine.audit_patchwork(sketches)
            if cmd == "graph":
                console.print(Panel(verdict.get("mermaid_graph", ""), title=f"Mermaid Graph ({ext.upper()}): {fn}", border_style="cyan"))
            elif cmd == "export":
                out_json = f"{fn}.lair.json"
                console.print(engine.export_json(out_json))
            elif cmd == "testgen":
                if ext != "py":
                    console.print("[bold red]Error: executable testgen currently supports Python (.py) targets.[/bold red]")
                    sys.exit(1)
                test_code = engine.generate_test_suite(filepath, fn, verdict.get("z3_witnesses", {}))
                out_test = f"test_lair_{fn}.py"
                with open(out_test, "w", encoding="utf-8") as ft:
                    ft.write(test_code)
                console.print(f"[bold green]✅ Executable test suite synthesized into '{out_test}'.[/bold green]")
            else:
                if llm_feedback:
                    if verdict["status"] == "VALID":
                        print(f"LAIR_Z3_AUDIT_OK: {filepath}::{fn} ({len(sketches)} reachable branches verified).")
                    else:
                        print(f"LAIR_Z3_AUDIT_FAILED: {filepath}::{fn}")
                        for err in verdict.get("details", verdict.get("alerts", [])):
                            print(f"- {err}")
                        print("ACTION REQUIRED: Fix the logical conflicts, dead branches, or division-by-zero risks above while preserving function signature.")
                        exit_code = 2
                else:
                    color = "green" if verdict["status"] == "VALID" else "yellow"
                    console.print(Panel(
                        json.dumps(verdict, indent=2),
                        title=f"Lair + Z3 Polyglot Audit [{ext.upper()}]: {filepath}::{fn} ({len(sketches)} branches)",
                        border_style=color
                    ))
                    if verdict["status"] == "CONFLICT":
                        exit_code = 2
        except Exception as e:
            console.print(f"[bold red]Audit failed for {filepath}::{fn} -> {type(e).__name__}: {e}[/bold red]")
            exit_code = 1

    if exit_code != 0:
        sys.exit(exit_code)

if __name__ == "__main__":
    main()

