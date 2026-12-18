import ast
import json
import os
import sys
from rich.console import Console
from rich.panel import Panel
from .engine import MoteurLair, MorphismeLair, InvariantConservation, ProduitFibre

console = Console()

def main():
    if len(sys.argv) < 3:
        console.print(
            "[bold red]Usage :[/bold red]\n"
            "  lair-z3 audit <fichier.py> [fonction]\n"
            "  lair-z3 graph <fichier.py> [fonction]\n"
            "  lair-z3 export <fichier.py> [fonction]\n"
            "  lair-z3 testgen <fichier.py> [fonction]\n"
            "  lair-z3 merge <trame1.lair.json> <trame2.lair.json> [--belnap]"
        )
        sys.exit(1)

    cmd = sys.argv[1].lower()

    if cmd == "merge":
        if len(sys.argv) < 4:
            console.print("[bold red]Usage : lair-z3 merge <trame1.json> <trame2.json> [--belnap][/bold red]")
            sys.exit(1)
        f1, f2 = sys.argv[2], sys.argv[3]
        mode_belnap = "--belnap" in sys.argv
        m = MoteurLair()
        with open(f1, "r", encoding="utf-8") as fp:
            d1 = json.load(fp)
        m.initialiser_domaine(d1.get("variables_types", {}))
        m.contraintes_domaine = d1.get("contraintes_domaine", [])
        m.auditer_patchwork(
            fragments=[MorphismeLair(**x) for x in d1.get("patchwork_n0", [])],
            invariants=[InvariantConservation(**x) for x in d1.get("invariants", [])],
            produits_fibres=[ProduitFibre(**x) for x in d1.get("produits_fibres", [])],
            mode_belnap=mode_belnap,
        )
        with open(f2, "r", encoding="utf-8") as fp:
            d2 = json.load(fp)
        for k, t in d2.get("variables_types", {}).items():
            m._enregistrer_var_auto(k, t)
        verdict = m.auditer_patchwork(
            fragments=[MorphismeLair(**x) for x in d2.get("patchwork_n0", [])],
            invariants=[InvariantConservation(**x) for x in d2.get("invariants", [])],
            produits_fibres=[ProduitFibre(**x) for x in d2.get("produits_fibres", [])],
            mode_belnap=mode_belnap,
        )
        couleur = "green" if verdict["statut"].startswith("VALIDE") else "yellow"
        console.print(Panel(json.dumps(verdict, indent=2, ensure_ascii=False), title=f"Patchwork (Colimite) : {f1} + {f2}", border_style=couleur))
        return

    fichier = sys.argv[2]
    fn_cible = sys.argv[3] if len(sys.argv) > 3 else None

    with open(fichier, "r", encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src)
    fonctions = [
        n.name for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not n.name.endswith("_old")
        and any(isinstance(sub, ast.If) for sub in ast.walk(n))
        and any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(n))
    ]
    if fn_cible:
        fonctions = [fn_cible]

    for fn in fonctions:
        m = MoteurLair()
        try:
            esquisses = m.extraire_esquisses_ast(src, fn, source_obj=fn)
            verdict = m.auditer_patchwork(esquisses)
            if cmd == "graph":
                console.print(Panel(verdict.get("graphe_mermaid", ""), title=f"Graphe Mermaid : {fn}", border_style="cyan"))
            elif cmd == "export":
                out_json = f"{fn}.lair.json"
                console.print(m.exporter_json(out_json))
            elif cmd == "testgen":
                mod_name = os.path.splitext(os.path.basename(fichier))[0]
                code_test = m.generer_suite_tests(mod_name, fn, verdict.get("temoins_z3", {}))
                out_test = f"test_lair_{fn}.py"
                with open(out_test, "w", encoding="utf-8") as ft:
                    ft.write(code_test)
                console.print(f"[bold green]✅ Suite de tests synthétisée dans '{out_test}'.[/bold green]")
            else:
                couleur = "green" if verdict["statut"] == "VALIDE" else "yellow"
                console.print(Panel(
                    json.dumps(verdict, indent=2, ensure_ascii=False),
                    title=f"Audit Forme Lair + Z3 : {fichier}::{fn} ({len(esquisses)} branches)",
                    border_style=couleur
                ))
        except Exception as e:
            console.print(f"[dim red]Ignoré {fn} : {e}[/dim red]")

if __name__ == "__main__":
    main()
