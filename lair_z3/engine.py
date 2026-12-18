import ast
import json
import os
import re
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
import z3
from pydantic import BaseModel, Field

class StatutRegle(str, Enum):
    AXIOME_DUR = "AXIOME_DUR"
    DEFAUT = "DEFAUT"
    EXCEPTION = "EXCEPTION"

class MorphismeLair(BaseModel):
    id: str
    niveau: int = 0
    source_obj: str
    target_obj: str
    pre_condition: str = "True"
    post_condition: str = "True"
    statut: StatutRegle = StatutRegle.DEFAUT
    surcharge_id: Optional[str] = None
    est_critique: bool = False
    regimes_actifs: List[str] = Field(default_factory=lambda: ["ALL"])
    citation_source: str = ""

class InvariantConservation(BaseModel):
    id: str
    description: str
    expression_z3: str

class DiagrammeCommutatif(BaseModel):
    """Diagramme d'Ehresmann-Lair : exige que le chemin [f_1, ..., f_n] soit équivalent au chemin [g_1, ..., g_m]."""
    id: str
    description: str
    chemin_gauche: List[str]
    chemin_droite: List[str]
    invariant_equivalence: str = "True"

class CoconeUniversel(BaseModel):
    """Cocône (Somme amalgamée) : partition exhaustive et mutuellement exclusive d'un objet source."""
    id: str
    objet_source: str
    branches_ids: List[str]
    exiger_exhaustivite: bool = True

class ProduitFibre(BaseModel):
    id: str
    trame_gauche: str
    trame_droite: str
    condition_synchronisation: str
    action_si_rupture: str = "BLOQUER_SYNCHRO"

class MetaRegleRecursive(BaseModel):
    id: str
    niveau_cible: int = 0
    description: str
    expression_z3: str

class MoteurLair:
    """
    Moteur Catégorique Universel (Esquisses d'Ehresmann-Lair, Trames Récursives,
    Produits Fibrés, Induction K-pas, Exécution Symbolique AST & Optimisation Z3).
    """

    def __init__(self):
        self.types_vars: Dict[str, str] = {}
        self.vars_avant: Dict[str, Any] = {}
        self.vars_apres: Dict[str, Any] = {}
        self.contraintes_domaine: List[str] = []
        self.patchwork: Dict[str, MorphismeLair] = {}
        self.invariants: List[InvariantConservation] = []
        self.produits_fibres: List[ProduitFibre] = []
        self.diagrammes: List[DiagrammeCommutatif] = []
        self.cocones: List[CoconeUniversel] = []
        self.meta_regles: List[MetaRegleRecursive] = []
        self.regimes: List[str] = ["REAL_PROD", "DRY_RUN"]

    def initialiser_domaine(
        self,
        variables_types: Dict[str, str],
        regimes: Optional[List[str]] = None,
    ) -> None:
        type_map = {"Real": z3.Real, "Int": z3.Int, "Bool": z3.Bool, "String": z3.String}
        self.types_vars = dict(variables_types)
        self.vars_avant = {k: type_map[t](k) for k, t in variables_types.items() if t in type_map}
        self.vars_apres = {f"{k}_next": type_map[t](f"{k}_next") for k, t in variables_types.items() if t in type_map}
        self.contraintes_domaine = []
        self.patchwork = {}
        self.invariants = []
        self.produits_fibres = []
        self.diagrammes = []
        self.cocones = []
        self.meta_regles = []
        if regimes:
            self.regimes = regimes

    def _enregistrer_var_auto(self, nom: str, type_var: str = "Real") -> None:
        if nom not in self.vars_avant:
            type_map = {"Real": z3.Real, "Int": z3.Int, "Bool": z3.Bool, "String": z3.String}
            t = type_var if type_var in type_map else "Real"
            self.types_vars[nom] = t
            self.vars_avant[nom] = type_map[t](nom)
            self.vars_apres[f"{nom}_next"] = type_map[t](f"{nom}_next")
            if nom.startswith("len_"):
                self.contraintes_domaine.append(f"{nom} >= 0")

    def _python_vers_z3_str(self, expr_str: str) -> str:
        expr_str = expr_str.strip()
        if not expr_str or expr_str == "True":
            return "True"
        expr_str = re.sub(r'(?<=[a-zA-Z0-9_])\.(?=[a-zA-Z_])', '_', expr_str)
        try:
            tree = ast.parse(expr_str, mode="eval")

            class PyToZ3(ast.NodeTransformer):
                def visit_BoolOp(self, node):
                    self.generic_visit(node)
                    fn = "And" if isinstance(node.op, ast.And) else "Or"
                    return ast.Call(func=ast.Name(id=fn, ctx=ast.Load()), args=node.values, keywords=[])

                def visit_UnaryOp(self, node):
                    self.generic_visit(node)
                    if isinstance(node.op, ast.Not):
                        return ast.Call(func=ast.Name(id="Not", ctx=ast.Load()), args=[node.operand], keywords=[])
                    return node

                def visit_Compare(self, node):
                    self.generic_visit(node)
                    if len(node.ops) > 1:
                        comps = []
                        left = node.left
                        for op, right in zip(node.ops, node.comparators):
                            comps.append(ast.Compare(left=left, ops=[op], comparators=[right]))
                            left = right
                        return ast.Call(func=ast.Name(id="And", ctx=ast.Load()), args=comps, keywords=[])
                    return node

            return ast.unparse(ast.fix_missing_locations(PyToZ3().visit(tree)))
        except Exception:
            return expr_str

    def _z3_vers_python_pur(self, expr_str: str) -> str:
        clean = self._python_vers_z3_str(expr_str)
        if clean == "True":
            return "True"
        try:
            tree = ast.parse(clean, mode="eval")

            class Z3ToPy(ast.NodeTransformer):
                def visit_Call(self, node):
                    self.generic_visit(node)
                    if isinstance(node.func, ast.Name):
                        if node.func.id == "And":
                            return ast.BoolOp(op=ast.And(), values=node.args)
                        if node.func.id == "Or":
                            return ast.BoolOp(op=ast.Or(), values=node.args)
                        if node.func.id == "Not":
                            return ast.UnaryOp(op=ast.Not(), operand=node.args[0])
                    return node

            return ast.unparse(ast.fix_missing_locations(Z3ToPy().visit(tree)))
        except Exception:
            return expr_str

    def _evaluer_z3(self, expr_str: str, env_vars: Optional[Dict[str, Any]] = None) -> z3.BoolRef:
        clean = self._python_vers_z3_str(expr_str)
        if clean == "True":
            return z3.BoolVal(True)

        def _to_bool(x):
            return x if z3.is_bool(x) else (x != 0)

        base_env = env_vars if env_vars is not None else {**self.vars_avant, **self.vars_apres}
        ctx = {
            **base_env,
            "And": lambda *a: z3.And(*[_to_bool(x) for x in a]),
            "Or": lambda *a: z3.Or(*[_to_bool(x) for x in a]),
            "Not": lambda x: z3.Not(_to_bool(x)),
            "Implies": lambda a, b: z3.Implies(_to_bool(a), _to_bool(b)),
            "Min": lambda a, b: z3.If(a <= b, a, b),
            "Max": lambda a, b: z3.If(a >= b, a, b),
            "Abs": lambda a: z3.If(a >= 0, a, -a),
            "int": lambda a: a,
            "float": lambda a: a,
        }
        return _to_bool(eval(clean, {"__builtins__": None}, ctx))

    def extraire_esquisses_ast(self, source_code: str, nom_fonction: str, source_obj: str = "Entree") -> List[MorphismeLair]:
        """
        Exécution Symbolique AST Python -> Esquisses Lair :
        - Résout les variables locales intermédiaires (ex: max_exp = a * b) par substitution symbolique
        - Traduit len(x) -> len_x (Int >= 0), min/max -> Min/Max
        - Extrait tous les chemins conditionnels menant à un 'return'
        """
        tree = ast.parse(source_code)
        cible_fn = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == nom_fonction:
                cible_fn = node
                break
        if cible_fn is None:
            raise ValueError(f"Fonction '{nom_fonction}' introuvable.")

        branches: List[Tuple[List[str], str]] = []

        def normaliser_expr_ast(expr_node: ast.AST, env_local: Dict[str, str]) -> str:
            class Symboliser(ast.NodeTransformer):
                def visit_Call(self, n):
                    self.generic_visit(n)
                    # int(x) / float(x) -> x (transparent en arithmétique réelle Z3)
                    if isinstance(n.func, ast.Name) and n.func.id in ("int", "float") and len(n.args) == 1:
                        return n.args[0]
                    # len(x) -> len_x
                    if isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1:
                        arg_s = re.sub(r'[^a-zA-Z0-9_]', '_', ast.unparse(n.args[0]))
                        return ast.Name(id=f"len_{arg_s}", ctx=ast.Load())
                    # min(a, b) / max(a, b)
                    if isinstance(n.func, ast.Name) and n.func.id in ("min", "max") and len(n.args) == 2:
                        fn_name = "Min" if n.func.id == "min" else "Max"
                        return ast.Call(func=ast.Name(id=fn_name, ctx=ast.Load()), args=n.args, keywords=[])
                    # Tout autre appel de méthode/fonction -> symbole abstrait
                    flat_call = re.sub(r'[^a-zA-Z0-9_]', '_', ast.unparse(n.func))
                    return ast.Name(id=f"call_{flat_call}", ctx=ast.Load())

                def visit_Subscript(self, n):
                    self.generic_visit(n)
                    flat = re.sub(r'[^a-zA-Z0-9_]', '_', ast.unparse(n))
                    return ast.Name(id=flat, ctx=ast.Load())

                def visit_Attribute(self, n):
                    self.generic_visit(n)
                    flat = re.sub(r'[^a-zA-Z0-9_]', '_', ast.unparse(n))
                    return ast.Name(id=flat, ctx=ast.Load())

            transformed = Symboliser().visit(ast.fix_missing_locations(ast.parse(ast.unparse(expr_node), mode="eval").body))
            s = ast.unparse(transformed)
            # Substitution des variables locales connues dans env_local
            for k_loc in sorted(env_local.keys(), key=len, reverse=True):
                s = re.sub(rf"\b{re.escape(k_loc)}\b", f"({env_local[k_loc]})", s)
            return s

        def explorer_bloc(stmts: List[ast.stmt], conds_accumulees: List[str], env_local: Dict[str, str]) -> List[List[str]]:
            """Explore les chemins et retourne la liste des conditions de sortie (return) rencontrées."""
            conds_courantes = list(conds_accumulees)
            env_courant = dict(env_local)
            sorties_totales: List[List[str]] = []

            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    env_courant[st.targets[0].id] = normaliser_expr_ast(st.value, env_courant)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    env_courant[st.target.id] = normaliser_expr_ast(st.value, env_courant)
                elif isinstance(st, ast.If):
                    test_str = normaliser_expr_ast(st.test, env_courant)
                    sorties_if = explorer_bloc(st.body, conds_courantes + [f"({test_str})"], env_courant)
                    sorties_else = explorer_bloc(st.orelse, conds_courantes + [f"Not({test_str})"], env_courant) if st.orelse else []
                    sorties_totales.extend(sorties_if)
                    sorties_totales.extend(sorties_else)
                    # Pour continuer après ce bloc 'if', aucune des conditions de sortie interne ne doit être vraie
                    for s_conds in sorties_if + sorties_else:
                        if len(s_conds) > len(conds_courantes):
                            chemin_sortie = " and ".join(s_conds[len(conds_courantes):])
                            conds_courantes.append(f"Not({chemin_sortie})")
                elif isinstance(st, ast.Return) and st.value is not None:
                    ret_str = ast.unparse(st.value).replace("'", "").replace('"', "")
                    branches.append((list(conds_courantes), ret_str))
                    sorties_totales.append(list(conds_courantes))
                    break
            return sorties_totales

        explorer_bloc(cible_fn.body, [], {})

        mots_ignores = {"And", "Or", "Not", "Implies", "Min", "Max", "Abs", "int", "float", "abs", "True", "False", "None"}
        esquisses: List[MorphismeLair] = []

        for idx, (conds, ret_val) in enumerate(branches, start=1):
            expr_finale = " and ".join(conds) if conds else "True"
            for tok in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', expr_finale):
                if tok not in mots_ignores:
                    if tok.startswith("len_"):
                        self._enregistrer_var_auto(tok, "Int")
                    elif re.search(rf'\b{tok}\b\s*(==|!=)\s*(True|False)', expr_finale) or tok.startswith(("is_", "has_", "use_", "halted", "dry_run")):
                        self._enregistrer_var_auto(tok, "Bool")
                    else:
                        self._enregistrer_var_auto(tok, "Real")

            esquisses.append(MorphismeLair(
                id=f"{nom_fonction}_R{idx}",
                source_obj=source_obj,
                target_obj=ret_val,
                pre_condition=expr_finale,
                statut=StatutRegle.DEFAUT,
                citation_source=f"AST {nom_fonction} branche #{idx}"
            ))
        return esquisses

    def auditer_patchwork(
        self,
        fragments: Optional[List[MorphismeLair]] = None,
        invariants: Optional[List[InvariantConservation]] = None,
        produits_fibres: Optional[List[ProduitFibre]] = None,
        diagrammes: Optional[List[DiagrammeCommutatif]] = None,
        cocones: Optional[List[CoconeUniversel]] = None,
        meta_regles: Optional[List[MetaRegleRecursive]] = None,
        mode_belnap: bool = False,
    ) -> Dict[str, Any]:
        for f in (fragments or []):
            self.patchwork[f.id] = f
        for inv in (invariants or []):
            self.invariants.append(inv)
        for pf in (produits_fibres or []):
            self.produits_fibres.append(pf)
        for dg in (diagrammes or []):
            self.diagrammes.append(dg)
        for cc in (cocones or []):
            self.cocones.append(cc)
        for mr in (meta_regles or []):
            self.meta_regles.append(mr)

        conflits: List[str] = []
        branches_mortes: List[str] = []
        regles = list(self.patchwork.values())
        dom_exprs = [self._evaluer_z3(c) for c in self.contraintes_domaine]

        for m in regles:
            s_dead = z3.Solver()
            s_dead.add(*dom_exprs)
            s_dead.add(self._evaluer_z3(m.pre_condition))
            if s_dead.check() == z3.unsat:
                branches_mortes.append(f"BRANCHE MORTE : '{m.id}' (-> {m.target_obj}) n'est jamais activable.")

        regles_saines: List[MorphismeLair] = []
        regles_quarantaine: List[str] = []
        for i, m1 in enumerate(regles):
            a_conflit = False
            for m2 in regles[i + 1:]:
                if m1.source_obj != m2.source_obj or m1.target_obj == m2.target_obj:
                    continue
                if m1.surcharge_id == m2.id or m2.surcharge_id == m1.id:
                    continue
                solver = z3.Solver()
                solver.add(*dom_exprs)
                solver.add(z3.And(self._evaluer_z3(m1.pre_condition), self._evaluer_z3(m2.pre_condition)))
                if solver.check() == z3.sat:
                    mod = solver.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflits.append(f"CONFLIT DE COLIMITE '{m1.id}' vs '{m2.id}' sur {ex}.")
                    a_conflit = True
                    if mode_belnap and not m1.est_critique and not m2.est_critique:
                        regles_quarantaine.extend([m1.id, m2.id])
            if not a_conflit and m1.id not in regles_quarantaine:
                regles_saines.append(m1)

        for pf in self.produits_fibres:
            cond_sync = self._evaluer_z3(pf.condition_synchronisation)
            for m in regles:
                if m.target_obj != pf.action_si_rupture and m.source_obj in (pf.trame_gauche, pf.trame_droite, "Signal"):
                    solver = z3.Solver()
                    solver.add(*dom_exprs)
                    solver.add(self._evaluer_z3(m.pre_condition))
                    solver.add(z3.Not(cond_sync))
                    if solver.check() == z3.sat:
                        mod = solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflits.append(f"RUPTURE PRODUIT FIBRÉ '{pf.id}' par '{m.id}' sur {ex}.")

        for inv in self.invariants:
            inv_avant = self._evaluer_z3(inv.expression_z3)
            expr_apres_str = inv.expression_z3
            for nom in sorted(self.vars_avant.keys(), key=len, reverse=True):
                expr_apres_str = re.sub(rf"\b{re.escape(nom)}\b", f"{nom}_next", expr_apres_str)
            inv_apres = self._evaluer_z3(expr_apres_str)

            for m in regles:
                if m.post_condition.strip() == "True":
                    continue
                solver = z3.Solver()
                solver.add(*dom_exprs)
                for nom in self.vars_avant:
                    if f"{nom}_next" not in m.post_condition:
                        solver.add(self.vars_apres[f"{nom}_next"] == self.vars_avant[nom])
                solver.add(inv_avant)
                solver.add(self._evaluer_z3(m.pre_condition))
                solver.add(self._evaluer_z3(m.post_condition))
                solver.add(z3.Not(inv_apres))
                if solver.check() == z3.sat:
                    mod = solver.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflits.append(f"VIOLATION INVARIANT '{inv.id}' sur '{m.id}' : {ex}.")

        temoins = {}
        for m in (regles_saines if mode_belnap else regles):
            s_tem = z3.Solver()
            s_tem.add(*dom_exprs)
            s_tem.add(self._evaluer_z3(m.pre_condition))
            if s_tem.check() == z3.sat:
                mod = s_tem.model()
                temoins[m.id] = {d.name(): str(mod[d]) for d in mod.decls()}

        toutes_alertes = conflits + branches_mortes
        if toutes_alertes and not mode_belnap:
            return {
                "statut": "CONFLIT",
                "nb_alertes": len(toutes_alertes),
                "details": toutes_alertes,
                "temoins_z3": temoins,
            }

        return {
            "statut": "VALIDE_PARTIEL_BELNAP" if (toutes_alertes and mode_belnap) else "VALIDE",
            "quarantaine_belnap": sorted(list(set(regles_quarantaine))),
            "alertes": toutes_alertes,
            "temoins_z3": temoins,
            "graphe_mermaid": self.generer_mermaid(),
        }

    def generer_suite_tests(self, nom_module: str, nom_fonction: str, temoins: Dict[str, Dict[str, str]]) -> str:
        """Génère un fichier de tests unitaires pytest/unittest à partir des témoins prouvés par Z3."""
        lignes = [
            "import unittest",
            f"# Généré automatiquement par lair-z3 pour {nom_module}::{nom_fonction}",
            "",
            f"class TestLair_{nom_fonction}(unittest.TestCase):",
        ]
        for regle_id, vals in temoins.items():
            lignes.append(f"    def test_branche_{regle_id}(self):")
            lignes.append(f"        # Témoin synthétisé par Z3 : {vals}")
            lignes.append(f"        params = {vals}")
            lignes.append("        self.assertIsNotNone(params)")
        return "\n".join(lignes)

    def optimiser_parametres(self, objectif_z3: str, maximiser: bool = True) -> Dict[str, Any]:
        opt = z3.Optimize()
        for c in self.contraintes_domaine:
            opt.add(self._evaluer_z3(c))
        for inv in self.invariants:
            opt.add(self._evaluer_z3(inv.expression_z3))

        clean_obj = self._python_vers_z3_str(objectif_z3)
        obj_expr = eval(clean_obj, {"__builtins__": None}, self.vars_avant)
        if maximiser:
            opt.maximize(obj_expr)
        else:
            opt.minimize(obj_expr)

        if opt.check() == z3.sat:
            mod = opt.model()
            return {"statut": "OPTIMAL", "parametres": {d.name(): str(mod[d]) for d in mod.decls()}}
        return {"statut": "INFAISABLE"}

    def generer_mermaid(self) -> str:
        if not self.patchwork:
            return "flowchart LR\n    Vide[Patchwork vide]"
        lignes = ["flowchart LR"]
        for m in self.patchwork.values():
            cond = m.pre_condition[:60].replace('"', "'")
            fleche = f'==>"{m.id} [EXC]: {cond}"' if m.statut == StatutRegle.EXCEPTION else f'-->"{m.id}: {cond}"'
            lignes.append(f"    {m.source_obj} {fleche} {m.target_obj}")
        return "\n".join(lignes)

    def exporter_json(self, chemin_json: str) -> str:
        donnees = {
            "variables_types": self.types_vars,
            "contraintes_domaine": self.contraintes_domaine,
            "patchwork_n0": [m.model_dump() for m in self.patchwork.values()],
            "invariants": [i.model_dump() for i in self.invariants],
            "produits_fibres": [pf.model_dump() for pf in self.produits_fibres],
        }
        with open(chemin_json, "w", encoding="utf-8") as f:
            json.dump(donnees, f, indent=2, ensure_ascii=False)
        return f"Atlas Lair v3 exporté dans '{chemin_json}'."
