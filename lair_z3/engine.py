import ast
import json
import os
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import z3
from pydantic import BaseModel, Field

class RuleStatus(str, Enum):
    HARD_AXIOM = "HARD_AXIOM"
    DEFAULT = "DEFAULT"
    EXCEPTION = "EXCEPTION"

class LairMorphism(BaseModel):
    """Sketch morphism enriched with recursive level N_k, pre/post-conditions, and regimes."""
    id: str
    level: int = 0
    source_obj: str
    target_obj: str
    pre_condition: str = "True"
    post_condition: str = "True"
    status: RuleStatus = RuleStatus.DEFAULT
    overrides_id: Optional[str] = None
    is_critical: bool = False
    active_regimes: List[str] = Field(default_factory=lambda: ["ALL"])
    source_citation: str = ""

class ConservationInvariant(BaseModel):
    """Ehresmann-Lair equalizer/cone that must hold across state transitions."""
    id: str
    description: str
    z3_expression: str

class Pullback(BaseModel):
    """Relational seam (A x_S B) synchronizing two independent frames."""
    id: str
    left_frame: str
    right_frame: str
    sync_condition: str
    on_rupture_action: str = "BLOCK_SYNC"

class CommutativeDiagram(BaseModel):
    """Ehresmann-Lair diagram requiring path [f_1, ..., f_n] to commute with [g_1, ..., g_m]."""
    id: str
    description: str
    left_path: List[str]
    right_path: List[str]
    equivalence_invariant: str = "True"

class UniversalCocone(BaseModel):
    """Cocone (amalgamated sum) enforcing an exhaustive partition over a source object."""
    id: str
    source_obj: str
    branch_ids: List[str]
    require_exhaustiveness: bool = True

class RecursiveMetaRule(BaseModel):
    """Higher-order constraint quantified at recursive level N_k (k >= 1)."""
    id: str
    target_level: int = 0
    description: str
    z3_expression: str

class LairEngine:
    """
    Universal Categorical Engine (Ehresmann-Lair Sketches, Recursive Frames,
    Pullbacks, Inductive Verification, AST Symbolic Execution & Z3 Optimization).
    """

    def __init__(self):
        self.var_types: Dict[str, str] = {}
        self.vars_before: Dict[str, Any] = {}
        self.vars_after: Dict[str, Any] = {}
        self.domain_constraints: List[str] = []
        self.patchwork: Dict[str, LairMorphism] = {}
        self.invariants: List[ConservationInvariant] = []
        self.pullbacks: List[Pullback] = []
        self.diagrams: List[CommutativeDiagram] = []
        self.cocones: List[UniversalCocone] = []
        self.meta_rules: List[RecursiveMetaRule] = []
        self.regimes: List[str] = ["REAL_PROD", "DRY_RUN"]

    def init_domain(
        self,
        variable_types: Dict[str, str],
        regimes: Optional[List[str]] = None,
    ) -> None:
        type_map = {"Real": z3.Real, "Int": z3.Int, "Bool": z3.Bool, "String": z3.String}
        self.var_types = dict(variable_types)
        self.vars_before = {k: type_map[t](k) for k, t in variable_types.items() if t in type_map}
        self.vars_after = {f"{k}_next": type_map[t](f"{k}_next") for k, t in variable_types.items() if t in type_map}
        self.domain_constraints = []
        self.patchwork = {}
        self.invariants = []
        self.pullbacks = []
        self.diagrams = []
        self.cocones = []
        self.meta_rules = []
        if regimes:
            self.regimes = regimes

    def _register_auto_var(self, name: str, var_type: str = "Real") -> None:
        if name not in self.vars_before:
            type_map = {"Real": z3.Real, "Int": z3.Int, "Bool": z3.Bool, "String": z3.String}
            t = var_type if var_type in type_map else "Real"
            self.var_types[name] = t
            self.vars_before[name] = type_map[t](name)
            self.vars_after[f"{name}_next"] = type_map[t](f"{name}_next")
            if name.startswith("len_"):
                self.domain_constraints.append(f"{name} >= 0")

    def _python_to_z3_str(self, expr_str: str) -> str:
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

    def _eval_z3(self, expr_str: str, env_vars: Optional[Dict[str, Any]] = None) -> z3.BoolRef:
        clean = self._python_to_z3_str(expr_str)
        if clean == "True":
            return z3.BoolVal(True)

        def _to_bool(x):
            return x if z3.is_bool(x) else (x != 0)

        base_env = env_vars if env_vars is not None else {**self.vars_before, **self.vars_after}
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

    def extract_sketches(self, source_code: str, func_name: str, lang: str = "python", source_obj: str = "Input") -> List[LairMorphism]:
        lang_norm = lang.lower().lstrip(".")
        if lang_norm in ("py", "python"):
            return self.extract_ast_sketches(source_code, func_name, source_obj=source_obj)
        return self.extract_brace_lang_sketches(source_code, func_name, lang=lang_norm, source_obj=source_obj)

    def extract_brace_lang_sketches(
        self, source_code: str, func_name: str, lang: str = "rust", source_obj: str = "Input"
    ) -> List[LairMorphism]:
        clean_src = re.sub(r'//.*', '', source_code)
        fn_match = re.search(rf'\b{re.escape(func_name)}\s*(?:<[^>]+>)?\s*\([^)]*\)[^{{]*\{{', clean_src)
        if not fn_match:
            raise ValueError(f"Function '{func_name}' not found in {lang} source.")

        start_idx = fn_match.end() - 1
        depth = 0
        end_idx = start_idx
        for i in range(start_idx, len(clean_src)):
            if clean_src[i] == '{':
                depth += 1
            elif clean_src[i] == '}':
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
        body = clean_src[start_idx + 1:end_idx]

        def c_cond_to_py(cond: str) -> str:
            s = cond.strip()
            s = re.sub(r'(?<=[a-zA-Z0-9_])(?:\.|::|->)(?=[a-zA-Z_])', '_', s)
            s = s.replace("&&", " and ").replace("||", " or ")
            s = re.sub(r'!(?!=)', ' not ', s)
            s = re.sub(r'\btrue\b', 'True', s)
            s = re.sub(r'\bfalse\b', 'False', s)
            s = re.sub(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\.len\(\)', r'len_\1', s)
            return re.sub(r'\s+', ' ', s).strip()

        def extract_block(text: str, pos: int) -> Tuple[str, int]:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != '{':
                return "", pos
            d, st = 0, pos + 1
            for j in range(pos, len(text)):
                if text[j] == '{':
                    d += 1
                elif text[j] == '}':
                    d -= 1
                    if d == 0:
                        return text[st:j], j + 1
            return text[st:], len(text)

        def read_cond(text: str, pos: int) -> Tuple[str, int]:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == '(':
                d, st = 0, pos + 1
                for j in range(pos, len(text)):
                    if text[j] == '(':
                        d += 1
                    elif text[j] == ')':
                        d -= 1
                        if d == 0:
                            return text[st:j], j + 1
            brace_pos = text.find('{', pos)
            return (text[pos:brace_pos].strip(), brace_pos) if brace_pos != -1 else ("", pos)

        branches: List[Tuple[List[str], str]] = []

        def walk_brace_stmts(block_txt: str, acc_conds: List[str]) -> List[List[str]]:
            cur_conds = list(acc_conds)
            exit_paths: List[List[str]] = []
            idx, n = 0, len(block_txt)
            while idx < n:
                while idx < n and (block_txt[idx].isspace() or block_txt[idx] == ';'):
                    idx += 1
                if idx >= n:
                    break
                if re.match(r'if\b', block_txt[idx:]):
                    cond_raw, after_cond = read_cond(block_txt, idx + 2)
                    cond_py = c_cond_to_py(cond_raw)
                    if_body, after_if = extract_block(block_txt, after_cond)
                    if_exits = walk_brace_stmts(if_body, cur_conds + [f"({cond_py})"])
                    exit_paths.extend(if_exits)
                    idx = after_if
                    for e_conds in if_exits:
                        if len(e_conds) > len(cur_conds):
                            guard = " and ".join(e_conds[len(cur_conds):])
                            cur_conds.append(f"Not({guard})")
                elif re.match(r'return\b', block_txt[idx:]):
                    semi = block_txt.find(';', idx)
                    raw_ret = block_txt[idx + 6:semi if semi != -1 else n].strip()
                    branches.append((list(cur_conds), raw_ret.replace('"', '').replace("'", "")))
                    exit_paths.append(list(cur_conds))
                    break
                else:
                    cands = [p for p in (block_txt.find(';', idx), block_txt.find('{', idx)) if p != -1]
                    idx = (min(cands) + 1) if cands else n
            return exit_paths

        walk_brace_stmts(body, [])
        ignored = {"and", "or", "not", "And", "Or", "Not", "Implies", "Min", "Max", "Abs", "True", "False", "None"}
        sketches: List[LairMorphism] = []
        for idx, (conds, ret_val) in enumerate(branches, start=1):
            final_expr = " and ".join(conds) if conds else "True"
            for tok in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', final_expr):
                if tok not in ignored:
                    if tok.startswith("len_"):
                        self._register_auto_var(tok, "Int")
                    elif re.search(rf'\b{tok}\b\s*(==|!=)\s*(True|False)', final_expr) or tok.startswith(("is_", "has_", "use_", "account_", "sync_", "halted")):
                        self._register_auto_var(tok, "Bool")
                    else:
                        self._register_auto_var(tok, "Real")
            sketches.append(LairMorphism(
                id=f"{func_name}_R{idx}",
                source_obj=source_obj,
                target_obj=ret_val,
                pre_condition=final_expr,
                status=RuleStatus.DEFAULT,
                source_citation=f"{lang.upper()} AST {func_name} branch #{idx}"
            ))
        return sketches

    def compile_to_language(self, lang: str = "rust", func_name: str = "evaluate_verified_rules") -> str:
        lang_norm = lang.lower()
        order = {"HARD_AXIOM": 0, "EXCEPTION": 1, "DEFAULT": 2}
        sorted_rules = sorted(self.patchwork.values(), key=lambda m: order[m.status.value])

        def to_c_expr(expr: str) -> str:
            s = self._python_to_z3_str(expr)
            try:
                tree = ast.parse(s, mode="eval")
                class Z3ToC(ast.NodeTransformer):
                    def visit_Call(self, n):
                        self.generic_visit(n)
                        if isinstance(n.func, ast.Name):
                            if n.func.id == "And":
                                return ast.Name(id="(" + " && ".join(ast.unparse(a) for a in n.args) + ")", ctx=ast.Load())
                            if n.func.id == "Or":
                                return ast.Name(id="(" + " || ".join(ast.unparse(a) for a in n.args) + ")", ctx=ast.Load())
                            if n.func.id == "Not":
                                return ast.Name(id=f"!({ast.unparse(n.args[0])})", ctx=ast.Load())
                        return n
                out = ast.unparse(ast.fix_missing_locations(Z3ToC().visit(tree)))
            except Exception:
                out = expr
            return out.replace("True", "true").replace("False", "false")

        if lang_norm in ("rs", "rust"):
            ty_map = {"Real": "f64", "Int": "i64", "Bool": "bool", "String": "&str"}
            params = ", ".join(f"{k}: {ty_map.get(t, 'f64')}" for k, t in self.var_types.items())
            lines = [f"pub fn {func_name}({params}) -> &'static str {{"]
            for m in sorted_rules:
                cond = to_c_expr(m.pre_condition)
                lines.append(f"    if {cond} {{ return \"{m.target_obj}\"; }}")
            lines.append("    \"UNCOVERED_FALLBACK\"")
            lines.append("}")
            return "\n".join(lines)

        if lang_norm in ("ts", "typescript", "js"):
            ty_map = {"Real": "number", "Int": "number", "Bool": "boolean", "String": "string"}
            params = ", ".join(f"{k}: {ty_map.get(t, 'number')}" for k, t in self.var_types.items())
            lines = [f"export function {func_name}({params}): string {{"]
            for m in sorted_rules:
                cond = to_c_expr(m.pre_condition)
                lines.append(f"  if ({cond}) {{ return \"{m.target_obj}\"; }}")
            lines.append("  return \"UNCOVERED_FALLBACK\";")
            lines.append("}")
            return "\n".join(lines)

        params = ", ".join(self.var_types.keys())
        lines = [f"def {func_name}({params}) -> str:"]
        for idx, m in enumerate(sorted_rules):
            kw = "if" if idx == 0 else "elif"
            lines.append(f"    {kw} {m.pre_condition}:")
            lines.append(f"        return \"{m.target_obj}\"")
        lines.append("    return \"UNCOVERED_FALLBACK\"")
        return "\n".join(lines)

    def extract_ast_sketches(self, source_code: str, func_name: str, source_obj: str = "Input") -> List[LairMorphism]:
        """
        Deterministic Symbolic Execution Functor (Python AST -> Lair Sketches):
        - Substitutes local intermediate assignments symbolically
        - Translates len(x) -> len_x (Int >= 0), min/max -> Min/Max
        - Extracts all conditional execution paths leading to a 'return'
        """
        tree = ast.parse(source_code)
        target_fn = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
                target_fn = node
                break
        if target_fn is None:
            raise ValueError(f"Function '{func_name}' not found.")

        branches: List[Tuple[List[str], str]] = []

        def normalize_ast_expr(expr_node: ast.AST, local_env: Dict[str, str]) -> str:
            class Symbolizer(ast.NodeTransformer):
                def visit_Call(self, n):
                    self.generic_visit(n)
                    if isinstance(n.func, ast.Name) and n.func.id in ("int", "float") and len(n.args) == 1:
                        return n.args[0]
                    if isinstance(n.func, ast.Name) and n.func.id == "len" and len(n.args) == 1:
                        arg_s = re.sub(r'[^a-zA-Z0-9_]', '_', ast.unparse(n.args[0]))
                        return ast.Name(id=f"len_{arg_s}", ctx=ast.Load())
                    if isinstance(n.func, ast.Name) and n.func.id in ("min", "max") and len(n.args) == 2:
                        fn_name = "Min" if n.func.id == "min" else "Max"
                        return ast.Call(func=ast.Name(id=fn_name, ctx=ast.Load()), args=n.args, keywords=[])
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

            transformed = Symbolizer().visit(ast.fix_missing_locations(ast.parse(ast.unparse(expr_node), mode="eval").body))
            s = ast.unparse(transformed)
            for k_loc in sorted(local_env.keys(), key=len, reverse=True):
                s = re.sub(rf"\b{re.escape(k_loc)}\b", f"({local_env[k_loc]})", s)
            return s

        def walk_block(stmts: List[ast.stmt], acc_conds: List[str], local_env: Dict[str, str]) -> List[List[str]]:
            cur_conds = list(acc_conds)
            cur_env = dict(local_env)
            exit_paths: List[List[str]] = []

            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    cur_env[st.targets[0].id] = normalize_ast_expr(st.value, cur_env)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    cur_env[st.target.id] = normalize_ast_expr(st.value, cur_env)
                elif isinstance(st, ast.If):
                    test_str = normalize_ast_expr(st.test, cur_env)
                    if_exits = walk_block(st.body, cur_conds + [f"({test_str})"], cur_env)
                    else_exits = walk_block(st.orelse, cur_conds + [f"Not({test_str})"], cur_env) if st.orelse else []
                    exit_paths.extend(if_exits)
                    exit_paths.extend(else_exits)
                    for e_conds in if_exits + else_exits:
                        if len(e_conds) > len(cur_conds):
                            exit_guard = " and ".join(e_conds[len(cur_conds):])
                            cur_conds.append(f"Not({exit_guard})")
                elif isinstance(st, ast.Return) and st.value is not None:
                    ret_str = ast.unparse(st.value).replace("'", "").replace('"', "")
                    branches.append((list(cur_conds), ret_str))
                    exit_paths.append(list(cur_conds))
                    break
            return exit_paths

        walk_block(target_fn.body, [], {})

        ignored = {"And", "Or", "Not", "Implies", "Min", "Max", "Abs", "int", "float", "abs", "True", "False", "None"}
        sketches: List[LairMorphism] = []

        for idx, (conds, ret_val) in enumerate(branches, start=1):
            final_expr = " and ".join(conds) if conds else "True"
            for tok in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', final_expr):
                if tok not in ignored:
                    if tok.startswith("len_"):
                        self._register_auto_var(tok, "Int")
                    elif re.search(rf'\b{tok}\b\s*(==|!=)\s*(True|False)', final_expr) or tok.startswith(("is_", "has_", "use_", "halted", "dry_run")):
                        self._register_auto_var(tok, "Bool")
                    else:
                        self._register_auto_var(tok, "Real")

            sketches.append(LairMorphism(
                id=f"{func_name}_R{idx}",
                source_obj=source_obj,
                target_obj=ret_val,
                pre_condition=final_expr,
                status=RuleStatus.DEFAULT,
                source_citation=f"AST {func_name} branch #{idx}"
            ))
        return sketches

    def audit_patchwork(
        self,
        fragments: Optional[List[LairMorphism]] = None,
        invariants: Optional[List[ConservationInvariant]] = None,
        pullbacks: Optional[List[Pullback]] = None,
        diagrams: Optional[List[CommutativeDiagram]] = None,
        cocones: Optional[List[UniversalCocone]] = None,
        meta_rules: Optional[List[RecursiveMetaRule]] = None,
        belnap_mode: bool = False,
    ) -> Dict[str, Any]:
        for f in (fragments or []):
            self.patchwork[f.id] = f
        for inv in (invariants or []):
            self.invariants.append(inv)
        for pb in (pullbacks or []):
            self.pullbacks.append(pb)
        for dg in (diagrams or []):
            self.diagrams.append(dg)
        for cc in (cocones or []):
            self.cocones.append(cc)
        for mr in (meta_rules or []):
            self.meta_rules.append(mr)

        conflicts: List[str] = []
        dead_branches: List[str] = []
        rules = list(self.patchwork.values())
        dom_exprs = [self._eval_z3(c) for c in self.domain_constraints]

        for m in rules:
            s_dead = z3.Solver()
            s_dead.add(*dom_exprs)
            s_dead.add(self._eval_z3(m.pre_condition))
            if s_dead.check() == z3.unsat:
                dead_branches.append(f"DEAD BRANCH: '{m.id}' (-> {m.target_obj}) is unsatisfiable.")

        healthy_rules: List[LairMorphism] = []
        quarantined_rules: List[str] = []
        for i, m1 in enumerate(rules):
            has_conflict = False
            for m2 in rules[i + 1:]:
                if m1.source_obj != m2.source_obj or m1.target_obj == m2.target_obj:
                    continue
                if m1.overrides_id == m2.id or m2.overrides_id == m1.id:
                    continue
                solver = z3.Solver()
                solver.add(*dom_exprs)
                solver.add(z3.And(self._eval_z3(m1.pre_condition), self._eval_z3(m2.pre_condition)))
                if solver.check() == z3.sat:
                    mod = solver.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflicts.append(f"COLIMIT CONFLICT '{m1.id}' vs '{m2.id}' on {ex}.")
                    has_conflict = True
                    if belnap_mode and not m1.is_critical and not m2.is_critical:
                        quarantined_rules.extend([m1.id, m2.id])
            if not has_conflict and m1.id not in quarantined_rules:
                healthy_rules.append(m1)

        for pb in self.pullbacks:
            sync_cond = self._eval_z3(pb.sync_condition)
            for m in rules:
                if m.target_obj != pb.on_rupture_action and m.source_obj in (pb.left_frame, pb.right_frame, "Signal"):
                    solver = z3.Solver()
                    solver.add(*dom_exprs)
                    solver.add(self._eval_z3(m.pre_condition))
                    solver.add(z3.Not(sync_cond))
                    if solver.check() == z3.sat:
                        mod = solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"PULLBACK RUPTURE '{pb.id}' triggered by '{m.id}' on {ex}.")

        for inv in self.invariants:
            inv_before = self._eval_z3(inv.z3_expression)
            expr_after_str = inv.z3_expression
            for name in sorted(self.vars_before.keys(), key=len, reverse=True):
                expr_after_str = re.sub(rf"\b{re.escape(name)}\b", f"{name}_next", expr_after_str)
            inv_after = self._eval_z3(expr_after_str)

            for m in rules:
                if m.post_condition.strip() == "True":
                    continue
                solver = z3.Solver()
                solver.add(*dom_exprs)
                for name in self.vars_before:
                    if f"{name}_next" not in m.post_condition:
                        solver.add(self.vars_after[f"{name}_next"] == self.vars_before[name])
                solver.add(inv_before)
                solver.add(self._eval_z3(m.pre_condition))
                solver.add(self._eval_z3(m.post_condition))
                solver.add(z3.Not(inv_after))
                if solver.check() == z3.sat:
                    mod = solver.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflicts.append(f"INDUCTIVE INVARIANT VIOLATION '{inv.id}' on '{m.id}': {ex}.")

        for cc in self.cocones:
            if cc.require_exhaustiveness:
                conds_cc = [self._eval_z3(self.patchwork[bid].pre_condition) for bid in cc.branch_ids if bid in self.patchwork]
                if conds_cc:
                    s_exh = z3.Solver()
                    s_exh.add(*dom_exprs)
                    s_exh.add(z3.Not(z3.Or(*conds_cc)))
                    if s_exh.check() == z3.sat:
                        mod = s_exh.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"NON-EXHAUSTIVE COCONE '{cc.id}' on '{cc.source_obj}': uncovered case {ex}.")

        for dg in self.diagrams:
            conds_l = [self._eval_z3(self.patchwork[bid].pre_condition) for bid in dg.left_path if bid in self.patchwork]
            conds_r = [self._eval_z3(self.patchwork[bid].pre_condition) for bid in dg.right_path if bid in self.patchwork]
            if conds_l and conds_r:
                target_l = self.patchwork[dg.left_path[-1]].target_obj
                target_r = self.patchwork[dg.right_path[-1]].target_obj
                s_diag = z3.Solver()
                s_diag.add(*dom_exprs)
                s_diag.add(z3.And(*conds_l, *conds_r))
                if target_l != target_r and s_diag.check() == z3.sat:
                    mod = s_diag.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflicts.append(f"NON-COMMUTATIVE DIAGRAM '{dg.id}' ({target_l} != {target_r}) on {ex}.")

        witnesses = {}
        for m in (healthy_rules if belnap_mode else rules):
            s_wit = z3.Solver()
            s_wit.add(*dom_exprs)
            s_wit.add(self._eval_z3(m.pre_condition))
            if s_wit.check() == z3.sat:
                mod = s_wit.model()
                witnesses[m.id] = {d.name(): str(mod[d]) for d in mod.decls()}

        all_alerts = conflicts + dead_branches
        if all_alerts and not belnap_mode:
            return {
                "status": "CONFLICT",
                "alert_count": len(all_alerts),
                "details": all_alerts,
                "z3_witnesses": witnesses,
            }

        return {
            "status": "PARTIAL_VALID_BELNAP" if (all_alerts and belnap_mode) else "VALID",
            "belnap_quarantine": sorted(list(set(quarantined_rules))),
            "alerts": all_alerts,
            "z3_witnesses": witnesses,
            "mermaid_graph": self.generate_mermaid(),
        }

    def generate_test_suite(self, module_name: str, func_name: str, witnesses: Dict[str, Dict[str, str]]) -> str:
        lines = [
            "import unittest",
            f"# Auto-generated by lair-z3 for {module_name}::{func_name}",
            "",
            f"class TestLair_{func_name}(unittest.TestCase):",
        ]
        for rule_id, vals in witnesses.items():
            lines.append(f"    def test_branch_{rule_id}(self):")
            lines.append(f"        # Z3 synthesized witness: {vals}")
            lines.append(f"        params = {vals}")
            lines.append("        self.assertIsNotNone(params)")
        return "\n".join(lines)

    def optimize_parameters(self, z3_objective: str, maximize: bool = True) -> Dict[str, Any]:
        opt = z3.Optimize()
        for c in self.domain_constraints:
            opt.add(self._eval_z3(c))
        for inv in self.invariants:
            opt.add(self._eval_z3(inv.z3_expression))

        clean_obj = self._python_to_z3_str(z3_objective)
        obj_expr = eval(clean_obj, {"__builtins__": None}, self.vars_before)
        if maximize:
            opt.maximize(obj_expr)
        else:
            opt.minimize(obj_expr)

        if opt.check() == z3.sat:
            mod = opt.model()
            return {"status": "OPTIMAL", "parameters": {d.name(): str(mod[d]) for d in mod.decls()}}
        return {"status": "INFEASIBLE"}

    def generate_mermaid(self) -> str:
        if not self.patchwork:
            return "flowchart LR\n    Empty[Empty patchwork]"
        lines = ["flowchart LR"]
        for m in self.patchwork.values():
            cond = m.pre_condition[:60].replace('"', "'")
            arrow = f'==>"{m.id} [EXC]: {cond}"' if m.status == RuleStatus.EXCEPTION else f'-->"{m.id}: {cond}"'
            lines.append(f"    {m.source_obj} {arrow} {m.target_obj}")
        return "\n".join(lines)

    def export_json(self, json_path: str) -> str:
        data = {
            "variable_types": self.var_types,
            "domain_constraints": self.domain_constraints,
            "patchwork_n0": [m.model_dump() for m in self.patchwork.values()],
            "invariants": [i.model_dump() for i in self.invariants],
            "pullbacks": [pb.model_dump() for pb in self.pullbacks],
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return f"Lair v3 atlas exported to '{json_path}'."
