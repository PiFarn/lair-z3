import ast
from functools import lru_cache
import json
import os
import re
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import z3
from pydantic import BaseModel, Field

@lru_cache(maxsize=1024)
def _cached_py_to_z3_str(expr_str: str) -> str:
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

            def visit_IfExp(self, node):
                self.generic_visit(node)
                return ast.Call(func=ast.Name(id="If", ctx=ast.Load()), args=[node.test, node.body, node.orelse], keywords=[])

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
        self.div_guards: List[Tuple[List[str], str]] = []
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
        self.div_guards: List[Tuple[List[str], str]] = []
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
        return _cached_py_to_z3_str(expr_str)

    def _unused_py_to_z3_str(self, expr_str: str) -> str:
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

    def _eval_z3_expr(self, expr_str: str, env_vars: Optional[Dict[str, Any]] = None) -> Any:
        clean = self._python_to_z3_str(expr_str)
        if clean == "True":
            return z3.BoolVal(True)
        if clean == "False":
            return z3.BoolVal(False)

        def _to_bool(x):
            if isinstance(x, bool):
                return z3.BoolVal(x)
            return x if z3.is_bool(x) else (x != 0)

        base_env = env_vars if env_vars is not None else {**self.vars_before, **self.vars_after}
        funcs = {
            "And": lambda *a: z3.And(*[_to_bool(x) for x in a]),
            "Or": lambda *a: z3.Or(*[_to_bool(x) for x in a]),
            "Not": lambda x: z3.Not(_to_bool(x)),
            "Implies": lambda a, b: z3.Implies(_to_bool(a), _to_bool(b)),
            "If": lambda c, t, f: z3.If(_to_bool(c), t, f),
            "StringVal": z3.StringVal,
            "Min": lambda a, b: z3.If(a <= b, a, b),
            "Max": lambda a, b: z3.If(a >= b, a, b),
            "Abs": lambda a: z3.If(a >= 0, a, -a),
            "int": lambda a: a,
            "float": lambda a: a,
        }

        tree = ast.parse(clean, mode="eval")

        def _visit(node: ast.AST) -> Any:
            if isinstance(node, ast.Expression):
                return _visit(node.body)
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if node.id in base_env:
                    return base_env[node.id]
                if node.id == "True":
                    return True
                if node.id == "False":
                    return False
                raise ValueError(f"Unknown Z3 identifier: '{node.id}'")
            if isinstance(node, ast.UnaryOp):
                val = _visit(node.operand)
                if isinstance(node.op, ast.USub):
                    return -val
                if isinstance(node.op, ast.UAdd):
                    return +val
                if isinstance(node.op, ast.Not):
                    return z3.Not(_to_bool(val))
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            if isinstance(node, ast.BinOp):
                left = _visit(node.left)
                right = _visit(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.FloorDiv):
                    return left / right
                if isinstance(node.op, ast.Mod):
                    return left % right
                if isinstance(node.op, ast.Pow):
                    return left ** right
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            if isinstance(node, ast.BoolOp):
                vals = [_to_bool(_visit(v)) for v in node.values]
                return z3.And(*vals) if isinstance(node.op, ast.And) else z3.Or(*vals)
            if isinstance(node, ast.IfExp):
                return z3.If(_to_bool(_visit(node.test)), _visit(node.body), _visit(node.orelse))
            if isinstance(node, ast.Compare):
                left = _visit(node.left)
                results = []
                for op, comp in zip(node.ops, node.comparators):
                    right = _visit(comp)
                    if isinstance(op, ast.Eq):
                        results.append(left == right)
                    elif isinstance(op, ast.NotEq):
                        results.append(left != right)
                    elif isinstance(op, ast.Lt):
                        results.append(left < right)
                    elif isinstance(op, ast.LtE):
                        results.append(left <= right)
                    elif isinstance(op, ast.Gt):
                        results.append(left > right)
                    elif isinstance(op, ast.GtE):
                        results.append(left >= right)
                    else:
                        raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
                    left = right
                return results[0] if len(results) == 1 else z3.And(*results)
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in funcs:
                    fn_label = ast.unparse(node.func)
                    raise ValueError(f"Disallowed or unknown Z3 function call: '{fn_label}'")
                if node.keywords:
                    raise ValueError("Keyword arguments are not supported in Z3 expressions.")
                args = [_visit(a) for a in node.args]
                return funcs[node.func.id](*args)
            raise ValueError(f"Disallowed AST node in Z3 expression: {type(node).__name__}")

        return _visit(tree)

    def _eval_z3(self, expr_str: str, env_vars: Optional[Dict[str, Any]] = None) -> z3.BoolRef:
        res = self._eval_z3_expr(expr_str, env_vars=env_vars)
        if isinstance(res, bool):
            return z3.BoolVal(res)
        return res if z3.is_bool(res) else (res != 0)


    def extract_sketches(self, source_code: str, func_name: str, lang: str = "python", source_obj: str = "Input") -> List[LairMorphism]:
        lang_norm = lang.lower().lstrip(".")
        if lang_norm in ("py", "python"):
            return self.extract_ast_sketches(source_code, func_name, source_obj=source_obj)
        return self.extract_brace_lang_sketches(source_code, func_name, lang=lang_norm, source_obj=source_obj)

    def extract_brace_lang_sketches(
        self, source_code: str, func_name: str, lang: str = "rust", source_obj: str = "Input"
    ) -> List[LairMorphism]:
        clean_src = re.sub(r'/\*.*?\*/', '', source_code, flags=re.DOTALL)
        clean_src = re.sub(r'//.*', '', clean_src)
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
                    chain_conds = list(cur_conds)
                    chain_exits: List[List[str]] = []
                    has_final_else = False
                    pos = idx
                    while pos < n:
                        while pos < n and block_txt[pos].isspace():
                            pos += 1
                        if re.match(r'if\b', block_txt[pos:]):
                            cond_raw, after_cond = read_cond(block_txt, pos + 2)
                            cond_py = c_cond_to_py(cond_raw)
                            if_body, after_if = extract_block(block_txt, after_cond)
                            b_exits = walk_brace_stmts(if_body, chain_conds + [f"({cond_py})"])
                            chain_exits.extend(b_exits)
                            chain_conds.append(f"Not({cond_py})")
                            pos = after_if
                            while pos < n and block_txt[pos].isspace():
                                pos += 1
                            if re.match(r'else\b', block_txt[pos:]):
                                pos += 4
                                continue
                            break
                        else:
                            else_body, after_else = extract_block(block_txt, pos)
                            b_exits = walk_brace_stmts(else_body, chain_conds)
                            chain_exits.extend(b_exits)
                            has_final_else = True
                            pos = after_else
                            break

                    exit_paths.extend(chain_exits)
                    idx = pos
                    if has_final_else:
                        break
                    base_len = len(cur_conds)
                    guards = [" and ".join(e[base_len:]) for e in chain_exits if len(e) > base_len]
                    if guards:
                        combined = f"Or({', '.join(guards)})" if len(guards) > 1 else guards[0]
                        cur_conds.append(f"Not({combined})")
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
        ignored = {
            "and", "or", "not", "if", "else",
            "And", "Or", "Not", "Implies", "If", "Min", "Max", "Abs",
            "True", "False", "None",
        }
        sketches: List[LairMorphism] = []
        for idx, (conds, ret_val) in enumerate(branches, start=1):
            final_expr = " and ".join(conds) if conds else "True"
            expr_no_strings = re.sub(r"""(['"]).*?\1""", "", final_expr)
            for tok in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', expr_no_strings):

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

        if lang_norm in ("cpp", "c++", "cxx"):
            ty_map = {"Real": "double", "Int": "int64_t", "Bool": "bool", "String": "const char*"}
            params = ", ".join(f"{ty_map.get(t, 'double')} {k}" for k, t in self.var_types.items())
            lines = [f"const char* {func_name}({params}) {{"]
            for m in sorted_rules:
                cond = to_c_expr(m.pre_condition)
                lines.append(f'    if ({cond}) {{ return "{m.target_obj}"; }}')
            lines.append('    return "UNCOVERED_FALLBACK";')
            lines.append("}")
            return "\n".join(lines)

        if lang_norm in ("ts", "typescript", "js"):
            ty_map = {"Real": "number", "Int": "number", "Bool": "boolean", "String": "string"}
            params = ", ".join(f"{k}: {ty_map.get(t, 'number')}" for k, t in self.var_types.items())
            lines = [f"export function {func_name}({params}): string {{"]
            for m in sorted_rules:
                cond = to_c_expr(m.pre_condition)
                lines.append(f'  if ({cond}) {{ return "{m.target_obj}"; }}')
            lines.append('  return "UNCOVERED_FALLBACK";')
            lines.append("}")
            return "\n".join(lines)

        params = ", ".join(self.var_types.keys())
        lines = [f"def {func_name}({params}) -> str:"]
        for idx, m in enumerate(sorted_rules):
            kw = "if" if idx == 0 else "elif"
            lines.append(f"    {kw} {m.pre_condition}:")
            lines.append(f'        return "{m.target_obj}"')
        lines.append('    return "UNCOVERED_FALLBACK"')
        return "\n".join(lines)


    def extract_ast_sketches(self, source_code: str, func_name: str, source_obj: str = "Input") -> List[LairMorphism]:
        """
        Deterministic Symbolic Execution Functor (Python AST -> Lair Sketches):
        - Substitutes local intermediate assignments symbolically
        - Tracks division denominators (a / b) to prove b != 0 under active path guards
        - Translates len(x) -> len_x (Int >= 0), min/max -> Min/Max, abs -> Abs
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

        self.div_guards = []
        branches: List[Tuple[List[str], str]] = []

        def normalize_ast_expr(expr_node: ast.AST, local_env: Dict[str, str], active_conds: Optional[List[str]] = None) -> str:
            raw_denoms: List[Tuple[List[str], ast.AST]] = []

            def _collect_divs(node: ast.AST, guard_nodes: List[ast.AST]) -> None:
                if isinstance(node, ast.IfExp):
                    _collect_divs(node.test, guard_nodes)
                    _collect_divs(node.body, guard_nodes + [node.test])
                    _collect_divs(node.orelse, guard_nodes + [ast.UnaryOp(op=ast.Not(), operand=node.test)])
                    return
                if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)):
                    raw_denoms.append((list(guard_nodes), node.right))
                for child in ast.iter_child_nodes(node):
                    _collect_divs(child, guard_nodes)

            _collect_divs(expr_node, [])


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
                    if isinstance(n.func, ast.Name) and n.func.id == "abs" and len(n.args) == 1:
                        return ast.Call(func=ast.Name(id="Abs", ctx=ast.Load()), args=n.args, keywords=[])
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

            def _subst_env(text: str) -> str:
                for k_loc in sorted(local_env.keys(), key=len, reverse=True):
                    text = re.sub(rf"\b{re.escape(k_loc)}\b", f"({local_env[k_loc]})", text)
                return text

            for g_nodes, d_node in raw_denoms:
                d_trans = Symbolizer().visit(ast.fix_missing_locations(ast.parse(ast.unparse(d_node), mode="eval").body))
                d_str = _subst_env(ast.unparse(d_trans))
                if d_str.strip() not in ("0", "0.0"):
                    extra_conds = []
                    for gn in g_nodes:
                        g_trans = Symbolizer().visit(ast.fix_missing_locations(ast.parse(ast.unparse(gn), mode="eval").body))
                        extra_conds.append(f"({_subst_env(ast.unparse(g_trans))})")
                    self.div_guards.append((list(active_conds or []) + extra_conds, d_str))

            transformed = Symbolizer().visit(ast.fix_missing_locations(ast.parse(ast.unparse(expr_node), mode="eval").body))
            return _subst_env(ast.unparse(transformed))

        ann_map = {"str": "String", "bool": "Bool", "int": "Int", "float": "Real"}
        for arg in target_fn.args.args:
            if isinstance(arg.annotation, ast.Name) and arg.annotation.id in ann_map:
                self._register_auto_var(arg.arg, ann_map[arg.annotation.id])

        def walk_block(
            stmts: List[ast.stmt], acc_conds: List[str], local_env: Dict[str, str]
        ) -> Tuple[List[List[str]], Dict[str, str], bool]:
            cur_conds = list(acc_conds)
            cur_env = dict(local_env)
            exit_paths: List[List[str]] = []

            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    cur_env[st.targets[0].id] = normalize_ast_expr(st.value, cur_env, cur_conds)
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    cur_env[st.target.id] = normalize_ast_expr(st.value, cur_env, cur_conds)
                elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                    op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//"}
                    op_sym = op_map.get(type(st.op))
                    if op_sym:
                        rhs = normalize_ast_expr(st.value, cur_env, cur_conds)
                        lhs = cur_env.get(st.target.id, st.target.id)
                        cur_env[st.target.id] = f"(({lhs}) {op_sym} ({rhs}))"
                elif isinstance(st, ast.If):
                    test_str = normalize_ast_expr(st.test, cur_env, cur_conds)
                    if_exits, if_env, if_falls = walk_block(st.body, cur_conds + [f"({test_str})"], cur_env)
                    if st.orelse:
                        else_exits, else_env, else_falls = walk_block(st.orelse, cur_conds + [f"Not({test_str})"], cur_env)
                    else:
                        else_exits, else_env, else_falls = [], dict(cur_env), True

                    exit_paths.extend(if_exits)
                    exit_paths.extend(else_exits)
                    base_len = len(cur_conds)
                    guards = [" and ".join(e[base_len:]) for e in (if_exits + else_exits) if len(e) > base_len]
                    if guards:
                        combined = f"Or({', '.join(guards)})" if len(guards) > 1 else guards[0]
                        cur_conds.append(f"Not({combined})")

                    if not if_falls and not else_falls:
                        return exit_paths, cur_env, False
                    elif if_falls and else_falls:
                        all_keys = set(if_env.keys()) | set(else_env.keys())
                        merged_env = dict(cur_env)
                        for k in all_keys:
                            v_if = if_env.get(k, k)
                            v_else = else_env.get(k, k)
                            if v_if != v_else:
                                merged_env[k] = f"If({test_str}, {v_if}, {v_else})"
                            else:
                                merged_env[k] = v_if
                        cur_env = merged_env
                    elif if_falls:
                        cur_env = if_env
                    else:
                        cur_env = else_env
                elif isinstance(st, ast.Return) and st.value is not None:
                    normalize_ast_expr(st.value, cur_env, cur_conds)
                    ret_str = ast.unparse(st.value).replace("'", "").replace('"', "")
                    branches.append((list(cur_conds), ret_str))
                    exit_paths.append(list(cur_conds))
                    return exit_paths, cur_env, False
            return exit_paths, cur_env, True

        walk_block(target_fn.body, [], {})


        ignored = {
            "and", "or", "not", "if", "else",
            "And", "Or", "Not", "Implies", "If", "Min", "Max", "Abs",
            "int", "float", "abs", "True", "False", "None",
        }
        sketches: List[LairMorphism] = []

        all_exprs_for_vars = [cond for conds, _ in branches for cond in conds] + [d for _, d in self.div_guards]
        for expr in all_exprs_for_vars:
            expr_no_strings = re.sub(r"""(['"]).*?\1""", "", expr)
            for tok in re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', expr_no_strings):

                if tok not in ignored:
                    if tok.startswith("len_"):
                        self._register_auto_var(tok, "Int")
                    elif re.search(rf'\b{tok}\b\s*(==|!=)\s*(True|False)', expr) or tok.startswith(("is_", "has_", "use_", "halted", "dry_run")):
                        self._register_auto_var(tok, "Bool")
                    else:
                        self._register_auto_var(tok, "Real")

        for idx, (conds, ret_val) in enumerate(branches, start=1):
            final_expr = " and ".join(conds) if conds else "True"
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
        reset: bool = True,
    ) -> Dict[str, Any]:
        if reset:
            self.patchwork = {}
            self.invariants = []
            self.pullbacks = []
            self.diagrams = []
            self.cocones = []
            self.meta_rules = []

        for f in (fragments or []):
            self.patchwork[f.id] = f
        if invariants:
            existing_inv = {i.id for i in self.invariants}
            self.invariants.extend(i for i in invariants if i.id not in existing_inv)
        if pullbacks:
            existing_pb = {p.id for p in self.pullbacks}
            self.pullbacks.extend(p for p in pullbacks if p.id not in existing_pb)
        if diagrams:
            existing_dg = {d.id for d in self.diagrams}
            self.diagrams.extend(d for d in diagrams if d.id not in existing_dg)
        if cocones:
            existing_cc = {c.id for c in self.cocones}
            self.cocones.extend(c for c in cocones if c.id not in existing_cc)
        if meta_rules:
            existing_mr = {m.id for m in self.meta_rules}
            self.meta_rules.extend(m for m in meta_rules if m.id not in existing_mr)

        conflicts: List[str] = []
        dead_branches: List[str] = []
        rules = list(self.patchwork.values())

        z3_pre_cache: Dict[str, z3.BoolRef] = {m.id: self._eval_z3(m.pre_condition) for m in rules}
        base_solver = z3.Solver()
        for c in self.domain_constraints:
            base_solver.add(self._eval_z3(c))

        def _extract_model_dict(mod: z3.ModelRef) -> Dict[str, Any]:
            w_dict: Dict[str, Any] = {}
            targets: Dict[str, Any] = dict(self.vars_before)
            for d in mod.decls():
                if d.name() not in targets and d.arity() == 0:
                    targets[d.name()] = d()

            for name, z3_obj in targets.items():
                raw_val = mod.eval(z3_obj, model_completion=True)
                val_s = str(raw_val)
                vtype = self.var_types.get(name, "Real")
                if "/" in val_s and vtype == "Real":
                    num, den = val_s.split("/", 1)
                    w_dict[name] = float(num) / float(den)
                elif val_s in ("True", "False"):
                    w_dict[name] = (val_s == "True")
                elif val_s.lstrip("-").isdigit():
                    w_dict[name] = int(val_s) if vtype == "Int" else float(val_s)
                elif len(val_s) >= 2 and val_s.startswith('"') and val_s.endswith('"'):
                    w_dict[name] = val_s[1:-1]
                else:
                    w_dict[name] = val_s
            return w_dict



        active_rules: List[LairMorphism] = []
        initial_witnesses: Dict[str, Dict[str, Any]] = {}
        for m in rules:
            base_solver.push()
            base_solver.add(z3_pre_cache[m.id])
            if base_solver.check() == z3.unsat:
                dead_branches.append(f"DEAD BRANCH: '{m.id}' (-> {m.target_obj}) is unsatisfiable.")
            else:
                active_rules.append(m)
                initial_witnesses[m.id] = _extract_model_dict(base_solver.model())
            base_solver.pop()

        from collections import defaultdict
        rules_by_source: Dict[str, List[LairMorphism]] = defaultdict(list)
        for m in active_rules:
            rules_by_source[m.source_obj].append(m)

        healthy_rules: List[LairMorphism] = []
        quarantined_set = set()
        for src_group in rules_by_source.values():
            for i, m1 in enumerate(src_group):
                has_conflict = False
                base_solver.push()
                base_solver.add(z3_pre_cache[m1.id])
                for j in range(i + 1, len(src_group)):
                    m2 = src_group[j]
                    if m1.target_obj == m2.target_obj:
                        continue
                    if m1.overrides_id == m2.id or m2.overrides_id == m1.id:
                        continue
                    base_solver.push()
                    base_solver.add(z3_pre_cache[m2.id])
                    if base_solver.check() == z3.sat:
                        mod = base_solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"COLIMIT CONFLICT '{m1.id}' vs '{m2.id}' on {ex}.")
                        has_conflict = True
                        if belnap_mode and not m1.is_critical and not m2.is_critical:
                            quarantined_set.update([m1.id, m2.id])
                    base_solver.pop()
                base_solver.pop()
                if not has_conflict and m1.id not in quarantined_set:
                    healthy_rules.append(m1)

        for pb in self.pullbacks:
            not_sync = z3.Not(self._eval_z3(pb.sync_condition))
            base_solver.push()
            base_solver.add(not_sync)
            for m in active_rules:
                if m.target_obj != pb.on_rupture_action and m.source_obj in (pb.left_frame, pb.right_frame, "Signal"):
                    base_solver.push()
                    base_solver.add(z3_pre_cache[m.id])
                    if base_solver.check() == z3.sat:
                        mod = base_solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"PULLBACK RUPTURE '{pb.id}' triggered by '{m.id}' on {ex}.")
                    base_solver.pop()
            base_solver.pop()

        for inv in self.invariants:
            inv_before = self._eval_z3(inv.z3_expression)
            expr_after_str = inv.z3_expression
            for name in sorted(self.vars_before.keys(), key=len, reverse=True):
                expr_after_str = re.sub(rf"\b{re.escape(name)}\b", f"{name}_next", expr_after_str)
            not_inv_after = z3.Not(self._eval_z3(expr_after_str))

            for m in active_rules:
                if m.post_condition.strip() == "True":
                    continue
                base_solver.push()
                for name in self.vars_before:
                    if f"{name}_next" not in m.post_condition:
                        base_solver.add(self.vars_after[f"{name}_next"] == self.vars_before[name])
                base_solver.add(inv_before)
                base_solver.add(z3_pre_cache[m.id])
                base_solver.add(self._eval_z3(m.post_condition))
                base_solver.add(not_inv_after)
                if base_solver.check() == z3.sat:
                    mod = base_solver.model()
                    ex = {d.name(): str(mod[d]) for d in mod.decls()}
                    conflicts.append(f"INDUCTIVE INVARIANT VIOLATION '{inv.id}' on '{m.id}': {ex}.")
                base_solver.pop()
        for cc in self.cocones:
            if cc.require_exhaustiveness:
                conds_cc = [z3_pre_cache[bid] for bid in cc.branch_ids if bid in z3_pre_cache]
                if conds_cc:
                    base_solver.push()
                    base_solver.add(z3.Not(z3.Or(*conds_cc)))
                    if base_solver.check() == z3.sat:
                        mod = base_solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"NON-EXHAUSTIVE COCONE '{cc.id}' on '{cc.source_obj}': uncovered case {ex}.")
                    base_solver.pop()

        for dg in self.diagrams:
            conds_l = [z3_pre_cache[bid] for bid in dg.left_path if bid in z3_pre_cache]
            conds_r = [z3_pre_cache[bid] for bid in dg.right_path if bid in z3_pre_cache]
            if conds_l and conds_r:
                target_l = self.patchwork[dg.left_path[-1]].target_obj
                target_r = self.patchwork[dg.right_path[-1]].target_obj
                if target_l != target_r:
                    base_solver.push()
                    base_solver.add(z3.And(*conds_l, *conds_r))
                    if base_solver.check() == z3.sat:
                        mod = base_solver.model()
                        ex = {d.name(): str(mod[d]) for d in mod.decls()}
                        conflicts.append(f"NON-COMMUTATIVE DIAGRAM '{dg.id}' ({target_l} != {target_r}) on {ex}.")
                    base_solver.pop()
        for path_conds, denom_expr in getattr(self, "div_guards", []):
            try:
                base_solver.push()
                for pc in path_conds:
                    base_solver.add(self._eval_z3(pc))
                base_solver.add(self._eval_z3(f"({denom_expr}) == 0"))
                if base_solver.check() == z3.sat:
                    ex = _extract_model_dict(base_solver.model())
                    conflicts.append(
                        f"DIVISION BY ZERO: denominator '{denom_expr}' can be 0 on reachable path with {ex}."
                    )
            except Exception:
                pass
            finally:
                base_solver.pop()
        # Recursive Frames (N_0 -> N_1 -> N_k) & Regime Governance Verification
        for m in rules:
            if m.is_critical and "ALL" not in m.active_regimes:
                missing_regimes = [r for r in self.regimes if r not in m.active_regimes]
                if missing_regimes:
                    conflicts.append(
                        f"REGIME INVARIANT VIOLATION: critical rule '{m.id}' bypasses regimes {missing_regimes}."
                    )

        for mr in self.meta_rules:
            for m in rules:
                if m.level != mr.target_level:
                    continue
                meta_solver = z3.Solver()
                meta_env = {
                    "level": z3.IntVal(m.level),
                    "is_critical": z3.BoolVal(m.is_critical),
                    "is_hard_axiom": z3.BoolVal(m.status == RuleStatus.HARD_AXIOM),
                    "is_exception": z3.BoolVal(m.status == RuleStatus.EXCEPTION),
                    "regime_count": z3.IntVal(len(m.active_regimes)),
                    "covers_all_regimes": z3.BoolVal(
                        "ALL" in m.active_regimes or all(r in m.active_regimes for r in self.regimes)
                    ),
                    "has_post_condition": z3.BoolVal(m.post_condition.strip() != "True"),
                }
                try:
                    meta_solver.add(z3.Not(self._eval_z3(mr.z3_expression, env_vars=meta_env)))
                    if meta_solver.check() == z3.sat:
                        conflicts.append(
                            f"RECURSIVE META-RULE VIOLATION '{mr.id}' on N_{m.level} rule '{m.id}': {mr.description}."
                        )
                except Exception as exc:
                    conflicts.append(f"RECURSIVE META-RULE EVAL ERROR '{mr.id}': {exc}")


        target_witness_rules = healthy_rules if belnap_mode else active_rules
        witnesses = {m.id: initial_witnesses[m.id] for m in target_witness_rules if m.id in initial_witnesses}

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
            "belnap_quarantine": sorted(list(quarantined_set)),
            "alerts": all_alerts,
            "z3_witnesses": witnesses,
            "mermaid_graph": self.generate_mermaid(),
        }

    def generate_test_suite(
        self,
        module_path: str,
        func_name: str,
        witnesses: Dict[str, Dict[str, Any]],
    ) -> str:
        abs_path = os.path.abspath(module_path)
        pkg_root = os.path.dirname(os.path.dirname(abs_path))
        mod_dir = os.path.dirname(abs_path)

        default_by_type = {"String": "", "Bool": False, "Int": 0, "Real": 0.0}
        typed_defaults = {
            k: default_by_type.get(self.var_types.get(k, "Real"), 0.0)
            for k in self.var_types
        }

        lines = [
            "import importlib.util",
            "import inspect",
            "import os",
            "import sys",
            "import unittest",
            "",
            f"for _p in (r'{pkg_root}', r'{mod_dir}'):",
            "    if _p and _p not in sys.path:",
            "        sys.path.insert(0, _p)",
            "",
            f"# Executable test suite auto-generated by lair-z3 for {module_path}::{func_name}",
            f"_spec = importlib.util.spec_from_file_location('audited_mod', r'{abs_path}')",
            "_mod = importlib.util.module_from_spec(_spec)",
            "_spec.loader.exec_module(_mod)",
            f"_target_fn = getattr(_mod, '{func_name}', None)",
            "if _target_fn is None:",
            "    for _, _cls in inspect.getmembers(_mod, inspect.isclass):",
            f"        if hasattr(_cls, '{func_name}') and _cls.__module__ == _mod.__name__:",
            f"            _target_fn = getattr(_cls(), '{func_name}')",
            "            break",
            "_sig_params = list(inspect.signature(_target_fn).parameters.keys())",
            f"_typed_defaults = {repr(typed_defaults)}",
            "",
            f"class TestLair_{func_name}(unittest.TestCase):",
        ]
        for rule_id, vals in witnesses.items():
            morphism = self.patchwork.get(rule_id)
            expected = morphism.target_obj if morphism else ""
            lines.append(f"    def test_branch_{rule_id}(self):")
            lines.append(f"        witness = {repr(vals)}")
            lines.append("        kwargs = {k: witness.get(k, _typed_defaults.get(k, 0)) for k in _sig_params}")
            lines.append("        result = _target_fn(**kwargs)")
            lines.append(f"        self.assertEqual(str(result), {repr(expected)})")
        return "\n".join(lines)


    def optimize_parameters(self, z3_objective: str, maximize: bool = True) -> Dict[str, Any]:
        opt = z3.Optimize()
        for c in self.domain_constraints:
            opt.add(self._eval_z3(c))
        for inv in self.invariants:
            opt.add(self._eval_z3(inv.z3_expression))

        obj_expr = self._eval_z3_expr(z3_objective, env_vars=self.vars_before)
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
