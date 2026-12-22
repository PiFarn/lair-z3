import inspect
import textwrap
from functools import wraps
from typing import Callable, List, Optional
from .engine import (
    LairEngine,
    ConservationInvariant,
    Pullback,
    RecursiveMetaRule,
    UniversalCocone,
)

def verified_by_lair(
    invariants: Optional[List[ConservationInvariant]] = None,
    require_exhaustiveness: bool = False,
    fail_on_conflict: bool = True,
    pullbacks: Optional[List[Pullback]] = None,
    meta_rules: Optional[List[RecursiveMetaRule]] = None,
    constraints: Optional[List[str]] = None,
    regimes: Optional[List[str]] = None,
):
    """
    Formal verification decorator executed at module import time:
    Extracts the decorated function's AST and proves via Z3 the absence of dead branches,
    division-by-zero risks, conflicts, pullback ruptures, and invariant/meta-rule violations.
    """
    def decorator(func: Callable) -> Callable:
        src = inspect.getsource(func)
        lines = src.splitlines()
        def_idx = next(
            (i for i, l in enumerate(lines) if l.lstrip().startswith(("def ", "async def "))),
            0,
        )
        clean_src = textwrap.dedent("\n".join(lines[def_idx:]))

        engine = LairEngine()
        if regimes:
            engine.regimes = list(regimes)

        sketches = engine.extract_ast_sketches(clean_src, func.__name__, source_obj=func.__name__)
        if constraints:
            engine.domain_constraints.extend(constraints)

        cocones = []
        if require_exhaustiveness and sketches:
            cocones.append(UniversalCocone(
                id=f"COCONE_{func.__name__}",
                source_obj=func.__name__,
                branch_ids=[s.id for s in sketches],
                require_exhaustiveness=True,
            ))

        verdict = engine.audit_patchwork(
            sketches,
            invariants=invariants,
            pullbacks=pullbacks,
            cocones=cocones,
            meta_rules=meta_rules,
            reset=True,
        )
        func.__lair_verdict__ = verdict
        if fail_on_conflict and verdict["status"] == "CONFLICT":
            raise AssertionError(f"Lair+Z3 formal proof failed for '{func.__name__}': {verdict['details']}")

        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        wrapper.__lair_verdict__ = verdict
        return wrapper
    return decorator

