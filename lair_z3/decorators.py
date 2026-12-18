import inspect
from functools import wraps
from typing import Callable, List, Optional
from .engine import LairEngine, ConservationInvariant, UniversalCocone

def verified_by_lair(
    invariants: Optional[List[ConservationInvariant]] = None,
    require_exhaustiveness: bool = False,
    fail_on_conflict: bool = True,
):
    """
    Formal verification decorator executed at module import time:
    Extracts the decorated function's AST and proves via Z3 the absence of dead branches,
    conflicts, and invariant violations.
    """
    def decorator(func: Callable) -> Callable:
        src = inspect.getsource(func)
        lines = src.splitlines()
        indent = len(lines[0]) - len(lines[0].lstrip())
        clean_src = "\n".join(line[indent:] for line in lines if not line.strip().startswith("@"))

        engine = LairEngine()
        sketches = engine.extract_ast_sketches(clean_src, func.__name__, source_obj=func.__name__)
        cocones = []
        if require_exhaustiveness and sketches:
            cocones.append(UniversalCocone(
                id=f"COCONE_{func.__name__}",
                source_obj=func.__name__,
                branch_ids=[s.id for s in sketches],
                require_exhaustiveness=True,
            ))

        verdict = engine.audit_patchwork(sketches, invariants=invariants, cocones=cocones)
        func.__lair_verdict__ = verdict
        if fail_on_conflict and verdict["status"] == "CONFLICT":
            raise AssertionError(f"Lair+Z3 formal proof failed for '{func.__name__}': {verdict['details']}")

        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        wrapper.__lair_verdict__ = verdict
        return wrapper
    return decorator
