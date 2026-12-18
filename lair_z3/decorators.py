import inspect
from functools import wraps
from typing import Callable, List, Optional
from .engine import MoteurLair, InvariantConservation, CoconeUniversel

def prouve_par_lair(
    invariants: Optional[List[InvariantConservation]] = None,
    exiger_exhaustivite: bool = False,
    bloquer_si_conflit: bool = True,
):
    """
    Décorateur de vérification formelle au chargement du module :
    Extrait l'AST de la fonction décorée et prouve via Z3 l'absence de branches mortes,
    de conflits et le respect des invariants.
    """
    def decorator(func: Callable) -> Callable:
        src = inspect.getsource(func)
        # Réindente proprement si c'est une méthode de classe
        lines = src.splitlines()
        indent = len(lines[0]) - len(lines[0].lstrip())
        clean_src = "\n".join(line[indent:] for line in lines if not line.strip().startswith("@"))

        m = MoteurLair()
        esquisses = m.extraire_esquisses_ast(clean_src, func.__name__, source_obj=func.__name__)
        cocones = []
        if exiger_exhaustivite and esquisses:
            cocones.append(CoconeUniversel(
                id=f"COCONE_{func.__name__}",
                objet_source=func.__name__,
                branches_ids=[e.id for e in esquisses],
                exiger_exhaustivite=True,
            ))

        verdict = m.auditer_patchwork(esquisses, invariants=invariants, cocones=cocones)
        func.__lair_verdict__ = verdict
        if bloquer_si_conflit and verdict["statut"] == "CONFLIT":
            raise AssertionError(f"Échec de preuve formelle Lair+Z3 sur '{func.__name__}' : {verdict['details']}")

        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        wrapper.__lair_verdict__ = verdict
        return wrapper
    return decorator
