import unittest
from lair_z3 import (
    MoteurLair,
    MorphismeLair,
    InvariantConservation,
    ProduitFibre,
    CoconeUniversel,
    DiagrammeCommutatif,
    prouve_par_lair,
)

class TestLairZ3Suite(unittest.TestCase):
    def test_extraction_ast_et_temoins(self):
        code = """
def evaluer_risque(capital: float, exposition: float, montant: float) -> str:
    if capital <= 0:
        return "BLOQUER"
    if (exposition + montant) > capital * 0.20:
        return "BLOQUER"
    return "AUTORISER"
"""
        m = MoteurLair()
        esquisses = m.extraire_esquisses_ast(code, "evaluer_risque")
        self.assertEqual(len(esquisses), 3)
        verdict = m.auditer_patchwork(esquisses)
        self.assertEqual(verdict["statut"], "VALIDE")
        self.assertEqual(len(verdict["temoins_z3"]), 3)

    def test_produit_fibre_et_induction(self):
        m = MoteurLair()
        m.initialiser_domaine({
            "solde": "Real",
            "ordre": "Real",
            "sync_ok": "Bool",
        })
        pf = ProduitFibre(
            id="PB_SYNC",
            trame_gauche="SourceA",
            trame_droite="SourceB",
            condition_synchronisation="sync_ok == True",
            action_si_rupture="BLOQUER_SYNCHRO",
        )
        inv = InvariantConservation(
            id="INV_SOLDE",
            description="Solde >= 0",
            expression_z3="solde >= 0",
        )
        regle = MorphismeLair(
            id="R_EXEC",
            source_obj="Signal",
            target_obj="EXECUTER",
            pre_condition="sync_ok == True and ordre > 0 and ordre <= solde",
            post_condition="solde_next == solde - ordre",
        )
        verdict = m.auditer_patchwork([regle], invariants=[inv], produits_fibres=[pf])
        self.assertEqual(verdict["statut"], "VALIDE")

    def test_decorateur_prouve_par_lair(self):
        @prouve_par_lair(exiger_exhaustivite=True)
        def decision_binaire(x: float) -> str:
            if x > 0:
                return "POSITIF"
            return "NEGATIF_OU_NUL"

        self.assertEqual(decision_binaire(5.0), "POSITIF")
        self.assertEqual(decision_binaire.__lair_verdict__["statut"], "VALIDE")

if __name__ == "__main__":
    unittest.main()
