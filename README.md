# `lair-z3` — Vérification Formelle et Composition Catégorique pour Python

**`lair-z3`** est un moteur d'analyse statique, de preuve d'invariants et d'assemblage modulaire inspiré des travaux mathématiques de **Christian Lair** (*Théorie des Esquisses, Trames Récursives et Patchworks*), couplé au solveur SMT **Z3**.

Contrairement aux tests unitaires classiques qui ne sondent que quelques exemples ponctuels, `lair-z3` projette les chemins d'exécution d'un programme Python dans une catégorie formelle et prouve mathématiquement l'absence de contradictions, de branches mortes ou de failles d'intégration sur **100 % du domaine des entrées**.

---

## 1. Fondements Théoriques : Esquisses et Trames de Christian Lair

L'architecture de `lair-z3` transpose en génie logiciel cinq concepts clés de la théorie des catégories appliquée développée par **Christian Lair** (Université Paris VII) dans le prolongement des esquisses de **Charles Ehresmann** :

| Concept Théorique (C. Lair) | Implémentation dans `lair-z3` | Apport en Génie Logiciel |
| :--- | :--- | :--- |
| **Esquisses Projectives & Inductives** | `MorphismeLair`, `CoconeUniversel`, `DiagrammeCommutatif` | Modélisation des règles métier sous forme de graphes orientés avec pré-conditions, post-conditions, exhaustivité des partitions (cocônes) et commutativité (\(g \circ f = h\)). |
| **Produits Fibrés (*Pullbacks* \(A \times_S B\))** | `ProduitFibre` | Vérification des coutures entre deux sous-systèmes indépendants (ex. : synchronisation entre deux flux de données ou entre une API et une base de données). |
| **Trames Récursives (\(N_0 \to N_1 \to N_k\))** | `MetaRegleRecursive`, `regimes_actifs` | Réification des règles de niveau 0 en objets manipulables au niveau 1 pour imposer des méta-règles globales (ex. : *« Aucune exception commerciale ne peut contourner une règle critique de sécurité »*). |
| **Patchworks & Colimites** | `lair-z3 merge`, `MoteurLair` | Assemblage modulaire de plusieurs trames hétérogènes développées séparément et détection automatique des collisions aux frontières. |
| **Sémantique Paraconsistante (Belnap)** | `mode_belnap=True` | Confinement local des contradictions (\(\top\)) en quarantaine sans bloquer l'exécution ou la compilation des sous-systèmes sains. |

---

## 2. Pourquoi les Esquisses & Trames de Lair plutôt que les Topos ?

De nombreuses architectures neuro-symboliques contemporaines s'appuient sur la **théorie des Topos** (faisceaux sur un site, logique intuitionniste interne, classificateur de sous-objets Ω). Si les topos offrent un cadre géométrique et logique universel, **l'approche par Esquisses, Trames et Patchworks de Christian Lair présente des avantages décisifs pour l'ingénierie logicielle et l'IA hybride** :

| Critère | Approche par **Topos** (Faisceaux / Logique interne) | Approche **Esquisses & Trames de Lair** (`lair-z3`) |
| :--- | :--- | :--- |
| **Représentation & Complexité** | Nécessite de manipuler des catégories *complètes et cocomplètes* infinies (objets exponentiels, faisceaux), difficiles à matérialiser directement en mémoire. | Travaille sur des **présentations finies** (graphes + cônes/cocônes distingués). Un programme ou un cahier des charges est directement une esquisse finie manipulable par un solveur SMT. |
| **Hétérogénéité Sémantique** | Impose d'unifier tout le système dans la *même* logique interne intuitionniste du topos ambiant. | Les **trames de Lair** sont conçues pour **recoller des mondes sémantiques hétérogènes** (automates à états, contraintes arithmétiques, règles métier) sans les écraser dans un moule unique. |
| **Gestion des Exceptions & Contradictions** | Dans un topos classique (ou booléen), une contradiction locale fait exploser la logique interne (*ex falso quodlibet*) et invalide tout le faisceau. | Les **patchworks** permettent le **recollement asymétrique** (surcharge explicite par exception) et le **confinement local** des conflits (treillis de Belnap) sur une couture précise. |
| **Réification & Méta-gouvernance** | Le passage à l'ordre supérieur exige de monter dans des ∞-topos ou des univers de Grothendieck coûteux à mécaniser. | La **tour récursive des trames** (\(N_0 \to N_1 \to N_k\)) réifie naturellement les morphismes d'un niveau en objets du niveau suivant, directement traduisibles en sortes finies Z3. |
| **Couplage avec un LLM** | Un LLM peine à produire des morphismes de faisceaux ou des preuves en logique intuitionniste sans assistant interactif lourd (Lean/Coq). | L'extraction d'une esquisse (objets, flèches, conditions) est **isomorphe à l'AST Python** et s'automatise de façon déterministe en quelques millisecondes. |

---

## 3. Installation

```bash
git clone https://github.com<votre-compte>/lair-z3.git
cd lair-z3
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## 4. Mode d'Usage

### A. Utilisation en Ligne de Commande (CLI — Zéro LLM requis)

`lair-z3` intègre un **foncteur déterministe AST Python → Esquisses** qui analyse directement votre code source (y compris les variables locales intermédiaires, appels `len()`, `min()`, `max()` et branches imbriquées) :

```bash
# 1. Auditer toutes les fonctions décisionnelles d'un fichier Python
lair-z3 audit mon_module.py

# 2. Auditer une fonction spécifique et obtenir des témoins concrets Z3 pour chaque branche
lair-z3 audit mon_module.py ma_fonction

# 3. Générer le graphe d'architecture au format Mermaid
lair-z3 graph mon_module.py ma_fonction

# 4. Synthétiser automatiquement une suite de tests unitaires (unittest) couvrant 100% des branches
lair-z3 testgen mon_module.py ma_fonction

# 5. Exporter une trame au format JSON et calculer le Patchwork (colimite) avec un autre module
lair-z3 export module_a.py
lair-z3 export module_b.py
lair-z3 merge fn_a.lair.json fn_b.lair.json --belnap
```

---

### B. Utilisation par Décorateur (`@prouve_par_lair`)

Vérifiez mathématiquement le contrat d'une fonction critique dès son chargement ou dans votre pipeline CI/CD :

```python
from lair_z3 import prouve_par_lair, InvariantConservation

@prouve_par_lair(
    invariants=[
        InvariantConservation(
            id="INV_EXPOSITION",
            description="L'exposition ne dépasse jamais 20% du capital",
            expression_z3="exposition <= capital * 0.20"
        )
    ],
    exiger_exhaustivite=True
)
def evaluer_ordre(capital: float, exposition: float, montant: float) -> str:
    if capital <= 0:
        return "BLOQUER"
    if (exposition + montant) > capital * 0.20:
        return "BLOQUER"
    return "AUTORISER"
```

---

### C. Modélisation d'Architecture Multi-Modules (Produits Fibrés & Induction)

```python
from lair_z3 import MoteurLair, MorphismeLair, ProduitFibre, InvariantConservation

m = MoteurLair()
m.initialiser_domaine({
    "solde": "Real",
    "ordre": "Real",
    "carnet_leader_ok": "Bool",
    "carnet_follower_ok": "Bool",
})

# Produit fibré : exige la synchronisation des deux flux avant toute action
pf_sync = ProduitFibre(
    id="PB_SYNCHRO_FLUX",
    trame_gauche="FluxLeader",
    trame_droite="FluxFollower",
    condition_synchronisation="carnet_leader_ok and carnet_follower_ok",
    action_si_rupture="BLOQUER_SYNCHRO"
)

# Invariant d'induction : le solde reste toujours positif ou nul après transition
inv_solde = InvariantConservation(
    id="INV_SOLDE_POSITIF",
    description="Conservation de solvabilité",
    expression_z3="solde >= 0"
)

regle = MorphismeLair(
    id="R_EXEC",
    source_obj="Signal",
    target_obj="ENVOYER_ORDRE",
    pre_condition="carnet_leader_ok and carnet_follower_ok and ordre > 0 and ordre <= solde",
    post_condition="solde_next == solde - ordre"
)

verdict = m.auditer_patchwork([regle], invariants=[inv_solde], produits_fibres=[pf_sync])
assert verdict["statut"] == "VALIDE"
```

---

## 5. Références Bibliographiques

* **Ehresmann, C.** (1968). *Esquisses et types des structures algébriques*. Bulletin de l'Institut Polytechnique de Iași.
* **Lair, C.** (1987). *Trames et sémantiques catégoriques des systèmes de trames*. Diagrammes, Vol. 18, pp. 1–47.
* **Lair, C.** (1993). *Éléments de théorie des patchworks*. Diagrammes, Vol. 29–30.
* **de Moura, L., & Bjørner, N.** (2008). *Z3: An Efficient SMT Solver*. TACAS.

---

## 6. Structure du Dépôt

```text
lair-z3/
├── pyproject.toml          # Configuration de packaging standard PEP 621
├── README.md               # Documentation théorique (Lair vs Topos) et guide d'usage
├── lair_z3/
│   ├── __init__.py         # Exports publics de l'API
│   ├── __main__.py        # Interface CLI (audit, graph, export, testgen, merge)
│   ├── engine.py           # Moteur catégorique Lair, Exécution Symbolique AST & Solveur Z3
│   └── decorators.py       # Décorateur @prouve_par_lair
└── tests/
    └── test_lair_z3.py     # Suite de tests unitaires
```
