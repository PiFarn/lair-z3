# `lair-z3` — Categorical Formal Verification & Patchwork Composition for Python

**`lair-z3`** is a static analysis, invariant-proving, and modular composition engine inspired by the mathematical works of **Christian Lair** (*Theory of Sketches, Recursive Frames, and Patchworks*), powered by Microsoft Research's **Z3** SMT solver.

Unlike conventional unit tests that only probe isolated examples, `lair-z3` projects Python execution paths into a formal category and mathematically proves the absence of contradictions, dead branches, or integration flaws across **100% of the input domain**.

---

## 1. Theoretical Foundations (Christian Lair & Charles Ehresmann)

`lair-z3` translates five core constructs from applied category theory developed by **Christian Lair** (University of Paris VII), extending **Charles Ehresmann's** theory of sketches, into practical software engineering:

| Theoretical Construct (C. Lair) | Implementation in `lair-z3` | Software Engineering Value |
| :--- | :--- | :--- |
| **Projective & Inductive Sketches** | `LairMorphism`, `UniversalCocone`, `CommutativeDiagram` | Models business rules as directed graphs with pre/post-conditions, partition exhaustiveness (cocones), and path commutativity (\(g \circ f = h\)). |
| **Pullbacks (\(A \times_S B\))** | `Pullback` | Verifies seam integrity between independent subsystems (e.g., cross-exchange orderbook synchronization or API-to-database invariants). |
| **Recursive Frames (\(N_0 \to N_1 \to N_k\))** | `RecursiveMetaRule`, `active_regimes` | Reifies level-0 morphisms into objects at level 1 to enforce global governance invariants (e.g., *"No business exception may bypass a critical risk rule"*). |
| **Patchworks & Colimits** | `lair-z3 merge`, `LairEngine` | Modularly glues heterogeneous frames developed independently and automatically detects boundary collisions. |
| **Paraconsistent Semantics (Belnap)** | `belnap_mode=True` | Quarantines local contradictions (\(\top\)) without halting verification or code generation for healthy subsystems. |

---

## 2. Why Lair's Sketches & Frames Instead of Topos Theory?

Several contemporary neuro-symbolic architectures rely on **Topos Theory** (sheaves over a site, internal intuitionistic logic, subobject classifier Ω). While topoi provide a universal geometric and logical framework, **Christian Lair's Sketches, Frames, and Patchworks offer decisive advantages for software engineering and hybrid AI**:

| Criterion | **Topos-Based** Approach (Sheaves / Internal Logic) | **Lair Sketches & Frames** Approach (`lair-z3`) |
| :--- | :--- | :--- |
| **Representation & Tractability** | Requires manipulating infinite *complete and cocomplete* categories (exponential objects, sheaves) that are hard to materialize directly in memory. | Operates on **finite presentations** (graphs + distinguished cones/cocones). A program or specification is directly a finite sketch decidable by an SMT solver. |
| **Semantic Heterogeneity** | Forces the entire system into a single ambient intuitionistic logic. | **Lair frames** are specifically designed to **glue heterogeneous semantic worlds** (state machines, arithmetic constraints, business rules) without collapsing them into one mold. |
| **Exceptions & Contradictions** | In a classical or Boolean topos, a local contradiction explodes the internal logic (*ex falso quodlibet*) and invalidates the entire sheaf. | **Patchworks** support **asymmetric gluing** (explicit rule overriding via exceptions) and **local conflict containment** (Belnap's 4-valued lattice). |
| **Reification & Meta-Governance** | Higher-order reasoning requires ascending into ∞-topoi or Grothendieck universes, which are costly to mechanize. | The **recursive tower of frames** (\(N_0 \to N_1 \to N_k\)) naturally reifies level-k morphisms into level-(k+1) objects, mapping directly to finite Z3 sorts. |
| **LLM & AST Coupling** | LLMs struggle to synthesize sheaf morphisms or intuitionistic proofs without heavy interactive theorem provers (Lean/Coq). | Sketch extraction (objects, arrows, guards) is **isomorphic to the Python AST** and runs deterministically in milliseconds. |

---

## 3. Installation

```bash
git clone https://github.com
cd lair-z3
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## 4. Usage

### A. Command-Line Interface (CLI — Zero LLM Required)

`lair-z3` includes a **deterministic Python AST → Sketch functor** that analyzes source code directly (resolving local intermediate assignments, `len()`, `min()`, `max()`, and nested conditional branches):

```bash
# 1. Audit all decision-making functions in a Python file
lair-z3 audit my_module.py

# 2. Audit a specific function and synthesize concrete Z3 witnesses for every branch
lair-z3 audit my_module.py my_function

# 3. Generate a Mermaid architecture flowchart
lair-z3 graph my_module.py my_function

# 4. Auto-generate a unittest suite covering 100% of branches from Z3 models
lair-z3 testgen my_module.py my_function

# 5. Export a frame to JSON and compute the Patchwork (colimit) with another module
lair-z3 export module_a.py
lair-z3 export module_b.py
lair-z3 merge fn_a.lair.json fn_b.lair.json --belnap
```

---

### B. Decorator Usage (`@verified_by_lair`)

Mathematically verify a critical function's contract at import time or within your CI/CD pipeline:

```python
from lair_z3 import verified_by_lair, ConservationInvariant

@verified_by_lair(
    invariants=[
        ConservationInvariant(
            id="INV_EXPOSURE",
            description="Total exposure never exceeds 20% of equity",
            z3_expression="exposure <= equity * 0.20"
        )
    ],
    require_exhaustiveness=True
)
def evaluate_order(equity: float, exposure: float, amount: float) -> str:
    if equity <= 0:
        return "BLOCK"
    if (exposure + amount) > equity * 0.20:
        return "BLOCK"
    return "ALLOW"
```

---

### C. Multi-Module Architecture Modeling (Pullbacks & Induction)

```python
from lair_z3 import LairEngine, LairMorphism, Pullback, ConservationInvariant

engine = LairEngine()
engine.init_domain({
    "balance": "Real",
    "order_amount": "Real",
    "leader_feed_ok": "Bool",
    "follower_feed_ok": "Bool",
})

# Pullback: enforces synchronization between two streams before any action
pb_sync = Pullback(
    id="PB_FEED_SYNC",
    left_frame="LeaderFeed",
    right_frame="FollowerFeed",
    sync_condition="leader_feed_ok and follower_feed_ok",
    on_rupture_action="BLOCK_SYNC"
)

# Inductive invariant: balance remains non-negative across state transitions
inv_balance = ConservationInvariant(
    id="INV_SOLVENCY",
    description="Solvency preservation",
    z3_expression="balance >= 0"
)

rule = LairMorphism(
    id="R_EXEC",
    source_obj="Signal",
    target_obj="SEND_ORDER",
    pre_condition="leader_feed_ok and follower_feed_ok and order_amount > 0 and order_amount <= balance",
    post_condition="balance_next == balance - order_amount"
)

verdict = engine.audit_patchwork([rule], invariants=[inv_balance], pullbacks=[pb_sync])
assert verdict["status"] == "VALID"
```

---

## 5. References

* **Ehresmann, C.** (1968). *Esquisses et types des structures algébriques*. Bulletin de l'Institut Polytechnique de Iași.
* **Lair, C.** (1987). *Trames et sémantiques catégoriques des systèmes de trames*. Diagrammes, Vol. 18, pp. 1–47.
* **Lair, C.** (1993). *Éléments de théorie des patchworks*. Diagrammes, Vol. 29–30.
* **de Moura, L., & Bjørner, N.** (2008). *Z3: An Efficient SMT Solver*. TACAS.

---

## 6. Repository Layout

```text
lair-z3/
├── LICENSE                 # MIT License
├── pyproject.toml          # PEP 621 package metadata & CLI entrypoint
├── README.md               # Theoretical background (Lair vs. Topos) & user guide
├── lair_z3/
│   ├── __init__.py         # Public API exports
│   ├── __main__.py         # CLI entrypoint (audit, graph, export, testgen, merge)
│   ├── engine.py           # Categorical Lair engine, AST symbolic execution & Z3 solver
│   └── decorators.py       # @verified_by_lair decorator
└── tests/
    └── test_lair_z3.py     # Unit test suite
```
