import unittest
from lair_z3 import (
    LairEngine,
    LairMorphism,
    ConservationInvariant,
    RecursiveMetaRule,
    RuleStatus,
    Pullback,
    verified_by_lair,
)

class TestLairZ3Suite(unittest.TestCase):
    def test_ast_extraction_and_witnesses(self):
        code = """
def evaluate_risk(equity: float, exposure: float, amount: float) -> str:
    if equity <= 0:
        return "BLOCK"
    if (exposure + amount) > equity * 0.20:
        return "BLOCK"
    return "ALLOW"
"""
        engine = LairEngine()
        sketches = engine.extract_ast_sketches(code, "evaluate_risk")
        self.assertEqual(len(sketches), 3)
        verdict = engine.audit_patchwork(sketches)
        self.assertEqual(verdict["status"], "VALID")
        self.assertEqual(len(verdict["z3_witnesses"]), 3)

    def test_pullback_and_induction(self):
        engine = LairEngine()
        engine.init_domain({
            "balance": "Real",
            "order_amount": "Real",
            "sync_ok": "Bool",
        })
        pb = Pullback(
            id="PB_SYNC",
            left_frame="SourceA",
            right_frame="SourceB",
            sync_condition="sync_ok == True",
            on_rupture_action="BLOCK_SYNC",
        )
        inv = ConservationInvariant(
            id="INV_BALANCE",
            description="Balance >= 0",
            z3_expression="balance >= 0",
        )
        rule = LairMorphism(
            id="R_EXEC",
            source_obj="Signal",
            target_obj="EXECUTE",
            pre_condition="sync_ok == True and order_amount > 0 and order_amount <= balance",
            post_condition="balance_next == balance - order_amount",
        )
        verdict = engine.audit_patchwork([rule], invariants=[inv], pullbacks=[pb])
        self.assertEqual(verdict["status"], "VALID")

    def test_verified_by_lair_decorator(self):
        @verified_by_lair(require_exhaustiveness=True)
        def binary_decision(x: float) -> str:
            if x > 0:
                return "POSITIVE"
            return "NON_POSITIVE"

        self.assertEqual(binary_decision(5.0), "POSITIVE")
        self.assertEqual(binary_decision.__lair_verdict__["status"], "VALID")

    def test_division_by_zero_detection(self):
        unsafe_code = """
def calc_position_size(equity: float, entry: float, stop_loss: float) -> float:
    if equity <= 0:
        return 0.0
    return (equity * 0.01) / (entry - stop_loss)
"""
        engine = LairEngine()
        sketches = engine.extract_ast_sketches(unsafe_code, "calc_position_size")
        verdict = engine.audit_patchwork(sketches)
        self.assertEqual(verdict["status"], "CONFLICT")
        self.assertTrue(any("DIVISION BY ZERO" in d for d in verdict["details"]))

    def test_cpp_else_if_else_and_compilation(self):
        cpp_src = """
        const char* route_order(double spread, bool is_maker) {
            if (spread <= 0.0) {
                return "REJECT_INVALID_SPREAD";
            } else if (is_maker && spread > 5.0) {
                return "POST_LIMIT_MAKER";
            } else {
                return "SEND_MARKET_TAKER";
            }
        }
        """
        engine = LairEngine()
        sketches = engine.extract_sketches(cpp_src, "route_order", lang="cpp")
        self.assertEqual(len(sketches), 3)
        verdict = engine.audit_patchwork(sketches)
        self.assertEqual(verdict["status"], "VALID")

        cpp_out = engine.compile_to_language(lang="cpp", func_name="route_order_verified")
        self.assertIn("const char* route_order_verified(", cpp_out)
        self.assertIn("POST_LIMIT_MAKER", cpp_out)


    def test_recursive_meta_rules_and_regimes(self):
        from lair_z3 import RecursiveMetaRule, RuleStatus

        engine = LairEngine()
        engine.init_domain({"exposure": "Real", "equity": "Real"}, regimes=["REAL_PROD", "DRY_RUN"])

        # Critical rule accidentally disabled in DRY_RUN -> must trigger regime conflict
        risk_rule = LairMorphism(
            id="R_MAX_DRAWDOWN",
            level=0,
            source_obj="Order",
            target_obj="BLOCK",
            pre_condition="exposure > equity * 0.20",
            status=RuleStatus.DEFAULT,
            is_critical=True,
            active_regimes=["REAL_PROD"],
        )
        meta_rule = RecursiveMetaRule(
            id="META_N1_CRITICAL_AXIOM",
            target_level=0,
            description="Every critical N_0 rule must be a HARD_AXIOM active across all regimes",
            z3_expression="Implies(is_critical, And(is_hard_axiom, covers_all_regimes))",
        )

        verdict = engine.audit_patchwork([risk_rule], meta_rules=[meta_rule])
        self.assertEqual(verdict["status"], "CONFLICT")
        self.assertTrue(any("REGIME INVARIANT VIOLATION" in d for d in verdict["details"]))
        self.assertTrue(any("RECURSIVE META-RULE VIOLATION" in d for d in verdict["details"]))

        # Fix the rule to satisfy N_1 governance
        risk_rule.status = RuleStatus.HARD_AXIOM
        risk_rule.active_regimes = ["ALL"]
        verdict_ok = engine.audit_patchwork([risk_rule], meta_rules=[meta_rule])
        self.assertEqual(verdict_ok["status"], "VALID")


    def test_decorator_with_constraints_pullback_and_meta_rules(self):
        from lair_z3 import RecursiveMetaRule

        pb = Pullback(
            id="PB_FEED",
            left_frame="guard_order",
            right_frame="MarketFeed",
            sync_condition="feed_ok == True",
            on_rupture_action="BLOCK_STALE_FEED",
        )
        mr = RecursiveMetaRule(
            id="MR_ALL_REGIMES",
            target_level=0,
            description="All rules must apply across all regimes",
            z3_expression="covers_all_regimes",
        )

        @verified_by_lair(
            require_exhaustiveness=True,
            pullbacks=[pb],
            meta_rules=[mr],
            constraints=["equity >= 0"],
            regimes=["REAL_PROD", "DRY_RUN"],
        )
        def guard_order(equity: float, feed_ok: bool) -> str:
            if not feed_ok:
                return "BLOCK_STALE_FEED"
            if equity <= 0:
                return "BLOCK_INSOLVENT"
            return "ALLOW"

        self.assertEqual(guard_order(1000.0, True), "ALLOW")
        self.assertEqual(guard_order.__lair_verdict__["status"], "VALID")

    def test_conditional_variable_reassignment_merge(self):
        code = """
def compute_net_edge(gross_bps: float, is_maker: bool) -> str:
    fee_bps = 26.0
    if is_maker:
        fee_bps = 16.0
    net_bps = gross_bps - fee_bps
    if net_bps > 10.0:
        return "EXECUTE"
    if is_maker and gross_bps > 30.0:
        return "DEAD_MAKER_BRANCH"
    return "SKIP"
"""
        engine = LairEngine()
        sketches = engine.extract_ast_sketches(code, "compute_net_edge")
        self.assertEqual(len(sketches), 3)
        verdict = engine.audit_patchwork(sketches)
        # Branch #2 is dead because when is_maker=True and gross_bps > 30,
        # fee_bps becomes 16.0 -> net_bps = gross_bps - 16.0 > 14.0 > 10.0 (caught by branch #1)
        self.assertEqual(verdict["status"], "CONFLICT")
        self.assertTrue(any("DEAD BRANCH" in d and "compute_net_edge_R2" in d for d in verdict["details"]))

    def test_pure_ast_evaluator_security_and_optimize(self):
        engine = LairEngine()
        engine.init_domain({"x": "Real", "y": "Real"})
        engine.domain_constraints = ["x >= 0", "x <= 10", "y >= 0", "y <= 20", "x + y <= 15"]

        opt_res = engine.optimize_parameters("Min(x, y)", maximize=True)
        self.assertEqual(opt_res["status"], "OPTIMAL")

        with self.assertRaises(ValueError):
            engine._eval_z3("().__class__.__base__")


if __name__ == "__main__":
    unittest.main()

class TestPolyglotLair(unittest.TestCase):
    def test_rust_and_ts_extraction_and_compilation(self):
        rust_src = """
        pub fn check_guard(halted: bool, amount: f64) -> &'static str {
            if halted {
                return "BLOCK";
            }
            if amount > 100.0 && !halted {
                return "LIMIT_EXCEEDED";
            }
            return "ALLOW";
        }
        """
        engine = LairEngine()
        sketches = engine.extract_sketches(rust_src, "check_guard", lang="rust")
        self.assertEqual(len(sketches), 3)
        verdict = engine.audit_patchwork(sketches)
        self.assertEqual(verdict["status"], "VALID")

        ts_code = engine.compile_to_language(lang="typescript", func_name="checkGuardTs")
        self.assertIn("export function checkGuardTs", ts_code)

    def test_executable_testgen_and_isolation(self):
        engine = LairEngine()
        with open("examples/demo_payment_guard.py", encoding="utf-8") as f:
            src = f.read()
        sketches = engine.extract_sketches(src, "approve_checkout", lang="py")

        v1 = engine.audit_patchwork(sketches)
        self.assertEqual(v1["status"], "CONFLICT")
        v2 = engine.audit_patchwork(sketches[:1])
        self.assertEqual(len(v2["z3_witnesses"]), 1)

        suite_code = engine.generate_test_suite("examples/demo_payment_guard.py", "approve_checkout", {
            "approve_checkout_R1": {"account_frozen": True, "cart_total": 50.0, "is_vip": False, "is_promo": False}
        })
        ns = {}
        exec(suite_code, ns)
        import unittest as _ut
        res = _ut.TextTestRunner(verbosity=0).run(_ut.defaultTestLoader.loadTestsFromTestCase(ns["TestLair_approve_checkout"]))
        self.assertTrue(res.wasSuccessful())
