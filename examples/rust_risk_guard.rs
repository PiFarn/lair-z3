// Example Rust execution risk guard audited directly by `lair-z3 audit examples/rust_risk_guard.rs`
pub fn check_rust_order_risk(equity: f64, exposure: f64, order_size: f64, halted: bool) -> &'static str {
    if halted {
        return "BLOCK_HALTED";
    }
    if equity <= 0.0 || (exposure + order_size) > equity * 0.20 {
        return "BLOCK_MAX_EXPOSURE";
    }
    return "ALLOW_ORDER";
}
