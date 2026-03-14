use euro_pricer::analytical::{bs_greeks, bs_price};
use euro_pricer::autodiff::autodiff_greeks;
use euro_pricer::market_data::*;
use euro_pricer::numerical::{numerical_greeks, FDConfig};
use euro_pricer::types::*;

// ═══════════════════════════════════════════════════════════════════════════
// Three-way consistency: Analytical vs Numerical vs Autodiff
// ═══════════════════════════════════════════════════════════════════════════

fn check_three_way(params: &OptionParams, first_order_tol: f64, second_order_tol: f64) {
    let analytical = bs_greeks(params);
    let numerical = numerical_greeks(params, &FDConfig::default());
    let ad = autodiff_greeks(params);

    // Analytical vs Numerical
    assert!(
        (analytical.price - numerical.price).abs() < 1e-6_f64.max(analytical.price.abs() * 1e-8),
        "A/N price: {} vs {}",
        analytical.price,
        numerical.price
    );
    assert!(
        (analytical.delta - numerical.delta).abs() < first_order_tol,
        "A/N delta: {} vs {}",
        analytical.delta,
        numerical.delta
    );
    assert!(
        (analytical.gamma - numerical.gamma).abs() < second_order_tol,
        "A/N gamma: {} vs {}",
        analytical.gamma,
        numerical.gamma
    );
    assert!(
        (analytical.vega - numerical.vega).abs() < first_order_tol,
        "A/N vega: {} vs {}",
        analytical.vega,
        numerical.vega
    );
    assert!(
        (analytical.rho - numerical.rho).abs() < first_order_tol,
        "A/N rho: {} vs {}",
        analytical.rho,
        numerical.rho
    );

    // Analytical vs Autodiff (first-order should be machine-precision)
    assert!(
        (analytical.price - ad.price).abs() < 1e-10,
        "A/AD price: {} vs {}",
        analytical.price,
        ad.price
    );
    assert!(
        (analytical.delta - ad.delta).abs() < 1e-8,
        "A/AD delta: {} vs {}",
        analytical.delta,
        ad.delta
    );
    assert!(
        (analytical.vega - ad.vega).abs() < 1e-8,
        "A/AD vega: {} vs {}",
        analytical.vega,
        ad.vega
    );
    assert!(
        (analytical.rho - ad.rho).abs() < 1e-8,
        "A/AD rho: {} vs {}",
        analytical.rho,
        ad.rho
    );
    // Gamma (hybrid AD) should be close
    assert!(
        (analytical.gamma - ad.gamma).abs() < second_order_tol,
        "A/AD gamma: {} vs {}",
        analytical.gamma,
        ad.gamma
    );
}

#[test]
fn three_way_atm_call() {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_atm_put() {
    let p = OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_hull_example() {
    let p = OptionParams::new(OptionKind::Call, 42.0, 40.0, 0.10, 0.0, 0.20, 0.5).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_itm_call() {
    let p = OptionParams::new(OptionKind::Call, 120.0, 100.0, 0.05, 0.01, 0.20, 0.5).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_otm_put() {
    let p = OptionParams::new(OptionKind::Put, 100.0, 80.0, 0.03, 0.01, 0.30, 2.0).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_negative_rate() {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, -0.01, 0.0, 0.25, 1.0).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_high_vol() {
    let p = OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.0, 0.80, 0.5).unwrap();
    check_three_way(&p, 1e-4, 1e-3);
}

#[test]
fn three_way_short_expiry() {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.0, 0.25, 0.01).unwrap();
    check_three_way(&p, 1e-3, 5e-2);
}

// ═══════════════════════════════════════════════════════════════════════════
// Put-call parity
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn put_call_parity_comprehensive() {
    let test_cases = vec![
        (100.0, 100.0, 0.05, 0.02, 0.25, 1.0),
        (42.0, 40.0, 0.10, 0.0, 0.20, 0.5),
        (150.0, 100.0, 0.03, 0.01, 0.30, 2.0),
        (80.0, 120.0, -0.01, 0.0, 0.40, 0.25),
    ];

    for (s, k, r, q, sigma, t) in test_cases {
        let call = OptionParams::new(OptionKind::Call, s, k, r, q, sigma, t).unwrap();
        let put = OptionParams::new(OptionKind::Put, s, k, r, q, sigma, t).unwrap();

        let c = bs_price(&call);
        let p = bs_price(&put);

        let lhs = c - p;
        let rhs = s * (-q * t).exp() - k * (-r * t).exp();

        assert!(
            (lhs - rhs).abs() < 1e-10,
            "parity failed: S={s} K={k} r={r} q={q} σ={sigma} T={t}: {lhs} vs {rhs}"
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Greeks bounds and properties
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn delta_put_call_relationship() {
    // delta_call - delta_put = e^(-qT)
    for k in (70..=130).step_by(10) {
        let call = OptionParams::new(OptionKind::Call, 100.0, k as f64, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        let put = OptionParams::new(OptionKind::Put, 100.0, k as f64, 0.05, 0.02, 0.25, 1.0)
            .unwrap();

        let cg = bs_greeks(&call);
        let pg = bs_greeks(&put);

        let expected = (-0.02_f64 * 1.0).exp();
        assert!(
            (cg.delta - pg.delta - expected).abs() < 1e-10,
            "K={k}: {} - {} = {} ≠ {}",
            cg.delta,
            pg.delta,
            cg.delta - pg.delta,
            expected
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Validation tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn rejects_negative_spot() {
    assert!(OptionParams::new(OptionKind::Call, -100.0, 100.0, 0.05, 0.0, 0.20, 1.0).is_err());
}

#[test]
fn rejects_zero_strike() {
    assert!(OptionParams::new(OptionKind::Call, 100.0, 0.0, 0.05, 0.0, 0.20, 1.0).is_err());
}

#[test]
fn rejects_negative_vol() {
    assert!(OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.0, -0.20, 1.0).is_err());
}

#[test]
fn rejects_nan() {
    assert!(OptionParams::new(OptionKind::Call, f64::NAN, 100.0, 0.05, 0.0, 0.20, 1.0).is_err());
}

#[test]
fn rejects_infinity() {
    assert!(
        OptionParams::new(OptionKind::Call, f64::INFINITY, 100.0, 0.05, 0.0, 0.20, 1.0).is_err()
    );
}

#[test]
fn accepts_negative_rate() {
    assert!(OptionParams::new(OptionKind::Call, 100.0, 100.0, -0.01, 0.0, 0.20, 1.0).is_ok());
}

// ═══════════════════════════════════════════════════════════════════════════
// Market data integration
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn end_to_end_pricing_with_market_data() {
    let data = StaticMarketData::new(42.0, 0.10, 0.0, 0.20);
    let snap = MarketSnapshot::from_source(&data, "TEST", 40.0, 0.5);
    let params = snap.to_params(OptionKind::Call, 40.0, 0.5).unwrap();

    let price = bs_price(&params);
    assert!((price - 4.7594).abs() < 0.01);
}
