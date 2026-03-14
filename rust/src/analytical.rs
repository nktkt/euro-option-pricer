use crate::types::{GreeksResult, OptionKind, OptionParams};

// ─── Constants ──────────────────────────────────────────────────────────────

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_677_9;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

// ─── Standard normal distribution ───────────────────────────────────────────

/// Standard normal PDF: n(x) = (1/√(2π)) * exp(-x²/2)
#[inline(always)]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Standard normal CDF using IEEE-compliant erfc for full double precision (~15 digits).
/// N(x) = 0.5 * erfc(-x / √2)
#[inline(always)]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * INV_SQRT_2)
}

// ─── Internal: compute d1, d2 ───────────────────────────────────────────────

#[inline(always)]
fn compute_d1d2(s: f64, k: f64, r: f64, q: f64, sigma: f64, t: f64) -> (f64, f64, f64) {
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = sigma * sqrt_t;
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    (d1, d2, sqrt_t)
}

// ─── Black-Scholes price ────────────────────────────────────────────────────

/// Compute Black-Scholes-Merton price for a European option.
/// Validated inputs only.
pub fn bs_price(p: &OptionParams) -> f64 {
    bs_price_raw(p.kind, p.spot, p.strike, p.risk_free_rate,
                 p.dividend_yield, p.volatility, p.time_to_expiry)
}

/// Raw price function for numerical differentiation (no allocation, no validation).
#[inline]
pub fn bs_price_raw(
    kind: OptionKind, s: f64, k: f64, r: f64, q: f64, sigma: f64, t: f64,
) -> f64 {
    if t < 1e-12 {
        let intrinsic = match kind {
            OptionKind::Call => (s - k).max(0.0),
            OptionKind::Put => (k - s).max(0.0),
        };
        return intrinsic * (-r * t).exp();
    }

    let (d1, d2, _) = compute_d1d2(s, k, r, q, sigma, t);
    let df = (-r * t).exp();
    let qf = (-q * t).exp();

    match kind {
        OptionKind::Call => s * qf * norm_cdf(d1) - k * df * norm_cdf(d2),
        OptionKind::Put => k * df * norm_cdf(-d2) - s * qf * norm_cdf(-d1),
    }
}

// ─── Analytical Greeks ──────────────────────────────────────────────────────

/// Compute all Greeks analytically (closed-form Black-Scholes-Merton).
pub fn bs_greeks(p: &OptionParams) -> GreeksResult {
    let s = p.spot;
    let k = p.strike;
    let r = p.risk_free_rate;
    let q = p.dividend_yield;
    let sigma = p.volatility;
    let t = p.time_to_expiry;

    // Near-expiry: return intrinsic with boundary Greeks
    if t < 1e-12 {
        return match p.kind {
            OptionKind::Call => GreeksResult {
                price: (s - k).max(0.0),
                delta: if s > k { 1.0 } else { 0.0 },
                ..Default::default()
            },
            OptionKind::Put => GreeksResult {
                price: (k - s).max(0.0),
                delta: if s < k { -1.0 } else { 0.0 },
                ..Default::default()
            },
        };
    }

    let (d1, d2, sqrt_t) = compute_d1d2(s, k, r, q, sigma, t);

    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let n_nd1 = norm_cdf(-d1);
    let n_nd2 = norm_cdf(-d2);
    let npd1 = norm_pdf(d1);

    let df = (-r * t).exp();
    let qf = (-q * t).exp();
    let sigma_sqrt_t = sigma * sqrt_t;

    // Greeks identical for calls and puts
    let gamma = qf * npd1 / (s * sigma_sqrt_t);
    let vega = s * qf * npd1 * sqrt_t;
    let vanna = -qf * npd1 * d2 / sigma;
    let vomma = vega * d1 * d2 / sigma;

    let (price, delta, theta, rho, dividend_rho, charm) = match p.kind {
        OptionKind::Call => {
            let price = s * qf * nd1 - k * df * nd2;
            let delta = qf * nd1;
            let theta = -s * qf * npd1 * sigma / (2.0 * sqrt_t)
                - r * k * df * nd2
                + q * s * qf * nd1;
            let rho = k * t * df * nd2;
            let dividend_rho = -s * t * qf * nd1;
            let charm_common =
                qf * npd1 * (2.0 * (r - q) * t - d2 * sigma_sqrt_t)
                    / (2.0 * t * sigma_sqrt_t);
            let charm = -q * qf * nd1 - charm_common;
            (price, delta, theta, rho, dividend_rho, charm)
        }
        OptionKind::Put => {
            let price = k * df * n_nd2 - s * qf * n_nd1;
            let delta = -qf * n_nd1;
            let theta = -s * qf * npd1 * sigma / (2.0 * sqrt_t)
                + r * k * df * n_nd2
                - q * s * qf * n_nd1;
            let rho = -k * t * df * n_nd2;
            let dividend_rho = s * t * qf * n_nd1;
            let charm_common =
                qf * npd1 * (2.0 * (r - q) * t - d2 * sigma_sqrt_t)
                    / (2.0 * t * sigma_sqrt_t);
            let charm = q * qf * n_nd1 - charm_common;
            (price, delta, theta, rho, dividend_rho, charm)
        }
    };

    GreeksResult {
        price,
        delta,
        gamma,
        theta,
        vega,
        rho,
        dividend_rho,
        vanna,
        vomma,
        charm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_norm_cdf_known_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-14);
        assert!((norm_cdf(1.0) - 0.841_344_746_068_542_9).abs() < 1e-10);
        assert!((norm_cdf(-1.0) - 0.158_655_253_931_457_02).abs() < 1e-10);
        assert!((norm_cdf(2.0) - 0.977_249_868_051_820_8).abs() < 1e-10);
        assert!((norm_cdf(-3.0) - 0.001_349_898_031_630_094_5).abs() < 1e-10);
    }

    #[test]
    fn test_norm_cdf_symmetry() {
        for i in -50..=50 {
            let x = i as f64 * 0.1;
            let sum = norm_cdf(x) + norm_cdf(-x);
            assert!((sum - 1.0).abs() < 1e-12, "symmetry failed at x={x}");
        }
    }

    #[test]
    fn test_norm_pdf_symmetry() {
        for i in 0..50 {
            let x = i as f64 * 0.1;
            assert!((norm_pdf(x) - norm_pdf(-x)).abs() < 1e-15);
        }
    }

    #[test]
    fn test_hull_textbook_call() {
        // Hull: S=42, K=40, r=0.10, q=0, σ=0.20, T=0.5 → Call ≈ 4.76
        let p = OptionParams::new(OptionKind::Call, 42.0, 40.0, 0.10, 0.0, 0.20, 0.5)
            .unwrap();
        let price = bs_price(&p);
        assert!((price - 4.7594).abs() < 0.01, "got {price}");
    }

    #[test]
    fn test_put_call_parity() {
        let call = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        let put = OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();

        let cg = bs_greeks(&call);
        let pg = bs_greeks(&put);

        let s = call.spot;
        let k = call.strike;
        let r = call.risk_free_rate;
        let q = call.dividend_yield;
        let t = call.time_to_expiry;

        let lhs = cg.price - pg.price;
        let rhs = s * (-q * t).exp() - k * (-r * t).exp();
        assert!((lhs - rhs).abs() < 1e-10, "parity: {lhs} vs {rhs}");
    }

    #[test]
    fn test_delta_bounds() {
        for k in (50..=150).step_by(10) {
            let call = OptionParams::new(
                OptionKind::Call, 100.0, k as f64, 0.05, 0.0, 0.25, 1.0,
            ).unwrap();
            let g = bs_greeks(&call);
            assert!(g.delta >= 0.0 && g.delta <= 1.0, "call delta OOB: {}", g.delta);

            let put = OptionParams::new(
                OptionKind::Put, 100.0, k as f64, 0.05, 0.0, 0.25, 1.0,
            ).unwrap();
            let g = bs_greeks(&put);
            assert!(g.delta >= -1.0 && g.delta <= 0.0, "put delta OOB: {}", g.delta);
        }
    }

    #[test]
    fn test_gamma_positive() {
        for k in (50..=150).step_by(10) {
            let p = OptionParams::new(OptionKind::Call, 100.0, k as f64, 0.05, 0.0, 0.25, 1.0)
                .unwrap();
            assert!(bs_greeks(&p).gamma > 0.0);
        }
    }

    #[test]
    fn test_gamma_call_put_equal() {
        let call = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        let put = OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        assert!((bs_greeks(&call).gamma - bs_greeks(&put).gamma).abs() < 1e-12);
    }

    #[test]
    fn test_vega_positive_and_equal() {
        let call = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        let put = OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0)
            .unwrap();
        let cg = bs_greeks(&call);
        let pg = bs_greeks(&put);
        assert!(cg.vega > 0.0);
        assert!((cg.vega - pg.vega).abs() < 1e-12);
    }
}
