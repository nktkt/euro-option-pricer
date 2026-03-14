use crate::analytical::bs_price_raw;
use crate::types::{GreeksResult, OptionParams};

/// Configuration for finite difference step sizes
#[derive(Debug, Clone, Copy)]
pub struct FDConfig {
    pub spot_bump_ratio: f64,   // dS = S * ratio
    pub vol_bump_ratio: f64,    // dσ = σ * ratio
    pub rate_bump_abs: f64,     // dr (absolute)
    pub div_bump_abs: f64,      // dq (absolute)
    pub time_bump_days: f64,    // dT in days
}

impl Default for FDConfig {
    fn default() -> Self {
        Self {
            spot_bump_ratio: 0.001,
            vol_bump_ratio: 0.001,
            rate_bump_abs: 0.0001,
            div_bump_abs: 0.0001,
            time_bump_days: 1.0,
        }
    }
}

/// Compute all Greeks via central finite differences.
/// Independent validation of analytical Greeks.
pub fn numerical_greeks(p: &OptionParams, config: &FDConfig) -> GreeksResult {
    let kind = p.kind;
    let s = p.spot;
    let k = p.strike;
    let r = p.risk_free_rate;
    let q = p.dividend_yield;
    let sigma = p.volatility;
    let t = p.time_to_expiry;

    let p0 = bs_price_raw(kind, s, k, r, q, sigma, t);

    // Delta & Gamma: bump spot
    let ds = s * config.spot_bump_ratio;
    let p_up = bs_price_raw(kind, s + ds, k, r, q, sigma, t);
    let p_down = bs_price_raw(kind, s - ds, k, r, q, sigma, t);
    let delta = (p_up - p_down) / (2.0 * ds);
    let gamma = (p_up - 2.0 * p0 + p_down) / (ds * ds);

    // Vega: bump volatility
    let dv = sigma * config.vol_bump_ratio;
    let pv_up = bs_price_raw(kind, s, k, r, q, sigma + dv, t);
    let pv_down = bs_price_raw(kind, s, k, r, q, sigma - dv, t);
    let vega = (pv_up - pv_down) / (2.0 * dv);

    // Theta: bump time
    let dt = config.time_bump_days / 365.0;
    let theta = if t > dt {
        let p_short = bs_price_raw(kind, s, k, r, q, sigma, t - dt);
        (p_short - p0) / dt
    } else {
        let p_long = bs_price_raw(kind, s, k, r, q, sigma, t + dt);
        (p0 - p_long) / dt
    };

    // Rho: bump rate
    let dr = config.rate_bump_abs;
    let pr_up = bs_price_raw(kind, s, k, r + dr, q, sigma, t);
    let pr_down = bs_price_raw(kind, s, k, r - dr, q, sigma, t);
    let rho = (pr_up - pr_down) / (2.0 * dr);

    // Dividend Rho: bump dividend yield
    let dq = config.div_bump_abs;
    let pq_up = bs_price_raw(kind, s, k, r, q + dq, sigma, t);
    let pq_down = bs_price_raw(kind, s, k, r, q - dq, sigma, t);
    let dividend_rho = (pq_up - pq_down) / (2.0 * dq);

    // Vanna: cross-partial ∂²P/∂S∂σ
    let pp = bs_price_raw(kind, s + ds, k, r, q, sigma + dv, t);
    let pm = bs_price_raw(kind, s + ds, k, r, q, sigma - dv, t);
    let mp = bs_price_raw(kind, s - ds, k, r, q, sigma + dv, t);
    let mm = bs_price_raw(kind, s - ds, k, r, q, sigma - dv, t);
    let vanna = (pp - pm - mp + mm) / (4.0 * ds * dv);

    // Vomma: ∂²P/∂σ²
    let vomma = (pv_up - 2.0 * p0 + pv_down) / (dv * dv);

    // Charm: ∂delta/∂T
    let charm = if t > dt {
        let delta_now = (bs_price_raw(kind, s + ds, k, r, q, sigma, t)
            - bs_price_raw(kind, s - ds, k, r, q, sigma, t))
            / (2.0 * ds);
        let delta_later = (bs_price_raw(kind, s + ds, k, r, q, sigma, t - dt)
            - bs_price_raw(kind, s - ds, k, r, q, sigma, t - dt))
            / (2.0 * ds);
        (delta_later - delta_now) / dt
    } else {
        0.0
    };

    GreeksResult {
        price: p0,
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
    use crate::analytical::bs_greeks;
    use crate::types::{OptionKind, OptionParams};

    fn assert_greeks_close(analytical: &GreeksResult, numerical: &GreeksResult, tol: f64) {
        assert!(
            (analytical.price - numerical.price).abs() < tol.max(analytical.price.abs() * 1e-6),
            "price: {} vs {}",
            analytical.price,
            numerical.price
        );
        assert!(
            (analytical.delta - numerical.delta).abs() < tol,
            "delta: {} vs {}",
            analytical.delta,
            numerical.delta
        );
        assert!(
            (analytical.gamma - numerical.gamma).abs() < tol,
            "gamma: {} vs {}",
            analytical.gamma,
            numerical.gamma
        );
        assert!(
            (analytical.theta - numerical.theta).abs()
                < (tol * 50.0).max(analytical.theta.abs() * 0.01),
            "theta: {} vs {} (diff={})",
            analytical.theta,
            numerical.theta,
            (analytical.theta - numerical.theta).abs()
        );
        assert!(
            (analytical.vega - numerical.vega).abs() < tol,
            "vega: {} vs {}",
            analytical.vega,
            numerical.vega
        );
        assert!(
            (analytical.rho - numerical.rho).abs() < tol,
            "rho: {} vs {}",
            analytical.rho,
            numerical.rho
        );
    }

    #[test]
    fn test_numerical_matches_analytical_atm_call() {
        let p =
            OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
        let a = bs_greeks(&p);
        let n = numerical_greeks(&p, &FDConfig::default());
        assert_greeks_close(&a, &n, 1e-4);
    }

    #[test]
    fn test_numerical_matches_analytical_atm_put() {
        let p =
            OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
        let a = bs_greeks(&p);
        let n = numerical_greeks(&p, &FDConfig::default());
        assert_greeks_close(&a, &n, 1e-4);
    }

    #[test]
    fn test_numerical_matches_analytical_hull() {
        let p = OptionParams::new(OptionKind::Call, 42.0, 40.0, 0.10, 0.0, 0.20, 0.5).unwrap();
        let a = bs_greeks(&p);
        let n = numerical_greeks(&p, &FDConfig::default());
        assert_greeks_close(&a, &n, 1e-4);
    }

    #[test]
    fn test_numerical_matches_analytical_otm_put() {
        let p =
            OptionParams::new(OptionKind::Put, 100.0, 110.0, 0.03, 0.01, 0.20, 2.0).unwrap();
        let a = bs_greeks(&p);
        let n = numerical_greeks(&p, &FDConfig::default());
        assert_greeks_close(&a, &n, 1e-4);
    }
}
