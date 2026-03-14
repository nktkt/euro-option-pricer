//! Automatic differentiation Greeks using a custom reverse-mode AD engine.
//!
//! This provides machine-precision first-order Greeks (delta, theta, vega, rho)
//! without finite differences. Gamma is computed via a hybrid approach
//! (AD delta + finite difference) since the AD engine is first-order only.

use crate::types::{GreeksResult, OptionKind, OptionParams};

// ═══════════════════════════════════════════════════════════════════════════
// Minimal reverse-mode AD tape
// ═══════════════════════════════════════════════════════════════════════════

/// Index into the tape
#[derive(Clone, Copy)]
struct NodeIdx(usize);

/// A node in the computation graph
struct Node {
    /// Partial derivative w.r.t. left parent, right parent
    partials: [f64; 2],
    /// Parent indices (usize::MAX = no parent)
    parents: [usize; 2],
}

/// Computation graph (tape) for reverse-mode AD
struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
        }
    }

    fn var(&mut self, _val: f64) -> NodeIdx {
        let idx = self.nodes.len();
        self.nodes.push(Node {
            partials: [0.0; 2],
            parents: [usize::MAX; 2],
        });
        NodeIdx(idx)
    }

    fn unary(&mut self, parent: NodeIdx, partial: f64) -> NodeIdx {
        let idx = self.nodes.len();
        self.nodes.push(Node {
            partials: [partial, 0.0],
            parents: [parent.0, usize::MAX],
        });
        NodeIdx(idx)
    }

    fn binary(&mut self, left: NodeIdx, right: NodeIdx, dl: f64, dr: f64) -> NodeIdx {
        let idx = self.nodes.len();
        self.nodes.push(Node {
            partials: [dl, dr],
            parents: [left.0, right.0],
        });
        NodeIdx(idx)
    }

    /// Reverse-mode accumulation: compute all partial derivatives
    fn accumulate(&self, output: NodeIdx) -> Vec<f64> {
        let n = self.nodes.len();
        let mut adjoints = vec![0.0; n];
        adjoints[output.0] = 1.0;

        for i in (0..n).rev() {
            let adj = adjoints[i];
            if adj == 0.0 {
                continue;
            }
            let node = &self.nodes[i];
            for k in 0..2 {
                if node.parents[k] != usize::MAX {
                    adjoints[node.parents[k]] += adj * node.partials[k];
                }
            }
        }

        adjoints
    }
}

/// Dual value: (value, node index in tape)
#[derive(Clone, Copy)]
struct Dual {
    val: f64,
    idx: NodeIdx,
}

impl Dual {
    #[allow(dead_code)]
    fn constant(tape: &mut Tape, val: f64) -> Self {
        Self {
            val,
            idx: tape.var(val),
        }
    }
}

fn ad_add(tape: &mut Tape, a: Dual, b: Dual) -> Dual {
    Dual {
        val: a.val + b.val,
        idx: tape.binary(a.idx, b.idx, 1.0, 1.0),
    }
}

fn ad_sub(tape: &mut Tape, a: Dual, b: Dual) -> Dual {
    Dual {
        val: a.val - b.val,
        idx: tape.binary(a.idx, b.idx, 1.0, -1.0),
    }
}

fn ad_mul(tape: &mut Tape, a: Dual, b: Dual) -> Dual {
    // d(a*b) = b*da + a*db
    Dual {
        val: a.val * b.val,
        idx: tape.binary(a.idx, b.idx, b.val, a.val),
    }
}

fn ad_div(tape: &mut Tape, a: Dual, b: Dual) -> Dual {
    // d(a/b) = da/b - a*db/b²
    let val = a.val / b.val;
    Dual {
        val,
        idx: tape.binary(a.idx, b.idx, 1.0 / b.val, -a.val / (b.val * b.val)),
    }
}

fn ad_neg(tape: &mut Tape, a: Dual) -> Dual {
    Dual {
        val: -a.val,
        idx: tape.unary(a.idx, -1.0),
    }
}

fn ad_exp(tape: &mut Tape, a: Dual) -> Dual {
    let val = a.val.exp();
    Dual {
        val,
        idx: tape.unary(a.idx, val), // d(exp(x)) = exp(x)
    }
}

fn ad_ln(tape: &mut Tape, a: Dual) -> Dual {
    Dual {
        val: a.val.ln(),
        idx: tape.unary(a.idx, 1.0 / a.val),
    }
}

fn ad_sqrt(tape: &mut Tape, a: Dual) -> Dual {
    let val = a.val.sqrt();
    Dual {
        val,
        idx: tape.unary(a.idx, 0.5 / val),
    }
}

/// N(x) computed with AD tracking
/// N(x) = 0.5 * (1 + erf(x/√2))
/// We use a polynomial approximation of N(x) that is AD-compatible.
fn ad_norm_cdf(tape: &mut Tape, x: Dual) -> Dual {
    // Use the actual norm_cdf value, and the derivative n(x) = norm_pdf
    let cdf_val = crate::analytical::norm_cdf(x.val);
    let pdf_val = crate::analytical::norm_pdf(x.val);
    Dual {
        val: cdf_val,
        idx: tape.unary(x.idx, pdf_val), // dN(x)/dx = n(x)
    }
}

fn ad_scale(tape: &mut Tape, a: Dual, c: f64) -> Dual {
    Dual {
        val: a.val * c,
        idx: tape.unary(a.idx, c),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Autodiff Greeks computation
// ═══════════════════════════════════════════════════════════════════════════

/// Compute Greeks using reverse-mode automatic differentiation.
///
/// First-order Greeks (delta, vega, theta, rho) are exact to machine precision.
/// Gamma is computed via hybrid approach: AD delta at bumped spots.
pub fn autodiff_greeks(p: &OptionParams) -> GreeksResult {
    let (price_val, adjoints, var_indices) = compute_ad_pass(
        p.kind,
        p.spot,
        p.strike,
        p.risk_free_rate,
        p.dividend_yield,
        p.volatility,
        p.time_to_expiry,
    );

    let delta = adjoints[var_indices.spot];
    let vega = adjoints[var_indices.sigma];
    let theta_raw = adjoints[var_indices.t];
    let rho = adjoints[var_indices.r];
    let dividend_rho = adjoints[var_indices.q];

    // Gamma via hybrid: AD delta at S±dS
    let ds = p.spot * 0.001;
    let (_, adj_up, idx_up) = compute_ad_pass(
        p.kind,
        p.spot + ds,
        p.strike,
        p.risk_free_rate,
        p.dividend_yield,
        p.volatility,
        p.time_to_expiry,
    );
    let (_, adj_down, idx_down) = compute_ad_pass(
        p.kind,
        p.spot - ds,
        p.strike,
        p.risk_free_rate,
        p.dividend_yield,
        p.volatility,
        p.time_to_expiry,
    );
    let delta_up = adj_up[idx_up.spot];
    let delta_down = adj_down[idx_down.spot];
    let gamma = (delta_up - delta_down) / (2.0 * ds);

    // Vanna via hybrid: AD delta at σ±dσ
    let dv = p.volatility * 0.001;
    let (_, adj_vup, idx_vup) = compute_ad_pass(
        p.kind,
        p.spot,
        p.strike,
        p.risk_free_rate,
        p.dividend_yield,
        p.volatility + dv,
        p.time_to_expiry,
    );
    let (_, adj_vdown, idx_vdown) = compute_ad_pass(
        p.kind,
        p.spot,
        p.strike,
        p.risk_free_rate,
        p.dividend_yield,
        p.volatility - dv,
        p.time_to_expiry,
    );
    let vanna = (adj_vup[idx_vup.spot] - adj_vdown[idx_vdown.spot]) / (2.0 * dv);

    // Vomma via hybrid: AD vega at σ±dσ
    let vomma = (adj_vup[idx_vup.sigma] - adj_vdown[idx_vdown.sigma]) / (2.0 * dv);

    // Charm via hybrid: AD delta at T±dT
    let dt = 1.0 / 365.0;
    let charm = if p.time_to_expiry > dt {
        let (_, adj_tdown, idx_tdown) = compute_ad_pass(
            p.kind,
            p.spot,
            p.strike,
            p.risk_free_rate,
            p.dividend_yield,
            p.volatility,
            p.time_to_expiry - dt,
        );
        (adj_tdown[idx_tdown.spot] - delta) / dt
    } else {
        0.0
    };

    GreeksResult {
        price: price_val,
        delta,
        gamma,
        theta: -theta_raw, // convention: theta = -∂P/∂T
        vega,
        rho,
        dividend_rho,
        vanna,
        vomma,
        charm,
    }
}

struct VarIndices {
    spot: usize,
    #[allow(dead_code)]
    strike: usize,
    r: usize,
    q: usize,
    sigma: usize,
    t: usize,
}

fn compute_ad_pass(
    kind: OptionKind,
    spot: f64,
    strike: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
) -> (f64, Vec<f64>, VarIndices) {
    let mut tape = Tape::with_capacity(50);

    // Input variables
    let s = Dual {
        val: spot,
        idx: tape.var(spot),
    };
    let k = Dual {
        val: strike,
        idx: tape.var(strike),
    };
    let r_var = Dual {
        val: r,
        idx: tape.var(r),
    };
    let q_var = Dual {
        val: q,
        idx: tape.var(q),
    };
    let sigma_var = Dual {
        val: sigma,
        idx: tape.var(sigma),
    };
    let t_var = Dual {
        val: t,
        idx: tape.var(t),
    };

    let indices = VarIndices {
        spot: s.idx.0,
        strike: k.idx.0,
        r: r_var.idx.0,
        q: q_var.idx.0,
        sigma: sigma_var.idx.0,
        t: t_var.idx.0,
    };

    // BS formula using AD operations:
    // d1 = (ln(S/K) + (r - q + σ²/2) * T) / (σ * √T)
    let s_over_k = ad_div(&mut tape, s, k);
    let ln_sk = ad_ln(&mut tape, s_over_k);

    let sigma_sq = ad_mul(&mut tape, sigma_var, sigma_var);
    let half_sigma_sq = ad_scale(&mut tape, sigma_sq, 0.5);
    let r_minus_q = ad_sub(&mut tape, r_var, q_var);
    let drift = ad_add(&mut tape, r_minus_q, half_sigma_sq);
    let drift_t = ad_mul(&mut tape, drift, t_var);
    let numerator = ad_add(&mut tape, ln_sk, drift_t);

    let sqrt_t = ad_sqrt(&mut tape, t_var);
    let sigma_sqrt_t = ad_mul(&mut tape, sigma_var, sqrt_t);
    let d1 = ad_div(&mut tape, numerator, sigma_sqrt_t);
    let d2 = ad_sub(&mut tape, d1, sigma_sqrt_t);

    // Discount factors
    let neg_r = ad_neg(&mut tape, r_var);
    let neg_rt = ad_mul(&mut tape, neg_r, t_var);
    let df = ad_exp(&mut tape, neg_rt); // e^(-rT)

    let neg_q = ad_neg(&mut tape, q_var);
    let neg_qt = ad_mul(&mut tape, neg_q, t_var);
    let qf = ad_exp(&mut tape, neg_qt); // e^(-qT)

    // Price
    let price = match kind {
        OptionKind::Call => {
            let nd1 = ad_norm_cdf(&mut tape, d1);
            let nd2 = ad_norm_cdf(&mut tape, d2);
            let qf_nd1 = ad_mul(&mut tape, qf, nd1);
            let term1 = ad_mul(&mut tape, s, qf_nd1);
            let df_nd2 = ad_mul(&mut tape, df, nd2);
            let term2 = ad_mul(&mut tape, k, df_nd2);
            ad_sub(&mut tape, term1, term2)
        }
        OptionKind::Put => {
            let neg_d1 = ad_neg(&mut tape, d1);
            let neg_d2 = ad_neg(&mut tape, d2);
            let n_neg_d2 = ad_norm_cdf(&mut tape, neg_d2);
            let n_neg_d1 = ad_norm_cdf(&mut tape, neg_d1);
            let df_nnd2 = ad_mul(&mut tape, df, n_neg_d2);
            let term1 = ad_mul(&mut tape, k, df_nnd2);
            let qf_nnd1 = ad_mul(&mut tape, qf, n_neg_d1);
            let term2 = ad_mul(&mut tape, s, qf_nnd1);
            ad_sub(&mut tape, term1, term2)
        }
    };

    let adjoints = tape.accumulate(price.idx);

    (price.val, adjoints, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytical::bs_greeks;
    use crate::types::OptionParams;

    #[test]
    fn test_autodiff_matches_analytical_call() {
        let p =
            OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
        let a = bs_greeks(&p);
        let ad = autodiff_greeks(&p);

        assert!((a.price - ad.price).abs() < 1e-10, "price: {} vs {}", a.price, ad.price);
        assert!((a.delta - ad.delta).abs() < 1e-10, "delta: {} vs {}", a.delta, ad.delta);
        assert!((a.gamma - ad.gamma).abs() < 1e-4, "gamma: {} vs {}", a.gamma, ad.gamma);
        assert!((a.theta - ad.theta).abs() < 1e-4, "theta: {} vs {}", a.theta, ad.theta);
        assert!((a.vega - ad.vega).abs() < 1e-10, "vega: {} vs {}", a.vega, ad.vega);
        assert!((a.rho - ad.rho).abs() < 1e-10, "rho: {} vs {}", a.rho, ad.rho);
    }

    #[test]
    fn test_autodiff_matches_analytical_put() {
        let p =
            OptionParams::new(OptionKind::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
        let a = bs_greeks(&p);
        let ad = autodiff_greeks(&p);

        assert!((a.price - ad.price).abs() < 1e-10, "price");
        assert!((a.delta - ad.delta).abs() < 1e-10, "delta");
        assert!((a.gamma - ad.gamma).abs() < 1e-4, "gamma");
        assert!((a.vega - ad.vega).abs() < 1e-10, "vega");
        assert!((a.rho - ad.rho).abs() < 1e-10, "rho");
    }

    #[test]
    fn test_autodiff_hull_example() {
        let p = OptionParams::new(OptionKind::Call, 42.0, 40.0, 0.10, 0.0, 0.20, 0.5).unwrap();
        let a = bs_greeks(&p);
        let ad = autodiff_greeks(&p);

        assert!((a.price - ad.price).abs() < 1e-10);
        assert!((a.delta - ad.delta).abs() < 1e-10);
        assert!((a.vega - ad.vega).abs() < 1e-10);
    }

    #[test]
    fn test_autodiff_deep_itm() {
        let p = OptionParams::new(OptionKind::Call, 150.0, 100.0, 0.05, 0.0, 0.20, 0.25).unwrap();
        let a = bs_greeks(&p);
        let ad = autodiff_greeks(&p);

        assert!((a.price - ad.price).abs() < 1e-8);
        assert!((a.delta - ad.delta).abs() < 1e-8);
    }
}
