#include "pricer/black_scholes.hpp"

namespace pricer {

double bs_price(const OptionParams& p) {
    p.validate();
    return bs_price_raw(p.type, p.spot, p.strike, p.risk_free_rate,
                        p.dividend_yield, p.volatility, p.time_to_expiry);
}

GreeksResult bs_greeks(const OptionParams& p) {
    p.validate();

    const double S     = p.spot;
    const double K     = p.strike;
    const double r     = p.risk_free_rate;
    const double q     = p.dividend_yield;
    const double sigma = p.volatility;
    const double T     = p.time_to_expiry;

    // Near-expiry: return intrinsic with zero Greeks
    if (T < 1e-12) {
        GreeksResult g{};
        if (p.type == OptionType::Call) {
            g.price = std::max(S - K, 0.0);
            g.delta = (S > K) ? 1.0 : 0.0;
        } else {
            g.price = std::max(K - S, 0.0);
            g.delta = (S < K) ? -1.0 : 0.0;
        }
        return g;
    }

    const auto [d1, d2, sqrt_t] = compute_d1d2(S, K, r, q, sigma, T);

    const double nd1   = norm_cdf(d1);
    const double nd2   = norm_cdf(d2);
    const double n_nd1 = norm_cdf(-d1);
    const double n_nd2 = norm_cdf(-d2);
    const double npd1  = norm_pdf(d1);

    const double df    = std::exp(-r * T);     // discount factor
    const double qf    = std::exp(-q * T);     // dividend factor
    const double sigma_sqrt_t = sigma * sqrt_t;

    GreeksResult g{};

    if (p.type == OptionType::Call) {
        // Price
        g.price = S * qf * nd1 - K * df * nd2;

        // Delta: ∂P/∂S = e^(-qT) * N(d1)
        g.delta = qf * nd1;

        // Theta: ∂P/∂t (per year, negate for time decay)
        g.theta = -S * qf * npd1 * sigma / (2.0 * sqrt_t)
                  - r * K * df * nd2
                  + q * S * qf * nd1;

        // Rho: ∂P/∂r = K * T * e^(-rT) * N(d2)
        g.rho = K * T * df * nd2;

        // Dividend Rho: ∂P/∂q = -S * T * e^(-qT) * N(d1)
        g.dividend_rho = -S * T * qf * nd1;

    } else {
        // Price
        g.price = K * df * n_nd2 - S * qf * n_nd1;

        // Delta: ∂P/∂S = -e^(-qT) * N(-d1)
        g.delta = -qf * n_nd1;

        // Theta
        g.theta = -S * qf * npd1 * sigma / (2.0 * sqrt_t)
                  + r * K * df * n_nd2
                  - q * S * qf * n_nd1;

        // Rho: ∂P/∂r = -K * T * e^(-rT) * N(-d2)
        g.rho = -K * T * df * n_nd2;

        // Dividend Rho: ∂P/∂q = S * T * e^(-qT) * N(-d1)
        g.dividend_rho = S * T * qf * n_nd1;
    }

    // ─── Greeks identical for calls and puts ────────────────────────

    // Gamma: ∂²P/∂S² = e^(-qT) * n(d1) / (S * σ * √T)
    g.gamma = qf * npd1 / (S * sigma_sqrt_t);

    // Vega: ∂P/∂σ = S * e^(-qT) * n(d1) * √T
    g.vega = S * qf * npd1 * sqrt_t;

    // Vanna: ∂²P/∂S∂σ = -e^(-qT) * n(d1) * d2 / σ
    g.vanna = -qf * npd1 * d2 / sigma;

    // Vomma (Volga): ∂²P/∂σ² = vega * d1 * d2 / σ
    g.vomma = g.vega * d1 * d2 / sigma;

    // Charm: ∂delta/∂T = -e^(-qT) * n(d1) * [2(r-q)T - d2*σ*√T] / (2T*σ*√T)
    // (for Call; negate extra for Put)
    const double charm_common = qf * npd1 * (2.0 * (r - q) * T - d2 * sigma_sqrt_t)
                                / (2.0 * T * sigma_sqrt_t);
    if (p.type == OptionType::Call) {
        g.charm = -q * qf * nd1 - charm_common;
    } else {
        g.charm = q * qf * n_nd1 - charm_common;
    }

    return g;
}

} // namespace pricer
