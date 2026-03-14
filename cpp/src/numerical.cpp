#include "pricer/numerical.hpp"
#include "pricer/black_scholes.hpp"

namespace pricer {

GreeksResult numerical_greeks(const OptionParams& p, const FDConfig& cfg) {
    p.validate();

    const auto type = p.type;
    const double S     = p.spot;
    const double K     = p.strike;
    const double r     = p.risk_free_rate;
    const double q     = p.dividend_yield;
    const double sigma = p.volatility;
    const double T     = p.time_to_expiry;

    // Base price
    const double P0 = bs_price_raw(type, S, K, r, q, sigma, T);

    GreeksResult g{};
    g.price = P0;

    // ─── Delta & Gamma: bump spot ───────────────────────────────────
    {
        const double dS = S * cfg.spot_bump_ratio;
        const double P_up   = bs_price_raw(type, S + dS, K, r, q, sigma, T);
        const double P_down = bs_price_raw(type, S - dS, K, r, q, sigma, T);
        g.delta = (P_up - P_down) / (2.0 * dS);
        g.gamma = (P_up - 2.0 * P0 + P_down) / (dS * dS);
    }

    // ─── Vega: bump volatility ──────────────────────────────────────
    {
        const double dv = sigma * cfg.vol_bump_ratio;
        const double P_up   = bs_price_raw(type, S, K, r, q, sigma + dv, T);
        const double P_down = bs_price_raw(type, S, K, r, q, sigma - dv, T);
        g.vega = (P_up - P_down) / (2.0 * dv);
    }

    // ─── Theta: bump time ───────────────────────────────────────────
    {
        const double dT = cfg.time_bump_days / 365.0;
        if (T > dT) {
            const double P_short = bs_price_raw(type, S, K, r, q, sigma, T - dT);
            g.theta = (P_short - P0) / dT;
        } else {
            // Near expiry: forward difference
            const double P_long = bs_price_raw(type, S, K, r, q, sigma, T + dT);
            g.theta = (P0 - P_long) / dT;
        }
    }

    // ─── Rho: bump risk-free rate ───────────────────────────────────
    {
        const double dr = cfg.rate_bump_abs;
        const double P_up   = bs_price_raw(type, S, K, r + dr, q, sigma, T);
        const double P_down = bs_price_raw(type, S, K, r - dr, q, sigma, T);
        g.rho = (P_up - P_down) / (2.0 * dr);
    }

    // ─── Dividend Rho: bump dividend yield ──────────────────────────
    {
        const double dq = cfg.div_bump_abs;
        const double P_up   = bs_price_raw(type, S, K, r, q + dq, sigma, T);
        const double P_down = bs_price_raw(type, S, K, r, q - dq, sigma, T);
        g.dividend_rho = (P_up - P_down) / (2.0 * dq);
    }

    // ─── Vanna: cross-partial ∂²P/∂S∂σ ──────────────────────────────
    {
        const double dS = S * cfg.spot_bump_ratio;
        const double dv = sigma * cfg.vol_bump_ratio;
        const double P_pp = bs_price_raw(type, S + dS, K, r, q, sigma + dv, T);
        const double P_pm = bs_price_raw(type, S + dS, K, r, q, sigma - dv, T);
        const double P_mp = bs_price_raw(type, S - dS, K, r, q, sigma + dv, T);
        const double P_mm = bs_price_raw(type, S - dS, K, r, q, sigma - dv, T);
        g.vanna = (P_pp - P_pm - P_mp + P_mm) / (4.0 * dS * dv);
    }

    // ─── Vomma: ∂²P/∂σ² ─────────────────────────────────────────────
    {
        const double dv = sigma * cfg.vol_bump_ratio;
        const double P_up   = bs_price_raw(type, S, K, r, q, sigma + dv, T);
        const double P_down = bs_price_raw(type, S, K, r, q, sigma - dv, T);
        g.vomma = (P_up - 2.0 * P0 + P_down) / (dv * dv);
    }

    // ─── Charm: ∂delta/∂T = ∂²P/∂S∂T ────────────────────────────────
    {
        const double dS = S * cfg.spot_bump_ratio;
        const double dT = cfg.time_bump_days / 365.0;
        if (T > dT) {
            const double delta_now  = (bs_price_raw(type, S + dS, K, r, q, sigma, T)
                                     - bs_price_raw(type, S - dS, K, r, q, sigma, T)) / (2.0 * dS);
            const double delta_later = (bs_price_raw(type, S + dS, K, r, q, sigma, T - dT)
                                      - bs_price_raw(type, S - dS, K, r, q, sigma, T - dT)) / (2.0 * dS);
            g.charm = (delta_later - delta_now) / dT;
        }
    }

    return g;
}

} // namespace pricer
