#pragma once

#include "types.hpp"
#include <cmath>

namespace pricer {

// ─── Constants ──────────────────────────────────────────────────────────────

inline constexpr double kSqrt2     = 1.4142135623730950488;
inline constexpr double kInvSqrt2  = 0.7071067811865475244;
inline constexpr double kInvSqrt2Pi = 0.3989422804014326779;

// ─── Standard normal distribution functions ─────────────────────────────────

/// Standard normal PDF: n(x) = (1/√(2π)) * exp(-x²/2)
[[nodiscard]] inline double norm_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

/// Standard normal CDF using erfc for full double precision (~15 digits)
/// N(x) = 0.5 * erfc(-x / √2)
[[nodiscard]] inline double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

// ─── Internal: compute d1, d2 ───────────────────────────────────────────────

struct D1D2 {
    double d1;
    double d2;
    double sqrt_t;
};

[[nodiscard]] inline D1D2 compute_d1d2(double S, double K, double r, double q,
                                         double sigma, double T) noexcept {
    const double sqrt_t = std::sqrt(T);
    const double sigma_sqrt_t = sigma * sqrt_t;
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sigma_sqrt_t;
    const double d2 = d1 - sigma_sqrt_t;
    return {d1, d2, sqrt_t};
}

// ─── Black-Scholes price ────────────────────────────────────────────────────

/// Compute Black-Scholes-Merton price for European option
[[nodiscard]] double bs_price(const OptionParams& p);

/// Price-only function (no struct overhead) for numerical differentiation
[[nodiscard]] inline double bs_price_raw(OptionType type, double S, double K,
                                          double r, double q, double sigma, double T) noexcept {
    if (T < 1e-12) {
        // At expiry: intrinsic value
        const double intrinsic = (type == OptionType::Call) ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
        return intrinsic * std::exp(-r * T);
    }

    const auto [d1, d2, sqrt_t] = compute_d1d2(S, K, r, q, sigma, T);
    const double df = std::exp(-r * T);
    const double qf = std::exp(-q * T);

    if (type == OptionType::Call) {
        return S * qf * norm_cdf(d1) - K * df * norm_cdf(d2);
    } else {
        return K * df * norm_cdf(-d2) - S * qf * norm_cdf(-d1);
    }
}

// ─── Analytical Greeks ──────────────────────────────────────────────────────

/// Compute all Greeks analytically (closed-form Black-Scholes-Merton)
[[nodiscard]] GreeksResult bs_greeks(const OptionParams& p);

} // namespace pricer
