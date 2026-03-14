#pragma once

#include "types.hpp"

namespace pricer {

/// Configuration for finite difference step sizes
struct FDConfig {
    double spot_bump_ratio   = 0.001;   // dS = S * ratio
    double vol_bump_ratio    = 0.001;   // dσ = σ * ratio
    double rate_bump_abs     = 0.0001;  // dr = 1bp
    double div_bump_abs      = 0.0001;  // dq = 1bp
    double time_bump_days    = 1.0;     // dT = 1 day
};

/// Compute all Greeks via central finite differences
/// Independent validation of analytical Greeks
[[nodiscard]] GreeksResult numerical_greeks(const OptionParams& p,
                                             const FDConfig& config = FDConfig{});

} // namespace pricer
