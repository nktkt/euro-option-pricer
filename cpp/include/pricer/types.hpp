#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace pricer {

enum class OptionType : int {
    Call = 1,
    Put = -1
};

struct OptionParams {
    OptionType type;
    double spot;            // S: underlying price
    double strike;          // K: strike price
    double risk_free_rate;  // r: continuously compounded risk-free rate
    double dividend_yield;  // q: continuous dividend yield
    double volatility;      // σ: annualized volatility
    double time_to_expiry;  // T: time to expiry in years

    void validate() const {
        if (spot <= 0.0)
            throw std::invalid_argument("spot must be positive: " + std::to_string(spot));
        if (strike <= 0.0)
            throw std::invalid_argument("strike must be positive: " + std::to_string(strike));
        if (volatility <= 0.0)
            throw std::invalid_argument("volatility must be positive: " + std::to_string(volatility));
        if (time_to_expiry <= 0.0)
            throw std::invalid_argument("time_to_expiry must be positive: " + std::to_string(time_to_expiry));
        if (!std::isfinite(spot) || !std::isfinite(strike) || !std::isfinite(risk_free_rate) ||
            !std::isfinite(dividend_yield) || !std::isfinite(volatility) || !std::isfinite(time_to_expiry))
            throw std::invalid_argument("all parameters must be finite");
    }

    static OptionParams validated(OptionType type, double spot, double strike,
                                   double r, double q, double vol, double T) {
        OptionParams p{type, spot, strike, r, q, vol, T};
        p.validate();
        return p;
    }
};

struct alignas(64) GreeksResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    double theta = 0.0;
    double vega  = 0.0;
    double rho   = 0.0;
    double dividend_rho = 0.0;
    double vanna = 0.0;
    double charm = 0.0;
    double vomma = 0.0;
};

} // namespace pricer
