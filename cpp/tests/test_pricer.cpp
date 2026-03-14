#include <gtest/gtest.h>
#include "pricer/black_scholes.hpp"
#include "pricer/numerical.hpp"
#include "pricer/market_data.hpp"

#include <cmath>

using namespace pricer;

// ═══════════════════════════════════════════════════════════════════════════
// Test fixtures
// ═══════════════════════════════════════════════════════════════════════════

// Hull "Options, Futures, and Other Derivatives" example:
// S=42, K=40, r=0.10, q=0, σ=0.20, T=0.5, Call ≈ 4.76
static constexpr OptionParams kHullCall{
    OptionType::Call, 42.0, 40.0, 0.10, 0.0, 0.20, 0.5
};

// ATM option
static constexpr OptionParams kATMCall{
    OptionType::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0
};

static constexpr OptionParams kATMPut{
    OptionType::Put, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0
};

// Deep ITM call
static constexpr OptionParams kDeepITMCall{
    OptionType::Call, 150.0, 100.0, 0.05, 0.0, 0.20, 0.25
};

// Deep OTM call
static constexpr OptionParams kDeepOTMCall{
    OptionType::Call, 80.0, 120.0, 0.05, 0.0, 0.30, 0.25
};

// ═══════════════════════════════════════════════════════════════════════════
// Normal distribution tests
// ═══════════════════════════════════════════════════════════════════════════

TEST(NormDist, CDF_known_values) {
    EXPECT_NEAR(norm_cdf(0.0), 0.5, 1e-15);
    EXPECT_NEAR(norm_cdf(1.0), 0.8413447460685429, 1e-12);
    EXPECT_NEAR(norm_cdf(-1.0), 0.15865525393145702, 1e-12);
    EXPECT_NEAR(norm_cdf(2.0), 0.9772498680518208, 1e-12);
    EXPECT_NEAR(norm_cdf(-3.0), 0.0013498980316300945, 1e-12);
}

TEST(NormDist, PDF_known_values) {
    EXPECT_NEAR(norm_pdf(0.0), 0.3989422804014327, 1e-12);
    EXPECT_NEAR(norm_pdf(1.0), 0.24197072451914337, 1e-12);
    EXPECT_NEAR(norm_pdf(-1.0), norm_pdf(1.0), 1e-15);  // symmetry
}

TEST(NormDist, CDF_symmetry) {
    for (double x = -5.0; x <= 5.0; x += 0.1) {
        EXPECT_NEAR(norm_cdf(x) + norm_cdf(-x), 1.0, 1e-14);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Analytical pricing tests
// ═══════════════════════════════════════════════════════════════════════════

TEST(AnalyticalPricing, HullTextbookCall) {
    double price = bs_price(kHullCall);
    EXPECT_NEAR(price, 4.7594, 0.001);  // Hull textbook value
}

TEST(AnalyticalPricing, PutCallParity) {
    auto call_g = bs_greeks(kATMCall);
    auto put_g  = bs_greeks(kATMPut);

    const double S = kATMCall.spot, K = kATMCall.strike;
    const double r = kATMCall.risk_free_rate, q = kATMCall.dividend_yield;
    const double T = kATMCall.time_to_expiry;

    double lhs = call_g.price - put_g.price;
    double rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
    EXPECT_NEAR(lhs, rhs, 1e-10);
}

TEST(AnalyticalPricing, DeepITMCallNearIntrinsic) {
    double price = bs_price(kDeepITMCall);
    double intrinsic = kDeepITMCall.spot - kDeepITMCall.strike;
    EXPECT_GT(price, intrinsic * 0.95);  // deep ITM ≈ intrinsic
}

TEST(AnalyticalPricing, DeepOTMCallNearZero) {
    double price = bs_price(kDeepOTMCall);
    EXPECT_GT(price, 0.0);
    EXPECT_LT(price, 1.0);  // very small but positive
}

TEST(AnalyticalPricing, PriceNonNegative) {
    for (double K = 50; K <= 150; K += 5) {
        OptionParams p{OptionType::Call, 100.0, K, 0.05, 0.02, 0.25, 1.0};
        EXPECT_GE(bs_price(p), 0.0);
        p.type = OptionType::Put;
        EXPECT_GE(bs_price(p), 0.0);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Analytical Greeks tests
// ═══════════════════════════════════════════════════════════════════════════

TEST(AnalyticalGreeks, DeltaBounds) {
    // Call delta ∈ [0, 1]
    for (double K = 50; K <= 150; K += 10) {
        OptionParams p{OptionType::Call, 100.0, K, 0.05, 0.0, 0.25, 1.0};
        auto g = bs_greeks(p);
        EXPECT_GE(g.delta, 0.0) << "K=" << K;
        EXPECT_LE(g.delta, 1.0) << "K=" << K;
    }

    // Put delta ∈ [-1, 0]
    for (double K = 50; K <= 150; K += 10) {
        OptionParams p{OptionType::Put, 100.0, K, 0.05, 0.0, 0.25, 1.0};
        auto g = bs_greeks(p);
        EXPECT_GE(g.delta, -1.0) << "K=" << K;
        EXPECT_LE(g.delta, 0.0) << "K=" << K;
    }
}

TEST(AnalyticalGreeks, DeltaPutCallParity) {
    // delta_call - delta_put = e^(-qT)
    auto call_g = bs_greeks(kATMCall);
    auto put_g  = bs_greeks(kATMPut);
    double expected = std::exp(-kATMCall.dividend_yield * kATMCall.time_to_expiry);
    EXPECT_NEAR(call_g.delta - put_g.delta, expected, 1e-10);
}

TEST(AnalyticalGreeks, GammaPositive) {
    for (double K = 50; K <= 150; K += 10) {
        OptionParams p{OptionType::Call, 100.0, K, 0.05, 0.0, 0.25, 1.0};
        EXPECT_GT(bs_greeks(p).gamma, 0.0) << "K=" << K;
    }
}

TEST(AnalyticalGreeks, GammaCallPutEqual) {
    auto call_g = bs_greeks(kATMCall);
    auto put_g  = bs_greeks(kATMPut);
    EXPECT_NEAR(call_g.gamma, put_g.gamma, 1e-12);
}

TEST(AnalyticalGreeks, VegaPositive) {
    auto g = bs_greeks(kATMCall);
    EXPECT_GT(g.vega, 0.0);
}

TEST(AnalyticalGreeks, VegaCallPutEqual) {
    auto call_g = bs_greeks(kATMCall);
    auto put_g  = bs_greeks(kATMPut);
    EXPECT_NEAR(call_g.vega, put_g.vega, 1e-12);
}

TEST(AnalyticalGreeks, ThetaNegative) {
    // Theta is typically negative (time decay)
    auto g = bs_greeks(kATMCall);
    EXPECT_LT(g.theta, 0.0);  // time decay
}

TEST(AnalyticalGreeks, RhoCallPositive) {
    auto g = bs_greeks(kATMCall);
    EXPECT_GT(g.rho, 0.0);  // call benefits from higher rates
}

TEST(AnalyticalGreeks, RhoPutNegative) {
    auto g = bs_greeks(kATMPut);
    EXPECT_LT(g.rho, 0.0);  // put suffers from higher rates
}

// ═══════════════════════════════════════════════════════════════════════════
// Numerical vs Analytical consistency
// ═══════════════════════════════════════════════════════════════════════════

class GreeksConsistencyTest : public ::testing::TestWithParam<OptionParams> {};

TEST_P(GreeksConsistencyTest, NumericalMatchesAnalytical) {
    auto params = GetParam();
    auto analytical = bs_greeks(params);
    auto numerical  = numerical_greeks(params);

    const double price_tol = std::max(1e-6, std::abs(analytical.price) * 1e-6);
    const double greek_tol = 1e-4;

    EXPECT_NEAR(numerical.price, analytical.price, price_tol) << "price mismatch";
    EXPECT_NEAR(numerical.delta, analytical.delta, greek_tol) << "delta mismatch";
    EXPECT_NEAR(numerical.gamma, analytical.gamma, greek_tol) << "gamma mismatch";
    const double theta_tol = std::max(greek_tol * 10, std::abs(analytical.theta) * 0.005);
    EXPECT_NEAR(numerical.theta, analytical.theta, theta_tol) << "theta mismatch";
    EXPECT_NEAR(numerical.vega,  analytical.vega,  greek_tol) << "vega mismatch";
    EXPECT_NEAR(numerical.rho,   analytical.rho,   greek_tol) << "rho mismatch";
    EXPECT_NEAR(numerical.vanna, analytical.vanna,  greek_tol) << "vanna mismatch";
    EXPECT_NEAR(numerical.vomma, analytical.vomma,  greek_tol * 10) << "vomma mismatch";
}

INSTANTIATE_TEST_SUITE_P(
    AllScenarios,
    GreeksConsistencyTest,
    ::testing::Values(
        kHullCall,
        kATMCall,
        kATMPut,
        kDeepITMCall,
        OptionParams{OptionType::Call, 100.0, 100.0, 0.05, 0.0, 0.30, 0.25},
        OptionParams{OptionType::Put,  100.0, 110.0, 0.03, 0.01, 0.20, 2.0},
        OptionParams{OptionType::Call, 50.0,  55.0,  0.08, 0.03, 0.35, 0.1}
    )
);

// ═══════════════════════════════════════════════════════════════════════════
// Market data tests
// ═══════════════════════════════════════════════════════════════════════════

TEST(MarketData, StaticDataReturnsCorrectValues) {
    StaticMarketData data(100.0, 0.05, 0.02, 0.20);
    EXPECT_DOUBLE_EQ(data.spot("ANY"), 100.0);
    EXPECT_DOUBLE_EQ(data.risk_free_rate(), 0.05);
    EXPECT_DOUBLE_EQ(data.dividend_yield("ANY"), 0.02);
    EXPECT_DOUBLE_EQ(data.implied_volatility("ANY", 100.0, 1.0), 0.20);
}

TEST(MarketData, StaticDataRejectsInvalid) {
    EXPECT_THROW(StaticMarketData(-1.0, 0.05, 0.0, 0.20), std::invalid_argument);
    EXPECT_THROW(StaticMarketData(100.0, 0.05, 0.0, -0.20), std::invalid_argument);
}

TEST(MarketData, SnapshotFromSource) {
    StaticMarketData data(42.0, 0.10, 0.0, 0.20);
    auto snap = MarketSnapshot::from_source(data, "TEST", 40.0, 0.5);
    EXPECT_DOUBLE_EQ(snap.spot, 42.0);
    EXPECT_DOUBLE_EQ(snap.risk_free_rate, 0.10);
    EXPECT_DOUBLE_EQ(snap.dividend_yield, 0.0);
    EXPECT_DOUBLE_EQ(snap.volatility, 0.20);
}

TEST(MarketData, SnapshotToParams) {
    MarketSnapshot snap{100.0, 0.05, 0.02, 0.25};
    auto params = snap.to_params(OptionType::Call, 105.0, 0.5);
    EXPECT_EQ(params.type, OptionType::Call);
    EXPECT_DOUBLE_EQ(params.spot, 100.0);
    EXPECT_DOUBLE_EQ(params.strike, 105.0);
    EXPECT_DOUBLE_EQ(params.time_to_expiry, 0.5);
}

TEST(MarketData, MultiTickerData) {
    MultiTickerMarketData data(0.05);
    data.add_ticker("AAPL", {150.0, 0.005, 0.25});
    data.add_ticker("GOOGL", {2800.0, 0.0, 0.30});

    EXPECT_DOUBLE_EQ(data.spot("AAPL"), 150.0);
    EXPECT_DOUBLE_EQ(data.spot("GOOGL"), 2800.0);
    EXPECT_THROW(data.spot("MSFT"), std::out_of_range);
}

TEST(MarketData, MarketDataSwitch) {
    // Demonstrate switching between data sources
    StaticMarketData static_data(100.0, 0.05, 0.0, 0.20);
    MultiTickerMarketData live_data(0.04);
    live_data.add_ticker("SPY", {450.0, 0.015, 0.18});

    const MarketDataSource* source = &static_data;
    auto snap1 = MarketSnapshot::from_source(*source, "SPY", 100.0, 1.0);
    EXPECT_DOUBLE_EQ(snap1.spot, 100.0);

    source = &live_data;
    auto snap2 = MarketSnapshot::from_source(*source, "SPY", 450.0, 1.0);
    EXPECT_DOUBLE_EQ(snap2.spot, 450.0);
}

// ═══════════════════════════════════════════════════════════════════════════
// Validation tests
// ═══════════════════════════════════════════════════════════════════════════

TEST(Validation, RejectsNegativeSpot) {
    EXPECT_THROW(
        OptionParams::validated(OptionType::Call, -100.0, 100.0, 0.05, 0.0, 0.20, 1.0),
        std::invalid_argument
    );
}

TEST(Validation, RejectsZeroStrike) {
    EXPECT_THROW(
        OptionParams::validated(OptionType::Call, 100.0, 0.0, 0.05, 0.0, 0.20, 1.0),
        std::invalid_argument
    );
}

TEST(Validation, RejectsNegativeVol) {
    EXPECT_THROW(
        OptionParams::validated(OptionType::Call, 100.0, 100.0, 0.05, 0.0, -0.20, 1.0),
        std::invalid_argument
    );
}

TEST(Validation, AcceptsNegativeRate) {
    // Negative rates are valid (e.g., EUR, JPY)
    EXPECT_NO_THROW(
        OptionParams::validated(OptionType::Call, 100.0, 100.0, -0.01, 0.0, 0.20, 1.0)
    );
}

TEST(Validation, RejectsInfinity) {
    EXPECT_THROW(
        OptionParams::validated(OptionType::Call, INFINITY, 100.0, 0.05, 0.0, 0.20, 1.0),
        std::invalid_argument
    );
}
