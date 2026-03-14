#include "pricer/black_scholes.hpp"
#include "pricer/numerical.hpp"
#include "pricer/market_data.hpp"

#include <cstdio>
#include <chrono>

using namespace pricer;

static void print_greeks(const char* label, const GreeksResult& g) {
    std::printf("  %-12s  %12.6f\n", "Price:", g.price);
    std::printf("  %-12s  %12.6f\n", "Delta:", g.delta);
    std::printf("  %-12s  %12.6f\n", "Gamma:", g.gamma);
    std::printf("  %-12s  %12.6f\n", "Theta:", g.theta);
    std::printf("  %-12s  %12.6f\n", "Vega:", g.vega);
    std::printf("  %-12s  %12.6f\n", "Rho:", g.rho);
    std::printf("  %-12s  %12.6f\n", "DivRho:", g.dividend_rho);
    std::printf("  %-12s  %12.6f\n", "Vanna:", g.vanna);
    std::printf("  %-12s  %12.6f\n", "Vomma:", g.vomma);
    std::printf("  %-12s  %12.6f\n", "Charm:", g.charm);
    (void)label;
}

int main() {
    // ─── Market data source setup ───────────────────────────────────
    StaticMarketData static_data(100.0, 0.05, 0.02, 0.20);

    // Switch to multi-ticker source
    MultiTickerMarketData multi_data(0.05);
    multi_data.add_ticker("AAPL", {150.0, 0.005, 0.25});
    multi_data.add_ticker("GOOGL", {2800.0, 0.0, 0.30});

    // Demonstrate market data switching
    const MarketDataSource* source = &static_data;

    // Capture snapshot
    auto snap = MarketSnapshot::from_source(*source, "ANY", 100.0, 0.5);
    auto params = snap.to_params(OptionType::Call, 100.0, 0.5);

    std::printf("══════════════════════════════════════════════════════\n");
    std::printf("  European Option Pricer (C++ Black-Scholes Engine)\n");
    std::printf("══════════════════════════════════════════════════════\n\n");

    std::printf("Parameters:\n");
    std::printf("  Spot=%.2f  Strike=%.2f  r=%.4f  q=%.4f  σ=%.4f  T=%.4f\n\n",
                params.spot, params.strike, params.risk_free_rate,
                params.dividend_yield, params.volatility, params.time_to_expiry);

    // ─── Analytical Greeks ──────────────────────────────────────────
    std::printf("── Analytical Greeks (Call) ──────────────────────────\n");
    auto analytical = bs_greeks(params);
    print_greeks("Analytical", analytical);

    // ─── Numerical Greeks ───────────────────────────────────────────
    std::printf("\n── Numerical Greeks (Call, Central FD) ──────────────\n");
    auto numerical = numerical_greeks(params);
    print_greeks("Numerical", numerical);

    // ─── Difference ─────────────────────────────────────────────────
    std::printf("\n── Analytical vs Numerical Difference ───────────────\n");
    std::printf("  %-12s  %12.2e\n", "Price:", std::abs(analytical.price - numerical.price));
    std::printf("  %-12s  %12.2e\n", "Delta:", std::abs(analytical.delta - numerical.delta));
    std::printf("  %-12s  %12.2e\n", "Gamma:", std::abs(analytical.gamma - numerical.gamma));
    std::printf("  %-12s  %12.2e\n", "Theta:", std::abs(analytical.theta - numerical.theta));
    std::printf("  %-12s  %12.2e\n", "Vega:", std::abs(analytical.vega - numerical.vega));
    std::printf("  %-12s  %12.2e\n", "Rho:", std::abs(analytical.rho - numerical.rho));

    // ─── Put option ─────────────────────────────────────────────────
    params.type = OptionType::Put;
    std::printf("\n── Analytical Greeks (Put) ───────────────────────────\n");
    auto put_greeks = bs_greeks(params);
    print_greeks("Put", put_greeks);

    // ─── Put-Call parity verification ────────────────────────────────
    const double S = params.spot, K = params.strike;
    const double r = params.risk_free_rate, q = params.dividend_yield, T = params.time_to_expiry;
    const double parity_lhs = analytical.price - put_greeks.price;
    const double parity_rhs = S * std::exp(-q * T) - K * std::exp(-r * T);
    std::printf("\n── Put-Call Parity Verification ──────────────────────\n");
    std::printf("  C - P          = %12.6f\n", parity_lhs);
    std::printf("  S*e^(-qT)-K*e^(-rT) = %12.6f\n", parity_rhs);
    std::printf("  Difference     = %12.2e\n", std::abs(parity_lhs - parity_rhs));

    // ─── Switch to multi-ticker source ──────────────────────────────
    std::printf("\n── Multi-ticker Source (AAPL) ────────────────────────\n");
    source = &multi_data;
    auto aapl_snap = MarketSnapshot::from_source(*source, "AAPL", 155.0, 0.25);
    auto aapl_params = aapl_snap.to_params(OptionType::Call, 155.0, 0.25);
    std::printf("  Spot=%.2f  Strike=%.2f  r=%.4f  q=%.4f  σ=%.4f  T=%.4f\n",
                aapl_params.spot, aapl_params.strike, aapl_params.risk_free_rate,
                aapl_params.dividend_yield, aapl_params.volatility, aapl_params.time_to_expiry);
    auto aapl_greeks = bs_greeks(aapl_params);
    print_greeks("AAPL Call", aapl_greeks);

    // ─── Performance benchmark ──────────────────────────────────────
    std::printf("\n── Performance (single-threaded) ─────────────────────\n");
    constexpr int N = 1'000'000;

    auto t0 = std::chrono::high_resolution_clock::now();
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        OptionParams bp{OptionType::Call, 100.0, 100.0 + 0.01 * (i % 100 - 50),
                        0.05, 0.02, 0.20, 0.5};
        sum += bs_price(bp);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  %d prices in %.1f ms (%.0f prices/sec)\n", N, ms, N / (ms / 1000.0));
    std::printf("  (checksum: %.6f)\n", sum / N);

    t0 = std::chrono::high_resolution_clock::now();
    sum = 0.0;
    for (int i = 0; i < N; ++i) {
        OptionParams bp{OptionType::Call, 100.0, 100.0 + 0.01 * (i % 100 - 50),
                        0.05, 0.02, 0.20, 0.5};
        auto g = bs_greeks(bp);
        sum += g.delta;
    }
    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  %d full Greeks in %.1f ms (%.0f Greeks/sec)\n", N, ms, N / (ms / 1000.0));

    return 0;
}
