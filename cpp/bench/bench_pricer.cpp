#include <benchmark/benchmark.h>
#include "pricer/black_scholes.hpp"
#include "pricer/numerical.hpp"

using namespace pricer;

static void BM_BSPrice(benchmark::State& state) {
    OptionParams p{OptionType::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0};
    for (auto _ : state) {
        benchmark::DoNotOptimize(bs_price(p));
    }
}
BENCHMARK(BM_BSPrice);

static void BM_BSGreeks(benchmark::State& state) {
    OptionParams p{OptionType::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0};
    for (auto _ : state) {
        benchmark::DoNotOptimize(bs_greeks(p));
    }
}
BENCHMARK(BM_BSGreeks);

static void BM_NumericalGreeks(benchmark::State& state) {
    OptionParams p{OptionType::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0};
    for (auto _ : state) {
        benchmark::DoNotOptimize(numerical_greeks(p));
    }
}
BENCHMARK(BM_NumericalGreeks);

static void BM_BatchPricing(benchmark::State& state) {
    const int N = state.range(0);
    std::vector<OptionParams> params(N);
    for (int i = 0; i < N; ++i) {
        params[i] = {OptionType::Call, 100.0, 80.0 + 40.0 * i / N,
                     0.05, 0.02, 0.20, 0.5};
    }

    for (auto _ : state) {
        double sum = 0.0;
        for (const auto& p : params) {
            sum += bs_price(p);
        }
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(state.iterations() * N);
}
BENCHMARK(BM_BatchPricing)->Arg(1000)->Arg(10000)->Arg(100000);

static void BM_BatchGreeks(benchmark::State& state) {
    const int N = state.range(0);
    std::vector<OptionParams> params(N);
    for (int i = 0; i < N; ++i) {
        params[i] = {OptionType::Call, 100.0, 80.0 + 40.0 * i / N,
                     0.05, 0.02, 0.20, 0.5};
    }

    for (auto _ : state) {
        for (const auto& p : params) {
            benchmark::DoNotOptimize(bs_greeks(p));
        }
    }
    state.SetItemsProcessed(state.iterations() * N);
}
BENCHMARK(BM_BatchGreeks)->Arg(1000)->Arg(10000);

BENCHMARK_MAIN();
