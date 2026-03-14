# European Option Pricing Engine

Production-grade Black-Scholes-Merton pricing engine with full Greeks, implemented in both **C++** and **Rust**.

## Features

- **Black-Scholes-Merton** closed-form pricing for European calls and puts
- **10 Greeks**: Delta, Gamma, Theta, Vega, Rho, Dividend Rho, Vanna, Vomma, Charm
- **Three computation methods**:
  - Analytical (closed-form, exact)
  - Numerical (central finite differences, independent validation)
  - Autodiff (reverse-mode automatic differentiation, Rust only — machine-precision 1st order Greeks)
- **Market data abstraction**: switchable data sources (static, multi-ticker) with snapshot-based consistency
- **Input validation**: rejects invalid parameters (negative spot/vol, NaN, Inf)
- **Optimized**: ~37M Greeks/sec (C++), ~36M Greeks/sec (Rust) on Apple Silicon

## Project Structure

```
├── cpp/                          # C++ engine
│   ├── include/pricer/
│   │   ├── types.hpp             # OptionParams, GreeksResult
│   │   ├── black_scholes.hpp     # Analytical BS formulas (norm_cdf via erfc)
│   │   ├── numerical.hpp         # Finite difference Greeks
│   │   └── market_data.hpp       # MarketDataSource interface + implementations
│   ├── src/
│   │   ├── black_scholes.cpp     # Closed-form Greeks implementation
│   │   ├── numerical.cpp         # Central FD implementation
│   │   └── main.cpp              # Demo + inline benchmark
│   ├── tests/test_pricer.cpp     # 35 tests (GoogleTest)
│   └── bench/bench_pricer.cpp    # Google Benchmark suite
│
└── rust/                         # Rust engine
    ├── src/
    │   ├── analytical.rs         # Analytical BS (libm::erfc, 15-digit precision)
    │   ├── numerical.rs          # Central FD Greeks
    │   ├── autodiff.rs           # Custom reverse-mode AD tape
    │   ├── market_data.rs        # MarketDataSource trait + implementations
    │   └── types.rs              # OptionParams, GreeksResult, validation
    ├── examples/price_option.rs  # Demo comparing all 3 methods
    ├── tests/integration.rs      # 17 integration tests (3-way cross-validation)
    └── benches/pricer_bench.rs   # Criterion benchmarks
```

## Quick Start

### C++

```bash
cd cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Run demo
./pricer

# Run tests
ctest

# Run benchmarks
./pricer_bench
```

Requires: CMake 3.20+, C++20 compiler. GoogleTest and Google Benchmark are fetched automatically via CMake FetchContent.

### Rust

```bash
cd rust

# Run demo
cargo run --release --example price_option

# Run tests
cargo test

# Run benchmarks
cargo bench
```

Requires: Rust 1.70+

## Usage Example

### C++

```cpp
#include "pricer/black_scholes.hpp"
#include "pricer/numerical.hpp"
#include "pricer/market_data.hpp"

using namespace pricer;

// Direct pricing
auto params = OptionParams::validated(OptionType::Call, 100.0, 105.0, 0.05, 0.02, 0.25, 1.0);
auto greeks = bs_greeks(params);
// greeks.price, greeks.delta, greeks.gamma, ...

// With market data source
StaticMarketData data(100.0, 0.05, 0.02, 0.25);
auto snap = MarketSnapshot::from_source(data, "AAPL", 105.0, 1.0);
auto p = snap.to_params(OptionType::Call, 105.0, 1.0);

// Numerical validation
auto num_greeks = numerical_greeks(params);
```

### Rust

```rust
use euro_pricer::analytical::{bs_price, bs_greeks};
use euro_pricer::autodiff::autodiff_greeks;
use euro_pricer::market_data::*;
use euro_pricer::types::*;

// Direct pricing
let params = OptionParams::new(OptionKind::Call, 100.0, 105.0, 0.05, 0.02, 0.25, 1.0).unwrap();
let greeks = bs_greeks(&params);

// Autodiff Greeks (machine-precision delta, vega, rho)
let ad = autodiff_greeks(&params);

// Market data switching
let source = StaticMarketData::new(100.0, 0.05, 0.02, 0.25);
let snap = MarketSnapshot::from_source(&source, "AAPL", 105.0, 1.0);
let p = snap.to_params(OptionKind::Call, 105.0, 1.0).unwrap();
```

## Greeks Reference

| Greek | Formula | Description |
|---|---|---|
| Delta | dP/dS | Price sensitivity to spot |
| Gamma | d²P/dS² | Delta sensitivity to spot |
| Theta | dP/dt | Time decay (annualized) |
| Vega | dP/dσ | Sensitivity to volatility |
| Rho | dP/dr | Sensitivity to risk-free rate |
| Dividend Rho | dP/dq | Sensitivity to dividend yield |
| Vanna | d²P/dSdσ | Delta sensitivity to vol |
| Vomma | d²P/dσ² | Vega sensitivity to vol |
| Charm | d²P/dSdt | Delta decay |

## Validation

Both engines are validated against:

- **Hull textbook values** (S=42, K=40, r=0.10, σ=0.20, T=0.5 → Call ≈ 4.76)
- **Put-call parity**: C - P = Se^(-qT) - Ke^(-rT) (verified to 1e-14)
- **Delta bounds**: Call ∈ [0,1], Put ∈ [-1,0]
- **Delta parity**: Δ_call - Δ_put = e^(-qT)
- **Gamma equality**: Γ_call = Γ_put
- **Cross-method consistency**: Analytical vs Numerical vs Autodiff

## Performance

Benchmarked on Apple Silicon (single-threaded):

| Operation | C++ | Rust |
|---|---|---|
| Single price | ~27M/sec | ~41M/sec |
| Full Greeks (10) | ~37M/sec | ~36M/sec |

## License

MIT
