use euro_pricer::analytical::{bs_greeks, bs_price};
use euro_pricer::autodiff::autodiff_greeks;
use euro_pricer::market_data::*;
use euro_pricer::numerical::{numerical_greeks, FDConfig};
use euro_pricer::types::*;

fn print_greeks(label: &str, g: &GreeksResult) {
    println!("  {label}:");
    println!("    Price:      {:>12.6}", g.price);
    println!("    Delta:      {:>12.6}", g.delta);
    println!("    Gamma:      {:>12.6}", g.gamma);
    println!("    Theta:      {:>12.6}", g.theta);
    println!("    Vega:       {:>12.6}", g.vega);
    println!("    Rho:        {:>12.6}", g.rho);
    println!("    DivRho:     {:>12.6}", g.dividend_rho);
    println!("    Vanna:      {:>12.6}", g.vanna);
    println!("    Vomma:      {:>12.6}", g.vomma);
    println!("    Charm:      {:>12.6}", g.charm);
}

fn main() {
    println!("══════════════════════════════════════════════════════");
    println!("  European Option Pricer (Rust Black-Scholes Engine)");
    println!("══════════════════════════════════════════════════════\n");

    // ─── Market data source setup ───────────────────────────────────
    let static_data = StaticMarketData::new(100.0, 0.05, 0.02, 0.20);
    let mut multi_data = MultiTickerMarketData::new(0.05);
    multi_data.add_ticker(
        "AAPL",
        TickerData { spot: 150.0, dividend_yield: 0.005, implied_vol: 0.25 },
    );
    multi_data.add_ticker(
        "GOOGL",
        TickerData { spot: 2800.0, dividend_yield: 0.0, implied_vol: 0.30 },
    );

    // Capture snapshot from static source
    let source: &dyn MarketDataSource = &static_data;
    let snap = MarketSnapshot::from_source(source, "ANY", 100.0, 0.5);
    let params = snap
        .to_params(OptionKind::Call, 100.0, 0.5)
        .expect("invalid params");

    println!(
        "Parameters: S={:.2} K={:.2} r={:.4} q={:.4} σ={:.4} T={:.4}\n",
        params.spot, params.strike, params.risk_free_rate,
        params.dividend_yield, params.volatility, params.time_to_expiry
    );

    // ─── Three methods of Greeks computation ────────────────────────
    println!("── Analytical Greeks (Call) ──────────────────────────");
    let analytical = bs_greeks(&params);
    print_greeks("Analytical", &analytical);

    println!("\n── Numerical Greeks (Call, Central FD) ──────────────");
    let numerical = numerical_greeks(&params, &FDConfig::default());
    print_greeks("Numerical", &numerical);

    println!("\n── Autodiff Greeks (Call, Reverse-mode AD) ──────────");
    let ad = autodiff_greeks(&params);
    print_greeks("Autodiff", &ad);

    // ─── Cross-validation ───────────────────────────────────────────
    println!("\n── Analytical vs Numerical Difference ───────────────");
    println!("  Price: {:>12.2e}", (analytical.price - numerical.price).abs());
    println!("  Delta: {:>12.2e}", (analytical.delta - numerical.delta).abs());
    println!("  Gamma: {:>12.2e}", (analytical.gamma - numerical.gamma).abs());
    println!("  Theta: {:>12.2e}", (analytical.theta - numerical.theta).abs());
    println!("  Vega:  {:>12.2e}", (analytical.vega - numerical.vega).abs());
    println!("  Rho:   {:>12.2e}", (analytical.rho - numerical.rho).abs());

    println!("\n── Analytical vs Autodiff Difference ────────────────");
    println!("  Price: {:>12.2e}", (analytical.price - ad.price).abs());
    println!("  Delta: {:>12.2e}", (analytical.delta - ad.delta).abs());
    println!("  Gamma: {:>12.2e}", (analytical.gamma - ad.gamma).abs());
    println!("  Theta: {:>12.2e}", (analytical.theta - ad.theta).abs());
    println!("  Vega:  {:>12.2e}", (analytical.vega - ad.vega).abs());
    println!("  Rho:   {:>12.2e}", (analytical.rho - ad.rho).abs());

    // ─── Put-Call parity ────────────────────────────────────────────
    let put_params = OptionParams::new(
        OptionKind::Put,
        params.spot, params.strike, params.risk_free_rate,
        params.dividend_yield, params.volatility, params.time_to_expiry,
    ).unwrap();
    let put_g = bs_greeks(&put_params);

    let s = params.spot;
    let k = params.strike;
    let r = params.risk_free_rate;
    let q = params.dividend_yield;
    let t = params.time_to_expiry;
    let parity_lhs = analytical.price - put_g.price;
    let parity_rhs = s * (-q * t).exp() - k * (-r * t).exp();

    println!("\n── Put-Call Parity Verification ──────────────────────");
    println!("  C - P              = {:>12.6}", parity_lhs);
    println!("  S*e^(-qT)-K*e^(-rT) = {:>12.6}", parity_rhs);
    println!("  Difference         = {:>12.2e}", (parity_lhs - parity_rhs).abs());

    // ─── Switch to multi-ticker source ──────────────────────────────
    println!("\n── Multi-ticker Source (AAPL) ────────────────────────");
    let source: &dyn MarketDataSource = &multi_data;
    let aapl_snap = MarketSnapshot::from_source(source, "AAPL", 155.0, 0.25);
    let aapl_params = aapl_snap.to_params(OptionKind::Call, 155.0, 0.25).unwrap();
    println!(
        "  S={:.2} K={:.2} r={:.4} q={:.4} σ={:.4} T={:.4}",
        aapl_params.spot, aapl_params.strike, aapl_params.risk_free_rate,
        aapl_params.dividend_yield, aapl_params.volatility, aapl_params.time_to_expiry
    );
    let aapl_greeks = bs_greeks(&aapl_params);
    print_greeks("AAPL Call", &aapl_greeks);

    // ─── Performance benchmark ──────────────────────────────────────
    println!("\n── Performance (single-threaded) ─────────────────────");
    let n = 1_000_000;

    let t0 = std::time::Instant::now();
    let mut sum = 0.0f64;
    for i in 0..n {
        let p = OptionParams::new(
            OptionKind::Call, 100.0, 100.0 + 0.01 * ((i % 100) as f64 - 50.0),
            0.05, 0.02, 0.20, 0.5,
        ).unwrap();
        sum += bs_price(&p);
    }
    let elapsed = t0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("  {} prices in {:.1} ms ({:.0} prices/sec)", n, ms, n as f64 / elapsed.as_secs_f64());
    println!("  (checksum: {:.6})", sum / n as f64);

    let t0 = std::time::Instant::now();
    let mut sum2 = 0.0f64;
    for i in 0..n {
        let p = OptionParams::new(
            OptionKind::Call, 100.0, 100.0 + 0.01 * ((i % 100) as f64 - 50.0),
            0.05, 0.02, 0.20, 0.5,
        ).unwrap();
        sum2 += bs_greeks(&p).delta;
    }
    let elapsed = t0.elapsed();
    let ms = elapsed.as_secs_f64() * 1000.0;
    println!("  {} full Greeks in {:.1} ms ({:.0} Greeks/sec)", n, ms, n as f64 / elapsed.as_secs_f64());
    // Prevent optimization from removing the loop
    std::hint::black_box(sum2);
}
