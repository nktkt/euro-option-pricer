use criterion::{black_box, criterion_group, criterion_main, Criterion};
use euro_pricer::analytical::{bs_greeks, bs_price};
use euro_pricer::autodiff::autodiff_greeks;
use euro_pricer::numerical::{numerical_greeks, FDConfig};
use euro_pricer::types::*;

fn bench_bs_price(c: &mut Criterion) {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    c.bench_function("bs_price", |b| {
        b.iter(|| bs_price(black_box(&p)))
    });
}

fn bench_bs_greeks(c: &mut Criterion) {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    c.bench_function("bs_greeks", |b| {
        b.iter(|| bs_greeks(black_box(&p)))
    });
}

fn bench_numerical_greeks(c: &mut Criterion) {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    let cfg = FDConfig::default();
    c.bench_function("numerical_greeks", |b| {
        b.iter(|| numerical_greeks(black_box(&p), &cfg))
    });
}

fn bench_autodiff_greeks(c: &mut Criterion) {
    let p = OptionParams::new(OptionKind::Call, 100.0, 100.0, 0.05, 0.02, 0.25, 1.0).unwrap();
    c.bench_function("autodiff_greeks", |b| {
        b.iter(|| autodiff_greeks(black_box(&p)))
    });
}

fn bench_batch_pricing(c: &mut Criterion) {
    let params: Vec<OptionParams> = (0..10_000)
        .map(|i| {
            OptionParams::new(
                OptionKind::Call,
                100.0,
                80.0 + 40.0 * i as f64 / 10_000.0,
                0.05,
                0.02,
                0.20,
                0.5,
            )
            .unwrap()
        })
        .collect();

    c.bench_function("batch_10k_price", |b| {
        b.iter(|| {
            let sum: f64 = params.iter().map(|p| bs_price(black_box(p))).sum();
            black_box(sum)
        })
    });

    c.bench_function("batch_10k_greeks", |b| {
        b.iter(|| {
            let sum: f64 = params.iter().map(|p| bs_greeks(black_box(p)).delta).sum();
            black_box(sum)
        })
    });
}

criterion_group!(
    benches,
    bench_bs_price,
    bench_bs_greeks,
    bench_numerical_greeks,
    bench_autodiff_greeks,
    bench_batch_pricing
);
criterion_main!(benches);
