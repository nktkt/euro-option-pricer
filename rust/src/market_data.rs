use crate::types::{OptionKind, OptionParams, ValidationError};
use std::collections::HashMap;

/// Trait for market data sources.
/// Implementations can fetch from static data, files, REST APIs, etc.
pub trait MarketDataSource {
    fn spot(&self, ticker: &str) -> f64;
    fn risk_free_rate(&self) -> f64;
    fn dividend_yield(&self, ticker: &str) -> f64;
    fn implied_volatility(&self, ticker: &str, strike: f64, expiry: f64) -> f64;
}

/// Static market data for testing and deterministic runs.
#[derive(Debug, Clone)]
pub struct StaticMarketData {
    spot: f64,
    rate: f64,
    dividend: f64,
    volatility: f64,
}

impl StaticMarketData {
    pub fn new(spot: f64, rate: f64, dividend: f64, volatility: f64) -> Self {
        assert!(spot > 0.0, "spot must be positive");
        assert!(volatility > 0.0, "volatility must be positive");
        Self {
            spot,
            rate,
            dividend,
            volatility,
        }
    }
}

impl MarketDataSource for StaticMarketData {
    fn spot(&self, _ticker: &str) -> f64 {
        self.spot
    }
    fn risk_free_rate(&self) -> f64 {
        self.rate
    }
    fn dividend_yield(&self, _ticker: &str) -> f64 {
        self.dividend
    }
    fn implied_volatility(&self, _ticker: &str, _strike: f64, _expiry: f64) -> f64 {
        self.volatility
    }
}

/// Per-ticker market data
#[derive(Debug, Clone)]
pub struct TickerData {
    pub spot: f64,
    pub dividend_yield: f64,
    pub implied_vol: f64,
}

/// Multi-ticker market data source.
#[derive(Debug, Clone)]
pub struct MultiTickerMarketData {
    rate: f64,
    tickers: HashMap<String, TickerData>,
}

impl MultiTickerMarketData {
    pub fn new(rate: f64) -> Self {
        Self {
            rate,
            tickers: HashMap::new(),
        }
    }

    pub fn add_ticker(&mut self, ticker: &str, data: TickerData) {
        assert!(data.spot > 0.0, "spot must be positive for {ticker}");
        assert!(
            data.implied_vol > 0.0,
            "vol must be positive for {ticker}"
        );
        self.tickers.insert(ticker.to_string(), data);
    }

    fn lookup(&self, ticker: &str) -> &TickerData {
        self.tickers
            .get(ticker)
            .unwrap_or_else(|| panic!("unknown ticker: {ticker}"))
    }
}

impl MarketDataSource for MultiTickerMarketData {
    fn spot(&self, ticker: &str) -> f64 {
        self.lookup(ticker).spot
    }
    fn risk_free_rate(&self) -> f64 {
        self.rate
    }
    fn dividend_yield(&self, ticker: &str) -> f64 {
        self.lookup(ticker).dividend_yield
    }
    fn implied_volatility(&self, ticker: &str, _strike: f64, _expiry: f64) -> f64 {
        self.lookup(ticker).implied_vol
    }
}

/// Immutable, consistent point-in-time market snapshot.
/// Built from any MarketDataSource to ensure consistency.
#[derive(Debug, Clone, Copy)]
pub struct MarketSnapshot {
    pub spot: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
}

impl MarketSnapshot {
    /// Capture a consistent snapshot from any data source.
    pub fn from_source(
        source: &dyn MarketDataSource,
        ticker: &str,
        strike: f64,
        expiry: f64,
    ) -> Self {
        Self {
            spot: source.spot(ticker),
            risk_free_rate: source.risk_free_rate(),
            dividend_yield: source.dividend_yield(ticker),
            volatility: source.implied_volatility(ticker, strike, expiry),
        }
    }

    /// Build validated OptionParams from this snapshot.
    pub fn to_params(
        &self,
        kind: OptionKind,
        strike: f64,
        time_to_expiry: f64,
    ) -> Result<OptionParams, ValidationError> {
        OptionParams::new(
            kind,
            self.spot,
            strike,
            self.risk_free_rate,
            self.dividend_yield,
            self.volatility,
            time_to_expiry,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_static_data() {
        let data = StaticMarketData::new(100.0, 0.05, 0.02, 0.20);
        assert_eq!(data.spot("ANY"), 100.0);
        assert_eq!(data.risk_free_rate(), 0.05);
        assert_eq!(data.dividend_yield("ANY"), 0.02);
        assert_eq!(data.implied_volatility("ANY", 100.0, 1.0), 0.20);
    }

    #[test]
    #[should_panic(expected = "spot must be positive")]
    fn test_static_data_rejects_negative_spot() {
        StaticMarketData::new(-1.0, 0.05, 0.0, 0.20);
    }

    #[test]
    fn test_multi_ticker() {
        let mut data = MultiTickerMarketData::new(0.05);
        data.add_ticker("AAPL", TickerData { spot: 150.0, dividend_yield: 0.005, implied_vol: 0.25 });
        data.add_ticker("GOOGL", TickerData { spot: 2800.0, dividend_yield: 0.0, implied_vol: 0.30 });

        assert_eq!(data.spot("AAPL"), 150.0);
        assert_eq!(data.spot("GOOGL"), 2800.0);
    }

    #[test]
    #[should_panic(expected = "unknown ticker")]
    fn test_multi_ticker_unknown() {
        let data = MultiTickerMarketData::new(0.05);
        data.spot("UNKNOWN");
    }

    #[test]
    fn test_snapshot_from_source() {
        let data = StaticMarketData::new(42.0, 0.10, 0.0, 0.20);
        let snap = MarketSnapshot::from_source(&data, "TEST", 40.0, 0.5);
        assert_eq!(snap.spot, 42.0);
        assert_eq!(snap.risk_free_rate, 0.10);
    }

    #[test]
    fn test_snapshot_to_params() {
        let snap = MarketSnapshot {
            spot: 100.0,
            risk_free_rate: 0.05,
            dividend_yield: 0.02,
            volatility: 0.25,
        };
        let params = snap.to_params(OptionKind::Call, 105.0, 0.5).unwrap();
        assert_eq!(params.spot, 100.0);
        assert_eq!(params.strike, 105.0);
    }

    #[test]
    fn test_market_data_switch() {
        let static_data = StaticMarketData::new(100.0, 0.05, 0.0, 0.20);
        let mut live_data = MultiTickerMarketData::new(0.04);
        live_data.add_ticker("SPY", TickerData { spot: 450.0, dividend_yield: 0.015, implied_vol: 0.18 });

        let source: &dyn MarketDataSource = &static_data;
        let snap1 = MarketSnapshot::from_source(source, "SPY", 100.0, 1.0);
        assert_eq!(snap1.spot, 100.0);

        let source: &dyn MarketDataSource = &live_data;
        let snap2 = MarketSnapshot::from_source(source, "SPY", 450.0, 1.0);
        assert_eq!(snap2.spot, 450.0);
    }
}
