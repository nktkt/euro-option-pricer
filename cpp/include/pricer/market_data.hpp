#pragma once

#include "types.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pricer {

// ─── Market data source interface ───────────────────────────────────────────

class MarketDataSource {
public:
    virtual ~MarketDataSource() = default;
    [[nodiscard]] virtual double spot(const std::string& ticker) const = 0;
    [[nodiscard]] virtual double risk_free_rate() const = 0;
    [[nodiscard]] virtual double dividend_yield(const std::string& ticker) const = 0;
    [[nodiscard]] virtual double implied_volatility(const std::string& ticker,
                                                     double strike, double T) const = 0;
};

// ─── Static market data (for testing and deterministic runs) ────────────────

class StaticMarketData final : public MarketDataSource {
public:
    StaticMarketData(double spot, double rate, double div_yield, double vol)
        : spot_(spot), rate_(rate), div_(div_yield), vol_(vol) {
        if (spot <= 0.0) throw std::invalid_argument("spot must be positive");
        if (vol <= 0.0) throw std::invalid_argument("volatility must be positive");
    }

    [[nodiscard]] double spot(const std::string& /*ticker*/) const override { return spot_; }
    [[nodiscard]] double risk_free_rate() const override { return rate_; }
    [[nodiscard]] double dividend_yield(const std::string& /*ticker*/) const override { return div_; }
    [[nodiscard]] double implied_volatility(const std::string& /*ticker*/,
                                             double /*strike*/, double /*T*/) const override { return vol_; }

private:
    double spot_;
    double rate_;
    double div_;
    double vol_;
};

// ─── Multi-ticker static market data ────────────────────────────────────────

struct TickerData {
    double spot;
    double dividend_yield;
    double implied_vol;
};

class MultiTickerMarketData final : public MarketDataSource {
public:
    explicit MultiTickerMarketData(double rate) : rate_(rate) {}

    void add_ticker(const std::string& ticker, TickerData data) {
        if (data.spot <= 0.0) throw std::invalid_argument("spot must be positive for " + ticker);
        if (data.implied_vol <= 0.0) throw std::invalid_argument("vol must be positive for " + ticker);
        tickers_[ticker] = data;
    }

    [[nodiscard]] double spot(const std::string& ticker) const override {
        return lookup(ticker).spot;
    }
    [[nodiscard]] double risk_free_rate() const override { return rate_; }
    [[nodiscard]] double dividend_yield(const std::string& ticker) const override {
        return lookup(ticker).dividend_yield;
    }
    [[nodiscard]] double implied_volatility(const std::string& ticker,
                                             double /*strike*/, double /*T*/) const override {
        return lookup(ticker).implied_vol;
    }

private:
    [[nodiscard]] const TickerData& lookup(const std::string& ticker) const {
        auto it = tickers_.find(ticker);
        if (it == tickers_.end())
            throw std::out_of_range("unknown ticker: " + ticker);
        return it->second;
    }

    double rate_;
    std::unordered_map<std::string, TickerData> tickers_;
};

// ─── Market snapshot (immutable, consistent point-in-time data) ─────────────

struct MarketSnapshot {
    double spot;
    double risk_free_rate;
    double dividend_yield;
    double volatility;

    /// Build OptionParams from snapshot + option specification
    [[nodiscard]] OptionParams to_params(OptionType type, double strike, double T) const {
        return OptionParams::validated(type, spot, strike, risk_free_rate, dividend_yield, volatility, T);
    }

    /// Capture a consistent snapshot from any MarketDataSource
    [[nodiscard]] static MarketSnapshot from_source(const MarketDataSource& src,
                                                     const std::string& ticker,
                                                     double strike, double T) {
        return MarketSnapshot{
            .spot = src.spot(ticker),
            .risk_free_rate = src.risk_free_rate(),
            .dividend_yield = src.dividend_yield(ticker),
            .volatility = src.implied_volatility(ticker, strike, T),
        };
    }
};

} // namespace pricer
