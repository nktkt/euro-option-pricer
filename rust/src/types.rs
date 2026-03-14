use thiserror::Error;

/// Option type: Call or Put
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionKind {
    Call,
    Put,
}

/// Validated option parameters for Black-Scholes-Merton pricing
#[derive(Debug, Clone, Copy)]
pub struct OptionParams {
    pub kind: OptionKind,
    pub spot: f64,            // S: underlying price
    pub strike: f64,          // K: strike price
    pub risk_free_rate: f64,  // r: continuously compounded risk-free rate
    pub dividend_yield: f64,  // q: continuous dividend yield
    pub volatility: f64,      // σ: annualized volatility
    pub time_to_expiry: f64,  // T: time to expiry in years
}

#[derive(Debug, Error)]
pub enum ValidationError {
    #[error("spot price must be positive, got {0}")]
    InvalidSpot(f64),
    #[error("strike price must be positive, got {0}")]
    InvalidStrike(f64),
    #[error("volatility must be positive, got {0}")]
    InvalidVolatility(f64),
    #[error("time to expiry must be positive, got {0}")]
    InvalidTimeToExpiry(f64),
    #[error("parameter must be finite: {0}")]
    NotFinite(&'static str),
}

impl OptionParams {
    /// Create validated option parameters.
    /// Returns Err if any parameter is invalid.
    pub fn new(
        kind: OptionKind,
        spot: f64,
        strike: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        volatility: f64,
        time_to_expiry: f64,
    ) -> Result<Self, ValidationError> {
        if !spot.is_finite() {
            return Err(ValidationError::NotFinite("spot"));
        }
        if !strike.is_finite() {
            return Err(ValidationError::NotFinite("strike"));
        }
        if !risk_free_rate.is_finite() {
            return Err(ValidationError::NotFinite("risk_free_rate"));
        }
        if !dividend_yield.is_finite() {
            return Err(ValidationError::NotFinite("dividend_yield"));
        }
        if !volatility.is_finite() {
            return Err(ValidationError::NotFinite("volatility"));
        }
        if !time_to_expiry.is_finite() {
            return Err(ValidationError::NotFinite("time_to_expiry"));
        }
        if spot <= 0.0 {
            return Err(ValidationError::InvalidSpot(spot));
        }
        if strike <= 0.0 {
            return Err(ValidationError::InvalidStrike(strike));
        }
        if volatility <= 0.0 {
            return Err(ValidationError::InvalidVolatility(volatility));
        }
        if time_to_expiry <= 0.0 {
            return Err(ValidationError::InvalidTimeToExpiry(time_to_expiry));
        }
        Ok(Self {
            kind,
            spot,
            strike,
            risk_free_rate,
            dividend_yield,
            volatility,
            time_to_expiry,
        })
    }
}

/// All Greeks computed from a single pricing call
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
pub struct GreeksResult {
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub theta: f64,
    pub vega: f64,
    pub rho: f64,
    pub dividend_rho: f64,
    pub vanna: f64,
    pub vomma: f64,
    pub charm: f64,
}
