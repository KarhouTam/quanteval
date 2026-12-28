"""Typed exception hierarchy for QuantEval v2.0."""


class QuantEvalError(Exception):
    """Base exception for all QuantEval errors."""


class DataError(QuantEvalError):
    """Raised when loading, validating, or resampling market data fails."""


class DSLError(QuantEvalError):
    """Raised when parsing, validating, or evaluating a DSL specification fails."""


class CompilationError(QuantEvalError):
    """Raised when compiling a DSL specification to Pine Script v6 or PyneCore fails."""


class ExecutionError(QuantEvalError):
    """Raised when backtest execution fails."""


class ParityError(QuantEvalError):
    """Raised when parity verification between engines or TradingView exports fails."""


class OptionPricingError(QuantEvalError):
    """Raised when synthetic option pricing or overlay simulation fails."""


class GateError(QuantEvalError):
    """Raised when promotion gate evaluation or ledger persistence fails."""
