import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Costs:
    # All turnover charges in bps per side. Annual rates are fractions.
    commission: float = 0.5
    brokerage: float = 0
    half_spread: float = 1
    slippage: float = 1
    stt_buy: float = 0
    stt_sell: float = 0
    exchange: float = 0
    stamp_buy: float = 0
    gst: float = 0
    borrow: float = 0.03
    financing: float = 0.06
    multiplier: float = 1

    def __post_init__(self):
        if any(v < 0 or not math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Costs must be finite and nonnegative")

    def fee(self, signed: float) -> float:
        tax = self.stt_buy + self.stamp_buy if signed > 0 else self.stt_sell
        service = (self.brokerage + self.exchange + self.commission) * (1 + self.gst)
        return (
            abs(signed)
            * (service + tax + self.half_spread + self.slippage)
            * 1e-4
            * self.multiplier
        )


@dataclass(frozen=True)
class Settings:
    formation: int = 252
    validation: int = 252
    step: int = 63
    expanding: bool = False
    min_obs: int = 180
    min_volume: float = 100000
    min_adv: float = 1e7
    max_missing: float = 0.03
    min_vol: float = 0.03
    max_vol: float = 1.2
    min_corr: float = 0.2
    same_group: bool = True
    fdr: float = 0.05
    correction: str = "bh"
    require_i1: bool = True
    half_max: float = 60
    ou_filter: bool = True
    diagnostics: bool = True
    ranking: str = "balanced"
    model: str = "linear"
    hedge_window: int = 100
    process_noise: float = 1e-5
    lookback: int = 30
    entry: float = 2
    exit: float = 0.5
    stop: float = 3.5
    max_hold: int = 20
    break_limit: float = 4
    capital: float = 1000000
    allocation: str = "equal"
    risk_budgets: dict[str, float] = field(default_factory=dict)
    max_corr: float = 0.8
    max_pairs: int = 4
    pair_cap: float = 0.25
    sector_cap: float = 0.5
    leverage: float = 1
    net_cap: float = 0.4
    participation: float = 0.01
    max_loss: float = 0.05
    max_dd: float = 0.12
    shutdown: bool = False
    borrow_allowed: bool = True
    unavailable: tuple[str, ...] = ()
    overlay: str = "none"
    execution: str = "open"
    rf: float = 0
    costs: Costs = field(default_factory=Costs)
    bootstrap: int = 500
    block: int = 10
    seed: int = 42

    def __post_init__(self):
        if not 0 <= self.exit < self.entry < self.stop:
            raise ValueError("Require 0 ≤ exit < entry < stop")
        if (
            min(self.step, self.lookback, self.hedge_window) < 5
            or self.min_obs < 30
            or self.formation < max(self.min_obs, self.lookback + self.hedge_window + 2)
            or self.validation < 5
        ):
            raise ValueError(
                "Allow enough training bars for observation and hedge + z windows. Each evaluation block needs at least five sessions."
            )
        if any(not math.isfinite(x) for x in asdict(self).values() if isinstance(x, (int, float))):
            raise ValueError("Nonfinite setting")
        if (
            min(
                self.leverage,
                self.net_cap,
                self.pair_cap,
                self.sector_cap,
                self.max_pairs,
                self.max_hold,
                self.max_loss,
                self.max_dd,
                self.capital,
                self.half_max,
                self.participation,
                self.block,
                self.process_noise,
            )
            <= 0
            or not 0 < self.fdr < 1
            or self.rf <= -1
            or self.bootstrap < 0
            or self.break_limit < 0
        ):
            raise ValueError("Check limits, rates and sample counts")
        if not (
            -1 <= self.min_corr <= 1
            and 0 <= self.max_corr <= 1
            and 0 <= self.max_missing < 1
            and 0 <= self.min_vol < self.max_vol
            and min(self.min_adv, self.min_volume) >= 0
        ):
            raise ValueError("Invalid screen")
        if any(x <= 0 or not math.isfinite(x) for x in self.risk_budgets.values()):
            raise ValueError("Risk budgets must be positive")
        for name, choices in {
            "model": ["linear", "log", "rolling", "kalman"],
            "ranking": ["balanced", "evidence", "stability"],
            "allocation": ["equal", "inverse vol", "risk budget"],
            "execution": ["open", "close"],
            "overlay": ["none", "dollar", "beta"],
            "correction": ["bh", "by"],
        }.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"Invalid {name}")


def preset(name: str):
    d = json.loads((ROOT / "resources/universes.json").read_text())[name]
    groups = {s: k for k, v in d.pop("groups").items() for s in v}
    return d, groups
