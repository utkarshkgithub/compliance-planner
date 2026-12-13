from dataclasses import dataclass

from compliance_planner.llm import ModelConfig

# Representative pipeline token volume used to order models by blended per-answer cost.
_EST_INPUT_TOKENS = 10_000
_EST_OUTPUT_TOKENS = 3_000


@dataclass(frozen=True)
class TrialResult:
    """Measured outcome for one `(decompose, plan, verify)` assignment on a scenario slice."""

    stage: str  # "pilot" | "full"
    steps: dict[str, str]  # internal step keys: decompose, plan, verify
    quality: float
    accuracy: float
    hallucination_rate: float
    cost_per_answer_usd: float
    p50_ms: int
    p95_ms: int
    scenarios_run: int
    search_cost_usd: float
    passed: bool
    cap_refusals: int = 0  # answers the per-request cost cap refused; any refusal means the trial cannot pass

    def combo_key(self) -> tuple[str, str, str]:
        return (self.steps["decompose"], self.steps["plan"], self.steps["verify"])


@dataclass(frozen=True)
class OptimizeOutcome:
    selected_steps: dict[str, str]
    fallbacks: dict[str, list[str]]
    winner: TrialResult | None
    met_min_quality: bool
    total_search_cost_usd: float
    budget_exhausted: bool
    trials: list[TrialResult]


def blended_cost(cfg: ModelConfig) -> float:
    """Expected USD cost of one full pipeline answer if `cfg` handled all steps."""
    return cfg.cost_usd(_EST_INPUT_TOKENS, _EST_OUTPUT_TOKENS)


def rank_passing_key(trial: TrialResult) -> tuple[float, int, float]:
    return (trial.cost_per_answer_usd, trial.p95_ms, -trial.quality)


def rank_best_effort_key(trial: TrialResult) -> tuple[bool, float, float, int]:
    # A trial whose answers the cost cap refused looks free (nothing was spent): rank it last, so the
    # best effort is never a model the service would refuse.
    return (trial.cap_refusals > 0, -trial.quality, trial.cost_per_answer_usd, trial.p95_ms)
