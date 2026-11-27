"""Policy-driven loan underwriting decision engine."""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas.loan import LoanApplicationRequest


@dataclass(frozen=True, slots=True)
class UnderwritingDecision:
    """Computed underwriting decision for a single loan application."""

    decision: str
    decision_tier: str
    approval_probability: float
    threshold_used: float
    loan_to_income: float


class UnderwritingService:
    """Applies configurable probability thresholds to classify applications."""

    def __init__(
        self,
        approval_threshold: float = 0.60,
        manual_review_low: float = 0.45,
    ) -> None:
        if manual_review_low > approval_threshold:
            raise ValueError(
                "manual_review_low must be <= approval_threshold"
            )
        self.approval_threshold = approval_threshold
        self.manual_review_low = manual_review_low

    def evaluate(
        self,
        application: LoanApplicationRequest,
        approval_probability: float,
    ) -> UnderwritingDecision:
        """Map raw approval probability to decision, tier, and loan-to-income."""
        if approval_probability >= self.approval_threshold:
            decision = "Approved"
            decision_tier = "Auto-Approved"
        elif approval_probability >= self.manual_review_low:
            decision = "Rejected"
            decision_tier = "Manual-Review"
        else:
            decision = "Rejected"
            decision_tier = "Auto-Rejected"

        loan_to_income = round(
            application.loan_amount / application.income_annum, 2
        )

        return UnderwritingDecision(
            decision=decision,
            decision_tier=decision_tier,
            approval_probability=round(float(approval_probability), 6),
            threshold_used=self.approval_threshold,
            loan_to_income=loan_to_income,
        )
