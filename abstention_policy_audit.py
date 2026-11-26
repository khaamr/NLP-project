"""
    Research-prototype development diagnostics for abstention operating points.
"""

import numpy as np

from abstention_core import checked_vectors


def policy_frontier(correct, confidence, eligible):
    """
        Count only valid definitive answers while retaining complete score ties.
    """
    correct, confidence, eligible = checked_vectors(correct, confidence, eligible)
    if np.any(correct[~eligible]):
        raise ValueError('ineligible responses cannot be correct definitive answers')
    points = []
    for threshold in sorted(set(confidence), reverse=True):
        accepted = (confidence >= threshold) & eligible
        answered = int(accepted.sum())
        errors = int((1 - correct[accepted]).sum())
        points.append({'threshold': float(threshold), 'answered': answered,
                       'errors': errors, 'coverage': answered / len(correct),
                       'risk': errors / answered if answered else None})
    return points


def risk_budget_sweep(points, budgets, minimum_answered=5):
    """
        Report maximal observed development coverage without selecting a new rule.
    """
    if isinstance(minimum_answered, bool) or not isinstance(minimum_answered, int) or minimum_answered < 1:
        raise ValueError('minimum answered must be a positive integer')
    if not budgets or any(not np.isfinite(budget) or not 0 <= budget <= 1 for budget in budgets):
        raise ValueError('risk budgets must be finite and between zero and one')
    result = []
    for budget in budgets:
        feasible = [point for point in points if point['answered'] >= minimum_answered
                    and point['risk'] is not None and point['risk'] <= budget]
        selected = max(feasible, key=lambda point: (point['answered'], -point['threshold'])) if feasible else None
        result.append({'risk_budget': budget, 'feasible': selected is not None,
                       'selected': selected})
    return result
