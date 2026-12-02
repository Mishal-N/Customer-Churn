"""
Tests for recommendations engine.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.recommendations import get_recommendations


def test_high_risk_recommendations():
    result = get_recommendations(0.80)
    assert result["risk_category"] == "High Risk"
    assert len(result["primary_recommendations"]) > 0


def test_medium_risk_recommendations():
    result = get_recommendations(0.45)
    assert result["risk_category"] == "Medium Risk"
    assert len(result["primary_recommendations"]) > 0


def test_low_risk_recommendations():
    result = get_recommendations(0.15)
    assert result["risk_category"] == "Low Risk"
    assert len(result["primary_recommendations"]) > 0


def test_conditional_recommendations_month_to_month():
    input_dict = {"Contract": "Month-to-month", "TechSupport": "No"}
    result = get_recommendations(0.70, input_dict=input_dict)
    combined = " ".join(result["conditional_recommendations"])
    assert "month-to-month" in combined.lower() or "contract" in combined.lower()


def test_lr_disclaimer():
    result = get_recommendations(0.65, model_name="Linear Regression")
    assert "Linear Regression" in result["disclaimer"]


def test_disclaimer_always_present():
    for score in [0.1, 0.45, 0.85]:
        result = get_recommendations(score)
        assert "disclaimer" in result
        assert len(result["disclaimer"]) > 0
