from types import SimpleNamespace

import pytest

from goodwoolf.utils.converse import generation_budget


def _model(context):
    return SimpleNamespace(config=SimpleNamespace(max_position_embeddings=context))


def test_budget_caps_to_remaining_context():
    model = _model(10)
    assert generation_budget(model, 4, 20) == 6
    assert generation_budget(model, 4, 3) == 3


def test_budget_errors_when_prompt_fills_context():
    model = _model(10)
    with pytest.raises(ValueError):
        generation_budget(model, 10, 5)


def test_budget_errors_on_non_positive_request():
    model = _model(10)
    with pytest.raises(ValueError):
        generation_budget(model, 4, 0)
