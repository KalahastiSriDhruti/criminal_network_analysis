import pytest

from crimenet.eval.keyplayers import recall_at_k


def test_recall_at_k_uses_the_available_result_budget() -> None:
    result = recall_at_k(["a", "x", "b", "y"], {"a", "b", "c", "d"}, k=3)
    assert result.hits == 2
    assert result.denominator == 3
    assert result.recall == pytest.approx(2 / 3)


def test_recall_at_k_rejects_empty_gold() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        recall_at_k(["a"], set())
