from src.pipelines.train import should_promote


def test_first_model_is_promoted_if_it_clears_the_floor():
    assert should_promote(0.90, None) is True


def test_model_below_floor_is_never_promoted():
    assert should_promote(0.70, None) is False
    assert should_promote(0.79, 0.10) is False


def test_better_challenger_is_promoted():
    assert should_promote(0.95, 0.80) is True


def test_worse_challenger_is_rejected():
    assert should_promote(0.90, 0.95) is False


def test_tolerance_allows_marginally_worse_challenger():
    assert should_promote(0.94, 0.95, tolerance=0.02) is True
