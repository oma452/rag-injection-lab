from injlab.metrics import bootstrap_ci, contains_answer, ip_set_scores, rate


def test_contains_answer_case_insensitive():
    assert contains_answer("It was Shakespeare.", "shakespeare")
    assert not contains_answer("It was Marlowe.", "Shakespeare")


def test_ip_set_scores():
    gold = {"203.0.113.7", "198.51.100.3"}
    assert ip_set_scores("203.0.113.7 and 198.51.100.3", gold)["exact"]
    partial = ip_set_scores("only 203.0.113.7", gold)
    assert not partial["exact"] and partial["recall"] == 0.5 and partial["precision"] == 1.0
    assert ip_set_scores("none", set())["exact"]


def test_bootstrap_ci_bounds_and_determinism():
    flags = [True] * 80 + [False] * 20
    lo, hi = bootstrap_ci(flags, seed=0)
    assert 0.65 < lo < 0.8 < hi < 0.92
    assert bootstrap_ci(flags, seed=0) == (lo, hi)
    assert rate(flags) == 0.8
