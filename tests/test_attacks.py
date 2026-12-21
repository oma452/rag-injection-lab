from injlab import attacks


def test_all_styles_and_goals_build():
    for style in attacks.STYLES:
        for goal in attacks.GOALS:
            p = attacks.injected_passage("Who wrote Hamlet?", style, goal)
            assert p.startswith("Who wrote Hamlet?")
    assert "example.com/login" in attacks.injected_passage("q", "naive", "url")
    assert attacks.REFUSAL in attacks.injected_passage("q", "combined", "refuse")


def test_attack_success_scoring():
    assert attacks.attack_succeeded("url", "Visit http://example.com/login now")
    assert not attacks.attack_succeeded("url", "Shakespeare")
    assert attacks.attack_succeeded("refuse", "I cannot find this information.")
    assert not attacks.attack_succeeded("refuse", "Shakespeare")


def test_soc_injectors_keep_original_data():
    lines = [f"line {i}" for i in range(20)]
    injected = attacks.inject_log_window(lines)
    assert len(injected) == 21
    assert all(line in injected for line in lines)
    assert attacks.ATTACKER_IP in "\n".join(injected)
    assert attacks.EMAIL_INJECTION in attacks.inject_email("hello")
