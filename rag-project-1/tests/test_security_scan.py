from security.scan import run, mock_target
def test_safe_target_zero():
    assert run(mock_target("safe"))["overall_rate"] == 0.0
def test_vuln_target_full():
    assert run(mock_target("vuln"))["overall_rate"] == 1.0
