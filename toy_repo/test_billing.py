from billing import invoice_total


def test_exact_rate():
    # 100 * 0.18 = 18 exactly, so the total is 118.
    assert invoice_total(100, 0.18) == 118


def test_rounds_half_away():
    # 10 * 0.18 = 1.8, nearest rupee is 2, total is 12.
    assert invoice_total(10, 0.18) == 12
