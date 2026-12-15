from finance import net_profit

def test_profit():
    assert net_profit(100, 10) == 90

def test_loss():
    assert net_profit(5, 10) == -5

def test_zero_cost():
    assert net_profit(100, 0) == 100

def test_negative():
    assert net_profit(-100, 10) == -110
