import re
from recovery import recover_layout_fragment

def norm(s):
    return re.sub(r"\s+", "", s)

def preserve(source):
    for candidate in recover_layout_fragment(source):
        assert norm(candidate) == norm(source), (
            source, candidate
        )

def test_equality():
    preserve("x = y + 1")

def test_less_equal():
    preserve("x <= y")

def test_greater_equal():
    preserve("x >= y")

def test_missing_left_operand():
    preserve("= x + 1")

def test_incomplete_expression():
    preserve("x + (")

def test_incomplete_product():
    preserve("x *")

def test_valid_expression_retained():
    assert any(
        norm(c) == "x+y"
        for c in recover_layout_fragment("x + y")
    )

def test_valid_equation_retained():
    assert any(
        norm(c) == "x=y+1"
        for c in recover_layout_fragment("x = y + 1")
    )
