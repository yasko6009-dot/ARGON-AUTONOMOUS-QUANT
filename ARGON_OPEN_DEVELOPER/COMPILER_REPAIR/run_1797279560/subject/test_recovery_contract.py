from hypothesis import given, settings
from hypothesis import strategies as st
from recovery import recover_layout_fragment

names = st.from_regex(
    r"[a-zA-Z][0-9]{0,4}",
    fullmatch=True
)

@settings(max_examples=2000, deadline=None)
@given(names, names)
def test_preserve_valid_expressions(a, b):
    for op in ["+", "-", "*", "/", "=", "<=", ">="]:
        source = f"{a} {op} {b}"
        assert recover_layout_fragment(source) == []

@settings(max_examples=2000, deadline=None)
@given(names, names)
def test_tex_multiplication(a, b):
    for op in [r"\cdot", r"\cdotp"]:
        source = f"{a} {op} {b}"
        result = recover_layout_fragment(source)

        assert len(result) == 1
        assert result[0].replace(" ", "") == f"{a}*{b}"

@settings(max_examples=2000, deadline=None)
@given(names)
def test_incomplete_expressions(a):
    for source in [
        f"{a} + (",
        f"{a} *",
        f"{a} /",
        f"= {a}",
        f"{a} >=",
    ]:
        assert recover_layout_fragment(source) == []

@given(names)
def test_unknown_commands(a):
    assert recover_layout_fragment(
        a + r" \cdotunknown x"
    ) == []
