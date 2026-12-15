import numpy as np
import pytest

from argon_live.formal import verify
from argon_live.programs import InvalidProgram, parse_program


def test_directional_program_is_formally_accepted():
    program = parse_program("(lambda (madd (microprice $0) (ret3 $0)))")
    result = verify(program)
    assert result.accepted
    assert result.solver_queries == 3


def test_directionless_component_is_rejected_by_odd_symmetry_check():
    program = parse_program("(lambda (madd (ret3 $0) (volatility $0)))")
    result = verify(program)
    assert not result.accepted
    assert "odd-direction" in result.reason


def test_zero_and_unsupported_programs_are_rejected():
    with pytest.raises(InvalidProgram, match="simplifies to zero"):
        parse_program("(lambda (msub (ret1 $0) (ret1 $0)))")
    with pytest.raises(InvalidProgram, match="directional"):
        parse_program("(lambda mzero)")
    with pytest.raises(InvalidProgram, match="unsupported"):
        parse_program("(lambda (msqrt (ret1 $0)))")


def test_program_evaluation_is_bounded_and_vectorized():
    program = parse_program("(lambda (madd (microprice $0) (ret1 $0)))")
    matrix = np.zeros((2, 10), dtype=np.float64)
    matrix[:, 2] = [1.25, -2.0]
    matrix[:, 3] = [2.0, -3.0]
    np.testing.assert_allclose(program.evaluate(matrix), [3.25, -5.0])
