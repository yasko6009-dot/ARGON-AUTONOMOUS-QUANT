"""Bounded symbolic feature-program synthesis for ARGON's ridge model."""

import copy
import hashlib
import json

import numpy as np


UNARY_OPERATORS = ("abs", "signed_log", "tanh")
BINARY_OPERATORS = ("add", "sub", "mul", "div")
LEARNING_RULES = ("ridge", "correlation_adaptive_ridge")
MAX_PROGRAM_DEPTH = 3
MAX_PROGRAM_TERMS = 4
MAX_PROGRAM_SIZE = 31


def program_depth(program):
    operator = program[0]
    if operator == "x":
        return 0
    children = program[1:]
    return 1 + max(program_depth(child) for child in children)


def program_size(program):
    return 1 + sum(
        program_size(child)
        for child in program[1:]
        if isinstance(child, list)
    )


def evaluate_program(program, features, depth=0):
    if depth > MAX_PROGRAM_DEPTH:
        raise ValueError("Expression exceeds the permitted depth")
    if not isinstance(program, list) or not program:
        raise ValueError("Malformed mathematical program")

    operator = program[0]
    if operator == "x":
        if len(program) != 2:
            raise ValueError("Malformed feature terminal")
        index = int(program[1])
        if index < 0 or index >= features.shape[1]:
            raise ValueError("Feature terminal is out of range")
        return np.nan_to_num(
            np.clip(features[:, index], -10., 10.),
            nan=0.,
            posinf=10.,
            neginf=-10.,
        )

    if operator in UNARY_OPERATORS and len(program) == 2:
        value = evaluate_program(program[1], features, depth + 1)
        if operator == "abs":
            result = np.abs(value)
        elif operator == "signed_log":
            result = np.sign(value) * np.log1p(np.abs(value))
        else:
            result = np.tanh(value)
    elif operator in BINARY_OPERATORS and len(program) == 3:
        left = evaluate_program(program[1], features, depth + 1)
        right = evaluate_program(program[2], features, depth + 1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if operator == "add":
                result = left + right
            elif operator == "sub":
                result = left - right
            elif operator == "mul":
                result = left * right
            else:
                denominator = np.where(
                    np.abs(right) < 1e-6,
                    np.where(right < 0., -1e-6, 1e-6),
                    right,
                )
                result = left / denominator
    else:
        raise ValueError(f"Unsupported mathematical operator: {operator}")

    return np.nan_to_num(
        np.clip(result, -10., 10.),
        nan=0.,
        posinf=10.,
        neginf=-10.,
    )


def random_program(rng, dimension, depth=0):
    if dimension < 1:
        raise ValueError("At least one input feature is required")
    if depth >= MAX_PROGRAM_DEPTH or rng.random() < .32:
        return ["x", int(rng.integers(dimension))]
    if rng.random() < .35:
        return [
            str(rng.choice(UNARY_OPERATORS)),
            random_program(rng, dimension, depth + 1),
        ]
    return [
        str(rng.choice(BINARY_OPERATORS)),
        random_program(rng, dimension, depth + 1),
        random_program(rng, dimension, depth + 1),
    ]


def _replace_subtree(program, rng, dimension, depth=0):
    if depth >= MAX_PROGRAM_DEPTH or rng.random() < .3:
        return random_program(rng, dimension)
    operator = program[0]
    if operator == "x":
        return ["x", int(rng.integers(dimension))]
    if operator in UNARY_OPERATORS:
        return [operator, _replace_subtree(
            program[1], rng, dimension, depth + 1
        )]
    if operator in BINARY_OPERATORS:
        child = int(rng.integers(1, 3))
        result = list(program)
        result[child] = _replace_subtree(
            program[child], rng, dimension, depth + 1
        )
        if rng.random() < .2:
            result[0] = str(rng.choice(BINARY_OPERATORS))
        return result
    return random_program(rng, dimension)


def mutate_program(program, rng, dimension):
    candidate = _replace_subtree(program, rng, dimension)
    if (
        program_depth(candidate) > MAX_PROGRAM_DEPTH
        or program_size(candidate) > MAX_PROGRAM_SIZE
    ):
        return random_program(rng, dimension)
    return candidate


def _subtree_paths(program, path=()):
    paths = [path]
    for index, child in enumerate(program[1:], start=1):
        if isinstance(child, list):
            paths.extend(_subtree_paths(child, path + (index,)))
    return paths


def _subtree_at(program, path):
    node = program
    for index in path:
        node = node[index]
    return node


def _replace_at(program, path, replacement):
    if not path:
        return copy.deepcopy(replacement)
    result = copy.deepcopy(program)
    node = result
    for index in path[:-1]:
        node = node[index]
    node[path[-1]] = copy.deepcopy(replacement)
    return result


def crossover_program(left, right, rng, dimension):
    left_paths = _subtree_paths(left)
    left_path = left_paths[int(rng.integers(len(left_paths)))]
    right_paths = _subtree_paths(right)
    right_path = right_paths[int(rng.integers(len(right_paths)))]
    candidate = _replace_at(
        left, left_path, _subtree_at(right, right_path)
    )
    if (
        program_depth(candidate) > MAX_PROGRAM_DEPTH
        or program_size(candidate) > MAX_PROGRAM_SIZE
    ):
        return mutate_program(left, rng, dimension)
    return candidate


def program_key(program):
    return json.dumps(
        _canonical_program(program),
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _canonical_program(program):
    if not isinstance(program, list) or not program:
        raise ValueError("Malformed mathematical program")
    operator = program[0]
    if operator == "x":
        return ["x", int(program[1])]
    if operator in UNARY_OPERATORS:
        return [operator, _canonical_program(program[1])]
    if operator in BINARY_OPERATORS:
        children = [
            _canonical_program(program[1]),
            _canonical_program(program[2]),
        ]
        if operator in ("add", "mul"):
            children.sort(
                key=lambda child: json.dumps(
                    child, separators=(",", ":"), ensure_ascii=True
                )
            )
        return [operator, *children]
    raise ValueError(f"Unsupported mathematical operator: {operator}")


def semantic_program_key(program, features):
    """Fingerprint a formula's training-only linear-model behavior."""
    values = np.asarray(evaluate_program(program, features), dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Program output must be a finite vector")

    centered = values - values.mean()
    scale = float(centered.std())
    if scale > 1e-10:
        standardized = centered / scale
        nonzero = np.flatnonzero(np.abs(standardized) > 1e-10)
        if nonzero.size and standardized[nonzero[0]] < 0:
            standardized = -standardized
    else:
        standardized = np.zeros_like(values)

    quantized = np.rint(
        np.clip(standardized, -8., 8.) * 100.
    ).astype("<i2")
    return hashlib.sha256(quantized.tobytes()).hexdigest()


def semantic_program_set_key(programs, features):
    return tuple(sorted(
        semantic_program_key(program, features)
        for program in programs
    ))


def initial_program_set(rng, dimension, count=MAX_PROGRAM_TERMS):
    if count < 1 or count > MAX_PROGRAM_TERMS:
        raise ValueError("Program term count exceeds the search budget")
    return [random_program(rng, dimension) for _ in range(count)]


def evolve_program_sets(
    parents, rng, dimension, population=8, stagnation=0
):
    """Create bounded expression sets with stagnation-aware exploration."""
    if population < 1:
        raise ValueError("Population must be positive")
    stagnation = min(6, max(0, int(stagnation)))
    parent_probability = max(.1, .55 - .07 * stagnation)
    mutation_count = 1 + stagnation // 3
    results = []
    seen = set()
    attempts = 0
    while len(results) < population and attempts < population * 8:
        attempts += 1
        if parents and rng.random() < parent_probability:
            parent = parents[int(rng.integers(len(parents)))]
            programs = list(parent.get("programs", []))
            if not programs:
                programs = initial_program_set(rng, dimension)
            for _ in range(mutation_count):
                index = int(rng.integers(len(programs)))
                if len(parents) > 1 and rng.random() < .35:
                    other = parents[int(rng.integers(len(parents)))]
                    other_programs = list(other.get("programs", []))
                    if other_programs:
                        partner = other_programs[
                            int(rng.integers(len(other_programs)))
                        ]
                        programs[index] = crossover_program(
                            programs[index], partner, rng, dimension
                        )
                    else:
                        programs[index] = mutate_program(
                            programs[index], rng, dimension
                        )
                else:
                    programs[index] = mutate_program(
                        programs[index], rng, dimension
                    )
        else:
            programs = initial_program_set(rng, dimension)
        key = "|".join(program_key(program) for program in programs)
        if key not in seen:
            seen.add(key)
            results.append(programs)
    return results

