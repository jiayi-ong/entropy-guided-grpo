"""Belief entropy and expected information gain under deterministic answers.

Assumption (agreed design): every predicate is either true or false for a candidate, so
likelihoods are 0 or 1. Starting from a uniform prior, the belief stays uniform over the
candidates that are still consistent with every answer. Belief entropy therefore depends
only on the surviving count, and is the same for the named and anonymous variants.
"""

import math


def belief_entropy_bits(surviving_count: int) -> float:
    """Entropy of a uniform belief over the surviving candidates.

    H = log2(n) bits, where n is the number of surviving candidates.

    Args:
        surviving_count: Number of candidates consistent with every answer so far.

    Returns:
        The entropy in bits.

    Raises:
        ValueError: If surviving_count is below 1.
    """
    if surviving_count < 1:
        raise ValueError("At least the true target must survive.")
    return math.log2(surviving_count)


def expected_information_gain_bits(answers: list[bool]) -> float:
    """Expected entropy reduction of one yes/no question, before its answer is known.

    Args:
        answers: The question's true/false answer for each candidate that survives
            before the question is asked. Under the uniform belief each candidate is
            equally likely to be the target.

    Returns:
        EIG = H(before) - [p_yes * H(yes set) + p_no * H(no set)] in bits, where
        p_yes = n_yes / n. With deterministic answers this equals the binary entropy
        of p_yes: 1 bit for an even split and 0 bits when all candidates agree.

    Raises:
        ValueError: If answers is empty.
    """
    count = len(answers)
    if count < 1:
        raise ValueError("At least the true target must survive.")
    yes = sum(answers)
    no = count - yes
    expected_after = sum(part / count * belief_entropy_bits(part) for part in (yes, no) if part > 0)
    return belief_entropy_bits(count) - expected_after
