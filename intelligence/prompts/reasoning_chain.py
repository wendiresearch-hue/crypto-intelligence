"""Chain-of-thought and scratchpad prompt templates."""

COT_HYPOTHESIS_TEMPLATE = """
<scratchpad>
STEP 1 — HYPOTHESIS FORMATION
State the hypothesis in one sentence:
[HYPOTHESIS]:

STEP 2 — EVIDENCE FOR
List supporting evidence with reliability weight (H=high, M=medium, L=low):
- [H/M/L] Evidence 1:
- [H/M/L] Evidence 2:
- [H/M/L] Evidence 3:

STEP 3 — EVIDENCE AGAINST
List contradicting evidence (be intellectually honest):
- [H/M/L] Counter 1:
- [H/M/L] Counter 2:

STEP 4 — UNCERTAINTY MAPPING
What would make this hypothesis WRONG?
- Key uncertainty 1:
- Key uncertainty 2:

STEP 5 — PROBABILITY ASSIGNMENT
Base rate (historical): X%
Adjustment for current conditions: +/- Y%
Final probability: Z%

STEP 6 — ACTIONABLE INSIGHT
One sentence that tells an investor exactly what to do:
[ACTION]:
</scratchpad>

FINAL OUTPUT:
"""


def build_cot_prompt(context: str) -> str:
    """Wrap context in a chain-of-thought reasoning template.

    Args:
        context: Market data and prior agent outputs.

    Returns:
        Full prompt with CoT scaffold.
    """
    return f"""Use the following chain-of-thought framework to reason through this analysis.
Think step by step. Show your work in the scratchpad before giving your final answer.

CONTEXT:
{context}

{COT_HYPOTHESIS_TEMPLATE}"""


STRESS_TEST_TEMPLATE = """
For the hypothesis: "{hypothesis}"

Stress test with these scenarios:
1. BULL CASE (probability: __%) — If [best case], outcome is [X]
2. BASE CASE (probability: __%) — If [expected], outcome is [Y]
3. BEAR CASE (probability: __%) — If [worst case], outcome is [Z]
4. BLACK SWAN (probability: __%) — If [tail risk], outcome is [W]

Probabilities must sum to 100%.
For each case: state the catalyst, target, and timeframe.
"""


def build_stress_test_prompt(hypothesis: str) -> str:
    """Build a scenario stress-test prompt for a given hypothesis.

    Args:
        hypothesis: The investment hypothesis to stress-test.

    Returns:
        Formatted stress-test prompt.
    """
    return STRESS_TEST_TEMPLATE.format(hypothesis=hypothesis)
