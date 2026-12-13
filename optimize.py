"""`python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5`: the budgeted model search.

Same as `python -m compliance_planner.cli optimize ...`.
"""

from compliance_planner.cli import main_optimize

if __name__ == "__main__":
    main_optimize()
