"""`python -m eval.run [--label NAME] [--ids s01,s02]`: the benchmark, judged.

Same as `python -m compliance_planner.cli eval ...`; reports go to reports/eval/<timestamp>-<label>/.
"""

import sys

from compliance_planner.cli import main

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "eval", *sys.argv[1:]]
    main()
