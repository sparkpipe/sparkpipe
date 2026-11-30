import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SKL2C_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "skl2c")
for _d in (SKL2C_DIR, SCRIPT_DIR):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import skl2c


def main(argv=None):
    return skl2c.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
