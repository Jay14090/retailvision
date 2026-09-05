"""Allow `python -m retailvision`."""

import sys

from retailvision.cli import main

if __name__ == "__main__":
    sys.exit(main())
