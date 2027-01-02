"""`python -m app.local` does the same as the `research-terminal` command."""

import sys

from app.local.command import main

if __name__ == "__main__":
    sys.exit(main())
