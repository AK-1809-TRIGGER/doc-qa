"""Check the local HTTP process without API credentials."""

import os
from urllib.request import urlopen


if __name__ == "__main__":
    with urlopen(f"http://127.0.0.1:{int(os.environ.get('PORT', '8000'))}/health", timeout=2) as response:
        if response.status != 200:
            raise SystemExit(1)
