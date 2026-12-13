#!/bin/sh
# Unit tests, a small end-to-end evaluation (20 test documents), and the dashboard build.
set -e
cd "$(dirname "$0")"
python3 -m unittest discover -s tests -v 2>&1 | tail -4
python3 -m qi_audit.evaluate --quick
python3 -m qi_audit.build
