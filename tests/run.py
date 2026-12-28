"""Single test entry: the page in a browser. On a device: tests/check-device.cjs."""
# SPDX-License-Identifier: Apache-2.0
import subprocess, sys
from pathlib import Path
sys.exit(subprocess.run(["node", str(Path(__file__).with_name("check-page.cjs"))]).returncode)
