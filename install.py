"""Install-time configuration helper for ``thinking-to`` (``hermes-cli``).

Stock ``hermes plugins install`` does not run custom post-install scripts, so
run this helper once after installing the plugin to disable native CLI reasoning
display and enable plugin reasoning delta streaming:

    python install.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys

REQUIRED_SETTINGS: tuple[tuple[str, str], ...] = (
    ("display.platforms.cli.show_reasoning", "false"),
    ("plugins.stream_reasoning_deltas", "true"),
)


def main() -> int:
    hermes = shutil.which("hermes")
    if not hermes:
        print(
            "Error: 'hermes' CLI not found in PATH. Run these commands manually:\n"
            "  hermes config set display.platforms.cli.show_reasoning false\n"
            "  hermes config set plugins.stream_reasoning_deltas true",
            file=sys.stderr,
        )
        return 1

    for key, value in REQUIRED_SETTINGS:
        result = subprocess.run(
            [hermes, "config", "set", key, value],
            check=False,
        )
        if result.returncode != 0:
            print(f"Error: failed to set {key}={value} (exit {result.returncode}).", file=sys.stderr)
            return result.returncode

    print(
        "Configured required hermes-cli settings for thinking-to.\n"
        "Next: set plugins.entries.thinking-to.settings.translator_url and\n"
        "plugins.entries.thinking-to.settings.target_language in config.yaml, then restart Hermes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
