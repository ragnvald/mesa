"""macOS shows the application as MESA, while the files keep the name the build uses."""
from __future__ import annotations

import plistlib
import sys
from pathlib import Path

DEVTOOLS_DIR = Path(__file__).resolve().parents[1] / "devtools"
if str(DEVTOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(DEVTOOLS_DIR))

import build_mac  # noqa: E402


def test_the_shown_name_is_mesa_and_the_rest_is_kept(tmp_path: Path) -> None:
    plist = tmp_path / "mesa.app" / "Contents" / "Info.plist"
    plist.parent.mkdir(parents=True)
    plist.write_bytes(plistlib.dumps({"CFBundleName": "mesa", "CFBundleDisplayName": "mesa",
                                      "CFBundleExecutable": "mesa", "CFBundleIdentifier": "mesa"}))

    build_mac.set_display_name(tmp_path / "mesa.app")

    info = plistlib.loads(plist.read_bytes())
    assert info["CFBundleName"] == info["CFBundleDisplayName"] == "MESA"
    assert info["CFBundleExecutable"] == info["CFBundleIdentifier"] == "mesa"
