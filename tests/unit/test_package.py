import subprocess
import sys

import hoopopt


def test_version() -> None:
    assert hoopopt.__version__ == "0.1.0.dev0"


def test_import_makes_no_network_calls() -> None:
    code = (
        "import socket\n"
        "def boom(*a, **k): raise RuntimeError('network call on import')\n"
        "socket.socket.connect = boom\n"
        "socket.create_connection = boom\n"
        "import hoopopt, pkgutil, importlib\n"
        "for m in pkgutil.walk_packages(hoopopt.__path__, 'hoopopt.'):\n"
        "    try: importlib.import_module(m.name)\n"
        "    except ImportError: pass  # optional extras may be absent\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
