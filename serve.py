"""Serve the dashboard on this computer only, and open it in the browser."""
import functools
import http.server
import sys
import threading
import webbrowser
from pathlib import Path

PORT = 8765
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(Path(__file__).parent / "dashboard"))
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
url = f"http://localhost:{PORT}/"
print(f"Dashboard running at {url}  (close this window to stop)")
if "--no-browser" not in sys.argv:
    threading.Timer(0.5, webbrowser.open, [url]).start()
srv.serve_forever()
