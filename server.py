"""Tiny standard-library web server for the EcoMind AI prototype."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

if __name__ == "__main__":
    server = None
    for port in (8000, 8001, 8080, 8081, 8765):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), SimpleHTTPRequestHandler)
            break
        except OSError:
            continue

    if server is None:
        raise SystemExit("EcoMind AI could not find a free local port. Close other local servers and try again.")

    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"EcoMind AI is ready at {url}")
    print("Keep this window open while using the app. Press Ctrl+C to stop.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server.serve_forever()
