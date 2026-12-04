"""Tiny standard-library web server for the EcoMind AI prototype."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

if __name__ == "__main__":
    address = ("127.0.0.1", 8000)
    print("EcoMind AI is ready at http://127.0.0.1:8000")
    print("Keep this window open while using the app. Press Ctrl+C to stop.")
    ThreadingHTTPServer(address, SimpleHTTPRequestHandler).serve_forever()
