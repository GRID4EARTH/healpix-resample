"""Serve a folder of Zarr stores on http://127.0.0.1:8765 for Gridlook, read-only.

Gridlook runs in the browser and reads stores over HTTP without credentials. For
data that must stay private (EarthCARE products under ESA's terms), serve them
from your own machine instead of publishing them:

    python notebooks/serve_local_zarr.py /path/to/output [port]

then open https://grid4earth.eu/gridlook-preview/#http://localhost:8765/<store>.zarr::varname=<var>.
The server listens on 127.0.0.1 only, answers GET/HEAD, and sends the CORS and
Private-Network-Access headers a public HTTPS page needs to read localhost.
"""

import functools
import http.server
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=root))
    print(f"serving {root} on http://localhost:{port} (Ctrl-C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
