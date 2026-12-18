"""Serve Zarr stores of a PRIVATE S3 prefix on http://127.0.0.1:8765 for Gridlook, read-only.

Gridlook runs in the browser and reads stores over HTTP without credentials, so it cannot open
private objects of the bucket. This server reads them with your own S3 credentials and passes
them to the browser on localhost only: nothing is written to disk and nothing is published.

    python notebooks/serve_s3_zarr.py s3://grid4earth/runs/<id>/ [port] [--profile NAME]

then open https://grid4earth.eu/gridlook-preview/#http://localhost:8765/<store>.zarr::varname=<var>.
If the browser refuses to let the public page read localhost ("Failed to fetch"), serve a
local Gridlook build instead, as in scan_earthcare_cpr_atlid.ipynb:
python notebooks/serve_local_zarr.py <gridlook>/dist 8766, then open
http://localhost:8766/index.html#http://localhost:8765/<store>.zarr::varname=<var>.
Credentials come from the usual places (AWS_* variables, ~/.aws/credentials and --profile);
AWS_ENDPOINT_URL defaults to the grid4earth bucket (OVH GRA). The server listens on 127.0.0.1
only, answers GET/HEAD (with byte ranges) under the given prefix only, and sends the CORS and
Private-Network-Access headers a public HTTPS page needs to read localhost.
"""

import http.server
import os
import sys
import urllib.parse

import boto3
from botocore.exceptions import ClientError


def make_handler(s3, bucket, prefix):
    class Handler(http.server.BaseHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
            self.send_header("Access-Control-Expose-Headers", "Content-Length, Content-Range")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.end_headers()

        def do_HEAD(self):
            self.serve(body=False)

        def do_GET(self):
            self.serve(body=True)

        def serve(self, body):
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path).lstrip("/")
            if not path or ".." in path.split("/"):
                self.send_error(404)
                return
            kw = {"Bucket": bucket, "Key": prefix + path}
            rng = self.headers.get("Range")
            if rng:
                kw["Range"] = rng
            try:
                obj = s3.get_object(**kw) if body else s3.head_object(**{k: v for k, v in kw.items() if k != "Range"})
            except ClientError as e:
                code = e.response.get("Error", {}).get("Code", "")
                self.send_error(404 if code in ("NoSuchKey", "404", "NotFound") else 502)
                return
            self.send_response(206 if rng and body else 200)
            self.send_header("Content-Type", obj.get("ContentType") or "application/octet-stream")
            self.send_header("Content-Length", str(obj["ContentLength"]))
            if "ContentRange" in obj:
                self.send_header("Content-Range", obj["ContentRange"])
            self.end_headers()
            if body:
                for chunk in obj["Body"].iter_chunks(1 << 20):
                    self.wfile.write(chunk)

        def log_message(self, fmt, *args):  # quiet: only errors
            if args and str(args[1])[:1] not in "23":
                super().log_message(fmt, *args)

    return Handler


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or not args[0].startswith("s3://"):
        sys.exit(__doc__)
    profile = sys.argv[sys.argv.index("--profile") + 1] if "--profile" in sys.argv else None
    if profile in args:
        args.remove(profile)
    bucket, _, prefix = args[0][5:].partition("/")
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    port = int(args[1]) if len(args) > 1 else 8765
    endpoint = os.environ.get("AWS_ENDPOINT_URL", "https://s3.gra.io.cloud.ovh.net")
    s3 = boto3.Session(profile_name=profile).client("s3", endpoint_url=endpoint)
    handler = make_handler(s3, bucket, prefix)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"serving s3://{bucket}/{prefix} on http://localhost:{port} (Ctrl-C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
