"""PASS or REJECT one part, using a running `odii serve`. Standard library only.

    python inspect_client.py photo.jpg --reject dog --part SN-0042

Exit code 0 means pass, 1 means reject, and 2 means there is no answer. Treat 2 as
"not inspected", never as a pass. See docs/docker.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request

PASS, REJECT, NO_ANSWER = 0, 1, 2


def fetch(url: str, timeout: float, data: bytes | None = None,
          headers: dict | None = None) -> dict:
    request = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def inspect(args: argparse.Namespace) -> int:
    url = args.url.rstrip("/")
    # a class the server can't return is never found, so every part would pass
    classes = fetch(f"{url}/info", args.timeout)["detectable_classes"]
    unknown = [name for name in args.reject if name not in classes]
    if unknown:
        raise ValueError(f"the server can't detect {', '.join(unknown)}: the model has no such "
                         "class, or the bundle filters it out")

    with open(args.image, "rb") as f:
        image = f.read()
    headers = {"Content-Type": "application/octet-stream"}
    if args.part:
        headers["X-Request-ID"] = args.part
    result = fetch(f"{url}/predict?conf={args.min_score}", args.timeout, image, headers)
    trace = result["trace"]
    if args.part and trace["request_id"] != args.part:
        raise ValueError("the server answered without the part serial")
    # a bundle's quality gate can skip the model, which also gives no detections
    quality = result.get("meta", {}).get("quality") or {}
    if quality.get("passed") is False:
        reasons = ", ".join(quality.get("reasons") or ["no reason given"])
        raise ValueError(f"the photo failed the quality check: {reasons}")

    found = [
        (name, score, box)
        for name, score, box in zip(result["class_names"], result["scores"], result["boxes"])
        if name in args.reject and score >= args.min_score
    ]
    sha = (trace["model_sha256"] or "unknown")[:12]
    print(f"{'REJECT' if found else 'PASS'}  part={trace['request_id']}  "
          f"model={trace['model_name']}  sha256={sha}")
    for name, score, box in found:
        print(f"  {name} {score:.2f} at {[round(v) for v in box]}")
    return REJECT if found else PASS


def part_id(text: str) -> str:
    # the server replaces an ID it can't record, and the result would be filed under another
    if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", text):
        raise argparse.ArgumentTypeError("use 1 to 128 letters, digits, or . _ : -")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image")
    parser.add_argument("--reject", action="append", required=True, metavar="CLASS",
                        help="reject the part when this class is found (repeatable)")
    parser.add_argument("--min-score", type=float, default=0.5,
                        help="ignore detections below this score (default: %(default)s)")
    parser.add_argument("--part", type=part_id, help="part serial, recorded in the server's log")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--timeout", type=float, default=30,
                        help="seconds to wait for the server (default: %(default)s)")
    args = parser.parse_args()
    try:
        return inspect(args)
    except urllib.error.HTTPError as exc:
        print(f"NO ANSWER: HTTP {exc.code} {exc.read().decode(errors='replace')}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - whatever failed, the part was not inspected
        print(f"NO ANSWER: {exc}", file=sys.stderr)
    return NO_ANSWER


if __name__ == "__main__":
    sys.exit(main())
