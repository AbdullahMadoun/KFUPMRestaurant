"""Local labelling page. Only this computer can open it; nothing is uploaded.

    python tools/label_lists/server.py EXPORT_ROOT SAMPLE.json OUTPUT_DIR
"""
import argparse, json, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
FLAGS = {"private", "unclear", "more_than_one_plate"}
LOCK = threading.Lock()


def clean_record(data, n_photos, slugs):
    """Validate one submitted answer; raises ValueError when it is malformed."""
    who, index = data.get("who"), data.get("index")
    if not isinstance(who, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", who):
        raise ValueError("bad name")
    if type(index) is not int or not 0 <= index < n_photos:
        raise ValueError("bad photo number")
    counts = data.get("counts")
    if not isinstance(counts, dict) or any(k not in slugs or type(v) is not int or not 1 <= v <= 20 for k, v in counts.items()):
        raise ValueError("bad dish counts")
    other, note, flags = data.get("other", ""), data.get("note", ""), data.get("flags", [])
    if not isinstance(other, str) or not isinstance(note, str) or len(other) > 300 or len(note) > 500:
        raise ValueError("bad text")
    if not isinstance(flags, list) or any(f not in FLAGS for f in flags):
        raise ValueError("bad flag")
    if not counts and not other.strip() and not flags and data.get("empty") is not True:
        raise ValueError("no answer given")
    seconds = data.get("seconds", 0)
    if type(seconds) not in (int, float) or not 0 <= seconds < 1e6:
        raise ValueError("bad time")
    return {"index": index, "counts": counts, "other": other.strip(), "note": note.strip(), "flags": sorted(set(flags)),
            "empty": data.get("empty") is True, "seconds": round(seconds, 1)}, who


def latest(path):
    """Newest answer per photo. Every save is kept in the file, so changes can be traced."""
    if not path.exists():
        return {}
    return {r["index"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def make_handler(root, sample, out, port):
    photos, slugs = sample["photos"], {d["slug"] for d in sample["dishes"]}
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.send(403, {"error": "local only"})
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/setup":
                who = parse_qs(url.query).get("who", [""])[0]
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", who):
                    return self.send(400, {"error": "bad name"})
                return self.send(200, {"dishes": sample["dishes"], "total": len(photos), "done": latest(out / f"{who}.jsonl")})
            m = re.fullmatch(r"/photo/(\d{1,6})", url.path)
            if m and int(m[1]) < len(photos):
                return self.send(200, (root / "images" / (photos[int(m[1])]["image_id"] + ".jpg")).read_bytes(), "image/jpeg")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self.send(403, {"error": "local only"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.path != "/save" or not 0 < size < 20000:
                    raise ValueError("bad request")
                record, who = clean_record(json.loads(self.rfile.read(size)), len(photos), slugs)
            except (ValueError, AttributeError) as exc:
                return self.send(400, {"error": str(exc)})
            record.update(image_id=photos[record["index"]]["image_id"], who=who, saved_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            with LOCK, (out / f"{who}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.send(200, {"ok": True})

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_root", type=Path)
    p.add_argument("sample", type=Path)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    sample = json.loads(a.sample.read_text(encoding="utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.export_root, sample, a.output_dir, a.port))
    print(f"Open http://127.0.0.1:{a.port}  (Ctrl+C stops it)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
