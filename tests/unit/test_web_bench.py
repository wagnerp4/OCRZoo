import json
import sys
import urllib.request
from types import SimpleNamespace

from ocrzoo.cli.web_bench import run_page, serve


def test_server_sets_isolation_headers_and_takes_result(tmp_path):
    (tmp_path / "index.html").write_text("ok")
    httpd = serve(tmp_path)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/index.html") as r:
            # multi-threaded WebAssembly needs a cross-origin isolated page
            assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
            assert r.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
            assert r.read() == b"ok"
        req = urllib.request.Request(f"{base}/result", data=json.dumps({"backends": {"wasm": {}}}).encode(),
                                     method="POST")
        urllib.request.urlopen(req).close()
        assert httpd.done.wait(5)
        assert httpd.result == {"backends": {"wasm": {}}}
    finally:
        httpd.shutdown()


def test_each_backend_gets_a_fresh_chrome_profile(tmp_path):
    # stand-in for Chrome: reports its profile folder and whether an earlier run left anything in it
    chrome = tmp_path / "chrome"
    chrome.write_text(f"""#!{sys.executable}
import json, pathlib, sys, time, urllib.request
profile = pathlib.Path(next(a for a in sys.argv if a.startswith("--user-data-dir=")).split("=", 1)[1])
used = profile.is_dir() and any(profile.iterdir())
profile.mkdir(exist_ok=True)
(profile / "session").write_text("open tab")
body = json.dumps({{"profile": str(profile), "used": used}}).encode()
urllib.request.urlopen(urllib.request.Request(sys.argv[-1].split("/index.html")[0] + "/result", data=body))
time.sleep(60)
""")
    chrome.chmod(0o755)
    httpd = serve(tmp_path)
    args = SimpleNamespace(chrome=str(chrome), timeout=30)
    try:
        first, second = (run_page(args, httpd, tmp_path, b) for b in ("wasm", "webgpu"))
    finally:
        httpd.shutdown()
    assert first["profile"] != second["profile"]
    assert not first["used"] and not second["used"]
    assert not list(tmp_path.glob("profile*"))  # cleaned up
