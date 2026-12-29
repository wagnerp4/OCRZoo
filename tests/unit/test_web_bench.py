import json
import urllib.request

from ocrzoo.cli.web_bench import serve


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
