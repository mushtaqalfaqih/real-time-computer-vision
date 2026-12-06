from wsgiref.simple_server import make_server

from app.api.routes import handle_api_request


def wsgi_app(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET")
    path = environ.get("PATH_INFO", "/")
    length = int(environ.get("CONTENT_LENGTH") or "0")
    body = environ["wsgi.input"].read(length) if length > 0 else b""

    status_code, content_type, payload = handle_api_request(method=method, path=path, body=body)
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status_code, "OK")
    encoded = payload.encode("utf-8")
    start_response(
        f"{status_code} {reason}",
        [("Content-Type", content_type), ("Content-Length", str(len(encoded)))],
    )
    return [encoded]


if __name__ == "__main__":
    with make_server("127.0.0.1", 8000, wsgi_app) as server:
        print("Serving real-time-computer-vision on http://127.0.0.1:8000")
        server.serve_forever()
