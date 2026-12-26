"""All HTTP calls to the FastAPI backend. The frontend holds no AI logic."""
import requests

from config import API_URL

_session = requests.Session()
_session.trust_env = False


class APIError(RuntimeError):
    pass


def _request(method, path, timeout=30, **kwargs):
    try:
        response = _session.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError as error:
        raise APIError(f"The backend is not reachable at {API_URL}. Start it, then refresh this page.") from error
    except requests.Timeout as error:
        raise APIError("The backend took too long to respond.") from error
    if not response.ok:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = response.text[:200]
        if isinstance(detail, list):  # validation errors
            detail = "; ".join(item.get("msg", "Invalid input") for item in detail)
        raise APIError(str(detail))
    return response.json()


def health():
    return _request("GET", "/health", timeout=10)


def documents():
    return _request("GET", "/documents")["documents"]


def upload(files):
    payload = [("files", (f.name, f.getvalue())) for f in files]
    return _request("POST", "/upload", files=payload, timeout=120)["results"]


def process(document_ids):
    return _request("POST", "/process", json={"document_ids": document_ids}, timeout=1800)["documents"]


def summary(document_id):
    return _request("GET", f"/documents/{document_id}/summary")


def chat(question, history, document_ids):
    body = {"question": question, "history": history, "document_ids": document_ids or None}
    return _request("POST", "/chat", json=body, timeout=1300)


def delete(document_id):
    return _request("DELETE", f"/documents/{document_id}")


def reset():
    return _request("DELETE", "/documents")
