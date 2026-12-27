"""Скачивает источники из sources.json в data/ (в git документы не попадают).

Проверяет robots.txt, держит паузу 0,7 с между запросами, считает sha256.
Если прямой запрос не проходит (часть российских сайтов режется VPN),
пробует локальный обход webru.py, если он есть на машине.
"""
import hashlib
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "sources.json"
DATA = ROOT / "data"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "Chrome/126 Safari/537.36")
DELAY = 0.7
WEBRU = Path.home() / ".config/opencode/bin/webru.py"


def get_session():
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def valid_content(dest, content=None):
    """Проверяет, что скачался документ, а не страница ошибки."""
    if content is None:
        content = dest.read_bytes() if dest.exists() else b""
    low = content[:4096].lstrip().lower()
    suffix = dest.suffix.lower()
    if suffix == ".pdf":
        return low.startswith(b"%pdf")
    if suffix == ".html":
        return any(x in low for x in (b"<html", b"<!doctype", b"<title"))
    if suffix == ".txt":
        return bool(low) and b"<html" not in low and b"<!doctype" not in low
    return bool(low)


def proxy_fetch(url, dest):
    """Запасной путь для сайтов, недоступных напрямую: локальный webru.py."""
    if not WEBRU.exists():
        return False
    cmd = [sys.executable, "-X", "utf8", str(WEBRU), url, "--save", str(dest), "--max", "50"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0 and valid_content(dest):
        return True
    dest.unlink(missing_ok=True)
    return False


def fetch(session, url, dest):
    try:
        r = session.get(url, timeout=45)
        r.raise_for_status()
        if not valid_content(dest, r.content):
            raise requests.RequestException("ответ не похож на нужный документ")
        dest.write_bytes(r.content)
        return
    except requests.RequestException as e:
        if not proxy_fetch(url, dest):
            raise RuntimeError(f"не скачалось: {url}: {e}") from e
        print("  через webru.py")


def allowed(session, url, cache):
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in cache:
        tmp = DATA / "_robots.txt"
        fetch(session, base + "/robots.txt", tmp)
        rp = RobotFileParser()
        rp.parse(tmp.read_text(encoding="utf-8", errors="replace").splitlines())
        cache[base] = rp
        time.sleep(DELAY)
    return cache[base].can_fetch(UA, url)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def title_from_html(path):
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "lxml")
    for tag in (soup.find("h1"), soup.title):
        if tag:
            t = " ".join(tag.get_text(" ", strip=True).split())
            if t:
                return t
    return None


def main(only=None):
    DATA.mkdir(exist_ok=True)
    (DATA / "pdf").mkdir(exist_ok=True)
    (DATA / "html").mkdir(exist_ok=True)
    meta = json.loads(SOURCES.read_text(encoding="utf-8"))
    session = get_session()
    robots = {}
    today = date.today().isoformat()
    for i, s in enumerate(meta["sources"], 1):
        if only and s["id"] not in only:
            continue
        ext = "pdf" if s["kind"] == "pdf" else "html"
        dest = DATA / ext / f"{s['id']}.{ext}"
        rel = dest.relative_to(ROOT).as_posix()
        if not dest.exists():
            try:
                ok = allowed(session, s["url"], robots)
            except Exception as e:
                print(f"[{i}] не удалось проверить robots.txt для {s['id']}: {e}, пропускаю")
                s["error"] = f"robots.txt: {e}"
                continue
            if not ok:
                print(f"[{i}] robots.txt запрещает {s['url']}, пропускаю")
                s["skipped"] = "robots.txt"
                continue
            try:
                fetch(session, s["url"], dest)
            except Exception as e:
                print(f"[{i}] ОШИБКА {s['id']}: {e}")
                s["error"] = str(e)
                continue
            time.sleep(DELAY)
        s["file"] = rel
        s["sha256"] = sha256(dest)
        s["bytes"] = dest.stat().st_size
        s["downloaded"] = today
        s.pop("error", None)
        s.pop("skipped", None)
        if s["kind"] == "html" and not s.get("title"):
            s["title"] = title_from_html(dest) or s["id"]
        print(f"[{i}/{len(meta['sources'])}] {s['id']} {s['bytes']} байт {s['sha256'][:12]}")
    meta["downloaded"] = today
    SOURCES.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ok = sum(1 for s in meta["sources"] if s.get("sha256"))
    print(f"готово: {ok} из {len(meta['sources'])}")


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
