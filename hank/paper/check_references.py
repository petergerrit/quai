"""Compare every entry of references.bib with arXiv and Crossref: first author, title, year, and journal data where the DOI is given.

    python3 paper/check_references.py        (needs internet; about a minute)

Prints entries that differ, entries without any identifier, preprints that arXiv lists as published, and citations without an entry.
"""
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PAPER = Path(__file__).parent
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def get(url):
    for wait in (1, 3, 8, 15):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-check"}), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(wait)
        except OSError:
            time.sleep(wait)
    raise OSError(url)


def entries():
    out = {}
    for kind, key, body in re.findall(r"@(\w+)\{([^,\s]+),(.*?)\n\}", (PAPER / "references.bib").read_text(), re.S):
        f = {}
        for m in re.finditer(r"(\w+)\s*=\s*(\"(?:[^\"\\]|\\.|(?<=\\)\")*\"|\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}|\d+)", body):
            f[m[1].lower()] = m[2].strip('"')[1:-1] if m[2][0] == "{" else m[2].strip('"')
        out[key] = f | {"kind": kind}
    return out


GREEK = "alpha beta gamma delta epsilon zeta theta lambda mu pi rho sigma tau phi chi psi omega Gamma Delta Theta Lambda Pi Sigma Phi Psi Omega".split()


def words(s):
    """letters and digits only, without TeX, accents and Greek"""
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\\(" + "|".join(GREEK) + r")(?![a-z])", " ", s)
    s = re.sub(r"\\(mathrm|mathbb|text|times|rm|bf|it|mathbf|mathcal)(?![a-z])", " ", s)
    s = s.replace("\\l", "l").replace("\\o", "o").replace("\\ss", "ss").replace("ł", "l").replace("ø", "o").replace("ß", "ss")
    s = re.sub(r"\\[a-zA-Z](?=[\s{])|\\[^a-zA-Z]", "", s)
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if ord(c) < 128).lower())


def close(a, b):
    from difflib import SequenceMatcher
    a, b = words(a), words(b)
    return a == b or a in b or b in a or SequenceMatcher(None, a, b, False).ratio() > 0.9


def first_author(f):
    a = f.get("author", "").split(" and ")[0]
    return words(a.split(",")[0] if "," in a else a.split()[-1] if a.split() else "")


def main() -> None:
    E = entries()
    ids = {k: f["eprint"] for k, f in E.items() if "eprint" in f}
    ax = {}
    vals = list(ids.values())
    for i in range(0, len(vals), 60):
        root = ET.fromstring(get("https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(vals[i:i + 60])))
        for e in root.findall("a:entry", NS):
            ax[re.sub(r"v\d+$", "", e.find("a:id", NS).text.split("/abs/")[-1])] = e
    dois = {k: f["doi"] for k, f in E.items() if "doi" in f and not f["doi"].startswith("10.48550")}
    with ThreadPoolExecutor(3) as pool:
        cr = dict(zip(dois, pool.map(lambda d: get("https://api.crossref.org/works/" + urllib.parse.quote(d)), dois.values())))
    bad = 0

    def say(key, what):
        nonlocal bad
        bad += 1; print(f"{key}: {what}")
    for k, f in E.items():
        if k in ids:
            e = ax.get(ids[k])
            if e is None: say(k, f"arXiv:{ids[k]} not found"); continue
            title, names = " ".join(e.find("a:title", NS).text.split()), [a.text for a in e.findall("a:author/a:name", NS)]
            published = k in dois and cr[k] and (json.loads(cr[k])["message"].get("title") or [None])[0]                # may differ from the preprint
            if not close(f.get("title", ""), title) and not (published and close(f["title"], published)): say(k, f"title '{f.get('title')}' / arXiv '{title}'")
            if first_author(f) not in words(names[0]): say(k, f"first author {f.get('author', '')[:40]} / arXiv {names[0]}")
            doi = e.find("x:doi", NS)
            if doi is not None and "doi" not in f and "journal" not in f: say(k, f"published: {doi.text}")
        if k in dois:
            if cr[k] is None: say(k, f"DOI {dois[k]} not in Crossref"); continue
            m = json.loads(cr[k])["message"]
            if m.get("title") and not close(f.get("title", ""), m["title"][0]): say(k, f"title '{f.get('title')}' / Crossref '{m['title'][0]}'")
            a = (m.get("author") or [{}])[0]
            if a.get("family") and first_author(f) not in words(a["family"]) and words(a["family"]) not in first_author(f): say(k, f"first author / Crossref {a['family']}")
            if "volume" in f and m.get("volume") and words(f["volume"]) not in words(m["volume"]) and words(m["volume"]) not in words(f["volume"]): say(k, f"volume {f['volume']} / Crossref {m['volume']}")
            page = m.get("article-number") or m.get("page")
            if "pages" in f and page and words(f["pages"].split("-")[0]) != words(page.split("-")[0]): say(k, f"pages {f['pages']} / Crossref {page}")
            years = {m[x]["date-parts"][0][0] for x in ("published-print", "published-online", "issued", "published") if x in m}
            if "year" in f and years and int(f["year"]) not in years: say(k, f"year {f['year']} / Crossref {sorted(years)}")
        if k not in ids and k not in dois: print(f"  no identifier, check by hand: {k}: {f.get('author', '')[:40]}, {f.get('title', '')[:80]}")
    cited = {c.strip() for p in [*PAPER.glob("tables/*.tex"), *PAPER.glob("*.tex")] for m in re.findall(r"\\cite\w*\{([^}]*)\}", p.read_text()) for c in m.split(",")}
    for c in sorted(cited - set(E)): say(c, "cited, no entry")
    print(f"{len(E)} entries, {len(ids)} with arXiv number, {len(dois)} with DOI, {bad} points above")


if __name__ == "__main__":
    main()
