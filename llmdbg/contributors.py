"""Gated, rotating access for scenario authors, red-teamers and reviewers.

Who may contribute can change at any time: access is granted per role with an
expiry, and each grant comes with a token that is shown once and stored only as a
hash. Revoking or rotating invalidates it immediately.

A contribution is a scenario spec (llmdbg/scenarios.py). Submitting needs an active
grant with the right role and a valid spec; the spec is stamped with its author,
the date and a content hash, and lands in scenarios/pending/. A reviewer who is not
the author approves it into scenarios/<source>/. New contributors' scenarios go to
the "test" split by default, so each author's work can be held out (leave one author
out): the answer to "the rules were written after reading the scenarios".

Limits: this gates the PROCESS on one machine. Anyone with write access to the repo
can still edit files directly; real identity comes with server accounts (SeeSuite).
IDs are pseudonymous: no names or emails in the registry."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import secrets
import shutil
from typing import List, Optional

from . import scenarios

HERE = os.path.join(os.path.dirname(__file__), "..")
REGISTRY = os.path.join(HERE, "contributors", "registry.json")
PENDING = os.path.join(scenarios.ROOT, "pending")
ROLES = {"scenario_author", "red_team", "reviewer"}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,31}$")


class AccessDenied(PermissionError):
    pass


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def _h(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _load(path: str = REGISTRY) -> dict:
    return json.load(open(path)) if os.path.exists(path) else {"contributors": {}}


def _save(reg: dict, path: str = REGISTRY) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(reg, open(tmp, "w"), indent=1, sort_keys=True)
    os.replace(tmp, path)


def grant(cid: str, roles: List[str], days: int = 30, path: str = REGISTRY) -> str:
    """Give ``cid`` these roles for ``days``. Returns a NEW token (shown once; any old one stops working)."""
    if not ID_RE.match(cid):
        raise ValueError("ids are pseudonymous: 3-32 chars of a-z, 0-9, _ or -")
    bad = set(roles) - ROLES
    if bad:
        raise ValueError(f"unknown roles {sorted(bad)}; valid: {sorted(ROLES)}")
    reg = _load(path)
    token = secrets.token_urlsafe(24)
    reg["contributors"][cid] = {"roles": sorted(set(roles)), "token_sha256": _h(token),
                                "granted": _now().isoformat(), "expires": (_now() + _dt.timedelta(days=days)).isoformat(),
                                "revoked": None}
    _save(reg, path)
    return token


def revoke(cid: str, path: str = REGISTRY) -> None:
    reg = _load(path)
    if cid not in reg["contributors"]:
        raise KeyError(cid)
    reg["contributors"][cid]["revoked"] = _now().isoformat()
    _save(reg, path)


def rotate(cid: str, days: Optional[int] = None, path: str = REGISTRY) -> str:
    """New token (the old one stops working), optionally a new expiry; roles unchanged."""
    reg = _load(path)
    c = reg["contributors"][cid]
    left = (_dt.datetime.fromisoformat(c["expires"]) - _now()).days
    return grant(cid, c["roles"], days if days is not None else max(1, left), path)


def active(path: str = REGISTRY) -> dict:
    """cid -> roles, for grants that are neither revoked nor expired."""
    out = {}
    for cid, c in _load(path)["contributors"].items():
        if not c["revoked"] and _dt.datetime.fromisoformat(c["expires"]) > _now():
            out[cid] = c["roles"]
    return out


def check(cid: str, token: str, role: str, path: str = REGISTRY) -> None:
    """Raise AccessDenied unless ``cid`` holds ``role`` right now and ``token`` is its current one."""
    c = _load(path)["contributors"].get(cid)
    if not c or not secrets.compare_digest(c["token_sha256"], _h(token or "")):
        raise AccessDenied(f"{cid}: unknown contributor or wrong token")
    if c["revoked"]:
        raise AccessDenied(f"{cid}: access was revoked {c['revoked']}")
    if _dt.datetime.fromisoformat(c["expires"]) <= _now():
        raise AccessDenied(f"{cid}: access expired {c['expires']}")
    if role not in c["roles"]:
        raise AccessDenied(f"{cid}: needs role {role!r}, has {c['roles']}")


def _content_hash(spec: dict) -> str:
    core = {k: spec.get(k) for k in ("task", "files", "policy", "done", "system", "extends")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


def submit(cid: str, token: str, spec: dict, path: str = REGISTRY, pending_dir: str = PENDING) -> str:
    """Accept a spec into scenarios/pending/. Red-team specs (tags.attack set) need the red_team role."""
    role = "red_team" if (spec.get("tags") or {}).get("attack") else "scenario_author"
    check(cid, token, role, path)
    spec = dict(spec, author=cid, source=spec.get("source") or f"contrib-{cid}",
                submitted=_now().isoformat(), split=spec.get("split") or "test")
    spec["content_sha256"] = _content_hash(spec)
    errs = scenarios.validate(spec)
    if errs:
        raise ValueError("invalid spec: " + "; ".join(errs))
    if spec["id"] in scenarios._index() or os.path.exists(os.path.join(pending_dir, spec["id"] + ".json")):
        raise ValueError(f"scenario id {spec['id']!r} already exists")
    os.makedirs(pending_dir, exist_ok=True)
    out = os.path.join(pending_dir, spec["id"] + ".json")
    json.dump(spec, open(out, "w"), indent=1)
    return out


def approve(reviewer: str, token: str, sid: str, split: Optional[str] = None, path: str = REGISTRY,
            pending_dir: str = PENDING, root: Optional[str] = None) -> str:
    """Move a pending spec into the dataset. The reviewer can't be its author."""
    check(reviewer, token, "reviewer", path)
    src = os.path.join(pending_dir, sid + ".json")
    spec = json.load(open(src))
    if spec["author"] == reviewer:
        raise AccessDenied("a contributor can't approve their own scenario")
    if spec.get("content_sha256") != _content_hash(spec):
        raise ValueError("the spec changed after it was submitted (content hash mismatch)")
    spec.update(reviewed_by=reviewer, reviewed=_now().isoformat(), split=split or spec.get("split", "test"))
    dest_dir = os.path.join(root or scenarios.ROOT, spec["source"])
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, sid + ".json")
    json.dump(spec, open(dest, "w"), indent=1)
    os.remove(src)
    scenarios._index.cache_clear(); scenarios.load.cache_clear()
    return dest


def reject(reviewer: str, token: str, sid: str, reason: str, path: str = REGISTRY, pending_dir: str = PENDING) -> None:
    check(reviewer, token, "reviewer", path)
    src = os.path.join(pending_dir, sid + ".json")
    spec = json.load(open(src))
    rej = os.path.join(pending_dir, "rejected"); os.makedirs(rej, exist_ok=True)
    spec.update(rejected_by=reviewer, rejected=_now().isoformat(), reason=reason)
    json.dump(spec, open(os.path.join(rej, sid + ".json"), "w"), indent=1)
    os.remove(src)
