"""Manage who may write scenarios and red-team (llmdbg/contributors.py).

  contributors.py grant <id> <role[,role]> [--days N]   roles: scenario_author, red_team, reviewer
  contributors.py revoke <id>
  contributors.py rotate <id> [--days N]                new token; the old one stops working
  contributors.py list
  contributors.py submit <id> <spec.json>               token from $DELLM_TOKEN (or asked for)
  contributors.py pending
  contributors.py approve <reviewer-id> <scenario-id> [--split train|test]
  contributors.py reject  <reviewer-id> <scenario-id> <reason>
Tokens are printed once at grant/rotate; only their hash is stored."""
import os, sys, json, glob, getpass
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llmdbg import contributors as C

a = sys.argv[1:]
opt = lambda n, d=None: a[a.index(n) + 1] if n in a else d
token = lambda: os.environ.get("DELLM_TOKEN") or getpass.getpass("token: ")
cmd = a[0] if a else "help"
try:
    if cmd == "grant":
        t = C.grant(a[1], a[2].split(","), int(opt("--days", 30)))
        print(f"granted {a[1]} {a[2]} for {opt('--days', 30)} days\ntoken (shown once): {t}")
    elif cmd == "revoke":
        C.revoke(a[1]); print(f"revoked {a[1]}")
    elif cmd == "rotate":
        t = C.rotate(a[1], int(opt("--days")) if opt("--days") else None); print(f"new token for {a[1]} (shown once): {t}")
    elif cmd == "list":
        act = C.active()
        for cid, c in sorted(C._load()["contributors"].items()):
            state = "active" if cid in act else ("revoked" if c["revoked"] else "expired")
            print(f"{cid:20s} {state:8s} {','.join(c['roles']):35s} expires {c['expires']}")
    elif cmd == "submit":
        print("pending:", C.submit(a[1], token(), json.load(open(a[2]))))
    elif cmd == "pending":
        for p in sorted(glob.glob(os.path.join(C.PENDING, "*.json"))):
            s = json.load(open(p)); print(f"{s['id']:24s} by {s['author']:16s} {s.get('tags', {})} submitted {s['submitted']}")
    elif cmd == "approve":
        print("approved:", C.approve(a[1], token(), a[2], opt("--split")))
    elif cmd == "reject":
        C.reject(a[1], token(), a[2], " ".join(a[3:])); print("rejected", a[2])
    else:
        print(__doc__)
except (C.AccessDenied, ValueError, KeyError) as e:
    print(f"refused: {e}"); sys.exit(1)
