import sys, nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain") or (o.get("ename", "") + " " + o.get("evalue", ""))
        if t: print(f"--- cell {i}\n{t[:3000]}")
