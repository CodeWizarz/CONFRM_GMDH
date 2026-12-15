"""Checks the round-2 numbers in main.tex (Tables 4 and 7 and text) against round2_report.txt."""
import re, sys
R = open("round2_report.txt").read(); T = open("main.tex").read()
def block(title):
    b = R.split(title)[1].split("\n\n")[0].splitlines(); cols = b[1].split()[1:]; out = {}
    for line in b[3:]:
        ds = line.split()[0]; vals = re.findall(r"[\d.]+ ± [\d.]+", line)
        for c, v in zip(cols, vals): out[(ds, c)] = float(v.split(" ± ")[0])
    return out
W = block("1. WINKLER"); terms = {}
tb = R.split("Median number of terms:")[1].split("\n\n")[0].splitlines(); cols = tb[1].split()[1:]
for line in tb[3:]:
    p = line.split(); terms.update({(p[0], c): float(v) for c, v in zip(cols, p[1:])})
pairs = {(a, b): (float(c), int(d), e) for a, b, c, d, e in re.findall(r"(\w+)\s+vs (\S+)\s*: mean diff ([+-][\d.]+); GMDH better in (\d+)% of 25; corrected p=(\S+)", R)}
seg = T.split("\\label{tab:degmatched}")[1].split("\\end{tabular}")[0]
n = bad = 0; ds = None
for line in seg.splitlines():
    c = [x.strip().rstrip("\\") for x in line.split("&")]
    if len(c) != 7: continue
    if c[0] and c[0] != "Dataset": ds = c[0]
    if c[1] in ("Method",): continue
    m = c[1]
    n += 2; bad += (abs(float(c[2]) - W[(ds, m)]) > 1e-9) + (abs(float(c[3]) - terms[(ds, m)]) > 1e-9)
    if m != "GMDH-d2":
        d, sh, p = pairs[(ds, m)]; n += 3
        pt = c[6].replace("$<$", "<")
        ok = abs(float(c[4]) - d) < 1e-9, c[5] == f"{sh}\\%", pt == p
        bad += 3 - sum(ok)
        if not all(ok): print("MISMATCH", ds, m, c, (d, sh, p))
# compactness table
fid = R.split("fidelity_r2 by k")[1].split("\n\n")[0].splitlines()[3:]
wk = R.split("winkler by k")[1].split("\n\n")[0].splitlines()[3:]
F = {l.split()[0]: l.split()[1:] for l in fid}; Wk = {l.split()[0]: l.split()[1:] for l in wk}
seg = T.split("\\label{tab:compact}")[1].split("\\end{tabular}")[0]
for line in seg.splitlines():
    c = [x.strip().rstrip("\\").replace("$-$", "-") for x in line.split("&")]
    if len(c) == 12 and c[0] in F:
        want = F[c[0]] + [Wk[c[0]][i] for i in (2, 3, 4, 5, 6)]
        for got, w in zip(c[1:], want):
            n += 1
            if abs(float(got) - float(w)) > 1e-9: bad += 1; print("MISMATCH compact", c[0], got, w)
for frag in ["0.254 and 0.250 against 0.511", "0.496 against 0.511", "0.003 and 0.002 against 0.012", "1.2\\times10^{-11}", "0.591", "minimum 0.992"]:
    n += 1; bad += frag not in T
print(f"{n - bad}/{n} checks passed")
