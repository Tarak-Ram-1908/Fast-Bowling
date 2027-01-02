"""One verification run for the whole project. Reads only; changes nothing in the project.
Run from the project folder:   py -3.13 review/verify_all.py            (about a minute and a half)
                               py -3.13 review/verify_all.py --online   (also compares the live website)
It runs the slow parts side by side: check_claims.py (the paper's numbers), the website port check, and clean builds of
both PDFs. Then it checks what those do not cover. PROBLEM lines need a look; the exit code is the number of them.
A clean run does not prove the paper is free of errors: see review/not_checked.md."""
import glob, hashlib, os, re, shutil, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"
t0 = time.time(); bad = []; good = 0
def say(ok, name, more=""):
    global good
    if ok: good += 1; print(f"ok       {name}{'  ' + more if more else ''}")
    else: bad.append(name); print(f"PROBLEM  {name}  {more}")
for d in (r"%ProgramFiles%\nodejs", r"%LocalAppData%\Programs\MiKTeX\miktex\bin\x64"):      # not on the path in every terminal
    os.environ["PATH"] += os.pathsep + os.path.expandvars(d)
need_tools = [x for x in ("node", "pdflatex", "pdftotext", "git") if not shutil.which(x)]
if need_tools: sys.exit("Cannot run: these programs were not found: " + ", ".join(need_tools))
def run(cmd, cwd=None, limit=300):
    cmd = [shutil.which(cmd[0]) or cmd[0]] + cmd[1:]
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
    return p.returncode, p.stdout + p.stderr
def read(p): return open(p, encoding="utf-8").read()
def flat(s): return re.sub(r"\s+", " ", s.replace("−", "-").replace("–", "-"))

# ---- slow parts, started together
tmp = tempfile.mkdtemp(prefix="verify_")
def build(folder, name):
    d = os.path.join(tmp, folder); os.makedirs(os.path.join(d, folder)); shutil.copytree("report/figures", os.path.join(d, "report", "figures"), dirs_exist_ok=True)
    shutil.copy(f"{folder}/{name}.tex", os.path.join(d, folder))
    if folder == "report": shutil.copytree("report/tables", os.path.join(d, "report", "tables"))
    for _ in range(3): run(["pdflatex", "-interaction=nonstopmode", name + ".tex"], cwd=os.path.join(d, folder))
    return read_log(os.path.join(d, folder, name + ".log")), text(os.path.join(d, folder, name + ".pdf"))
def read_log(p): return open(p, encoding="latin-1").read()
def text(p): return run(["pdftotext", "-layout", p, "-"])[1]
def live(f):
    u = "https://tarak-ram-1908.github.io/Fast-Bowling/" + f[5:]
    want = subprocess.run(["git", "show", "HEAD:" + f], capture_output=True).stdout
    try: return f, hashlib.sha256(urllib.request.urlopen(u, timeout=90).read()).digest() == hashlib.sha256(want).digest()
    except Exception as e: return f, str(e)
pool = ThreadPoolExecutor(4)
J = {"claims": pool.submit(run, [sys.executable, "review/check_claims.py"]), "port": pool.submit(run, ["node", "webtest/check_port.mjs"]),
     "paper": pool.submit(build, "paper", "paper"), "report": pool.submit(build, "report", "report")}

# ---- 1. data files agree with each other
print("\n== Data files")
L, G, M, T, B = (pd.read_csv(f"data/{n}.csv") for n in ("labels", "legality", "measurements", "technique", "bowlers"))
used, who = set(L[L.usable == 1].video), set(B.bowler)
say(len(L) == 288 and len(used) == 266 and len(who) == 24, "288 clips, 266 used, 24 bowlers", f"{len(L)}, {len(used)}, {len(who)}")
say(set(L.bowler) == who, "labels and bowlers.csv name the same bowlers"); say((G.legal == 1).all(), "every used clip is marked legal")
for f in sorted(glob.glob("data/ev*.csv")) + [f"data/{n}.csv" for n in ("runs_events", "legality", "measurements", "technique", "predictions_all", "pred_nostack", "frame_labels")]:
    say(set(pd.read_csv(f, usecols=["video"]).video) == used, f"{f} holds exactly the used clips")

# ---- 2. paper sentences that check_claims.py has no pattern for
print("\n== Paper sentences not covered by check_claims.py")
P = flat(read("paper/paper.tex"))
def sent(name, pat, vals, doc=P):
    m = re.search(pat, doc)
    if not m: say(False, name, "sentence not found"); return
    res = [abs(float(g) - v) <= .5 * 10 ** -(len(g.split(".")[1]) if "." in g else 0) + 1e-6 for g, v in zip(m.groups(), vals)]
    say(all(res), name, f"text {list(m.groups())} | data {[round(float(v), 3) for v in vals]}")
REF = dict(front_knee_ffc=(164.1, 6.1), front_knee_release=(167.3, 18.8), knee_extension=(11.9, 7.4), plant_angle=(36.3, 3.9), foot_strike=(-8.2, 13.2),
           lean_back_bfc=(9.0, 5.2), stride_pct_height=(78.5, 7.2), release_pct_height=(112.8, 4.1))
gap = {k: M[k].mean() - m for k, (m, s) in REF.items()}; z = {k: gap[k] / REF[k][1] for k in REF}
timing = {k: M["d_" + k].abs().mean() for k in REF if "d_" + k in M}
sent("plant angle, sd", r"Plant angle agrees to \$([\d.]+)\$ sd", [abs(z["plant_angle"])])
sent("stride, sd", r"a stride \$([\d.]+)\$ sd short", [abs(z["stride_pct_height"])])
sent("stride, sd, abstract", r"stride is ([\d.]+) standard deviations short", [abs(z["stride_pct_height"])])
sent("plant angle, degrees", r"Plant angle's \$([\d.]+)\^\\circ\$ agreement lies inside its \$([\d.]+)", [gap["plant_angle"], timing["plant_angle"]])
sent("foot strike, degrees", r"foot strike's \$\+([\d.]+)\^\\circ\$ difference", [gap["foot_strike"]])
sent("knee at release, degrees", r"against a difference from elite of \$([\d.]+)", [abs(gap["front_knee_release"])])
cost = [timing[k] / REF[k][1] for k in timing] + [M.d_stride_torso.abs().mean() * 28.8 / 7.2, M.d_release_hgt_torso.abs().mean() * 28.8 / 4.1]
sent("largest timing cost, sd", r"at most ([\d.]+) elite sd", [max(cost)])
q = L[L.usable == 1]; sent("median stride, frames", r"a median of (\d+) in our data", [(q.release - q.bfc).median()])
g = B.quality.value_counts(); sent("groups of bowlers", r"(\d+) of the bowlers are institute players, (\d+) play regularly, (\d+) casually and (\d+) are non-bowlers", [g[k] for k in ("institute", "regular", "casual", "non_bowler")])
new = [f"work/new/mf{s}.csv" for s in range(5)]
if all(map(os.path.exists, new)):
    d = {k: np.mean([pd.read_csv(f)[k].mean() for f in new]) - M[k].mean() for k in REF}; rest = [abs(v) for k, v in d.items() if k != "foot_strike" and "pct" not in k]
    sent("means at the heel/toe events", r"moves mean foot strike by \$([\d.]+)\^\\circ\$ and no other mean in Table~\\ref\{tab:kin\} by more than \$([\d.]+)\^\\circ\$ or ([\d.]+) percentage", [d["foot_strike"], max(rest), max(abs(d[k]) for k in d if "pct" in k)])
cite, item = {c.strip() for m in re.findall(r"\\cite\{([^}]*)\}", P) for c in m.split(",")}, set(re.findall(r"\\bibitem\{([^}]*)\}", P))
say(cite == item, "every citation has a reference and every reference is cited", str(cite ^ item) if cite ^ item else f"{len(item)}")

# ---- 3. report tables against the data
print("\n== Report tables made per bowler")
Z = pd.DataFrame({k: (M[k] - m) / s for k, (m, s) in REF.items()}).groupby(M.bowler).mean(); rows = wrong = 0
for l in read("report/tables/per_bowler_z.tex").splitlines():
    c = [x.strip() for x in l.replace("\\\\", "").split("&")]
    if c[0] in Z.index: rows += 1; wrong += (abs(np.array([float(re.sub(r"[^\d.+-]", "", x)) for x in c[1:]]) - Z.loc[c[0]].values) > .0051).any()
say(rows == 24 and not wrong, "deviation of each bowler", f"{rows} rows, {wrong} wrong")
K = T.groupby("bowler").front_leg_class.agg(lambda s: (s.value_counts().index[0], f"{s.value_counts().iloc[0]}/{len(s)}")); rows = wrong = 0
for l in read("report/tables/technique_per_bowler.tex").splitlines():
    c = [x.strip() for x in l.replace("\\\\", "").split("&")]
    if c[0] in K.index: rows += 1; wrong += (c[1].lower(), c[2]) != K[c[0]]
say(rows == 24 and not wrong, "front-leg class of each bowler", f"{rows} rows, {wrong} wrong")

# ---- 4. the same results in every document
print("\n== The same numbers in every document")
from pptx import Presentation
def slides(p):
    o = []
    for s in Presentation(p).slides:
        for h in s.shapes:
            if h.has_text_frame: o.append(h.text_frame.text)
            if h.has_table: o += [" | ".join(c.text for c in r.cells) for r in h.table.rows]
        if s.has_notes_slide: o.append(s.notes_slide.notes_text_frame.text)
    return "\n".join(o)
R = read("report/report.tex") + "".join(read(f) for f in glob.glob("report/tables/*.tex"))
D = {"paper": read("paper/paper.tex"), "report": R, "slides": slides("presentation/Delivery_Stride_Presentation.pptx"), "README": read("README.md")}
deck = glob.glob("work/online_deck/project/slides/*.html")
if deck: D["online slides (local copy)"] = "\n".join(re.sub(r"<[^>]+>", " ", read(f)) for f in deck)
D = {k: flat(v).replace("{,}", ",").replace("\\", "") for k, v in D.items()}
def hit(f, e):
    a = (f[f"pred_{e}"] - f[f"true_{e}"]).abs(); return f"{100 * (a <= 3).mean():.1f}"
F, E, V = pd.read_csv("data/events_forest.csv"), pd.read_csv("data/events_foot.csv"), pd.read_csv("data/runs_events.csv")
one, pic = E[E.model == "heel_toe, one out"], E[E.model == "heel_toe + pictures, one out"]; h6, p6 = (E[E.model == m] for m in ("heel_toe, six groups", "heel_toe + pictures, six groups"))
main = {"release, forest": hit(F, "release"), "FFC, forest": hit(F, "ffc"), "BFC, forest": hit(F, "bfc")}
feet = {"BFC, heel and toe": hit(one, "bfc"), "FFC, heel and toe": hit(one, "ffc"), "release, heel and toe": hit(one, "release"), "BFC, pictures": hit(pic, "bfc"), "BFC, six groups": hit(h6, "bfc"), "BFC, six groups, pictures": hit(p6, "bfc")}
need = {k: {**main, **feet} for k in D}; need["README"] = feet
need["online slides (local copy)"] = {**main, **{k: v for k, v in feet.items() if "six" not in k}}
for k in D:
    miss = [f"{n} {v}" for n, v in need[k].items() if v not in D[k]]; say(not miss, f"{k}: main results present", "missing: " + ", ".join(miss) if miss else f"{len(need[k])}")
# any decimal number that is neither in the paper nor known from another checked place
known = {"report": {"0.35", "0.69", "0.80", "0.90", "1.58", "2.95", "3.03", "3.43", "6.26", "12.5", "14.9", "15.5", "186.2"},    # per-bowler ranges (checked from the data), thesis value
         "README": {"0.76", "1.06", "3.13", "4.4", "6.3", "8.8"}, "slides": {"17.6"}, "online slides (local copy)": {"17.6"}}   # mean errors, hand-run browser test, 17.61 rounded
num = lambda s: set(re.findall(r"(?<![\d.])\d+\.\d+(?![\d.]*\d)", s))
for k in D:
    if k == "paper": continue
    s = re.sub(r"includegraphics\[[^]]*\]|setlength\S*|doi:?\S*|begin\{thebib.*", "", D[k])
    s = re.sub(r"caption\{Each bowler's mean.*?end\{table\}", "", s)
    extra = sorted(num(s) - num(D["paper"]) - known.get(k, set())); say(not extra, f"{k}: no number the paper does not have", ", ".join(extra))
for e, pat in (("release", r"([\d.]+) frames \(([\d.]+) ms\) for ball release"), ("ffc", r"release, ([\d.]+) frames \(([\d.]+) ms\)"), ("bfc", r"and ([\d.]+) frames \(([\d.]+) ms\) for back")):
    a = (one[f"pred_{e}"] - one[f"true_{e}"]).abs().groupby(one.seed).mean().mean(); sent(f"README mean error, {e}", pat, [a, a / .12], D["README"])
for w in ("304", "290 clips", "25 bowlers", "267 deliveries", "268 deliveries", "79.6", "79.9", "61.3"):
    w_in = [k for k in D if re.search(r"(?<![\d.])" + re.escape(w) + r"(?!\d)", D[k])]; say(not w_in, f"old value '{w}' is gone", ", ".join(w_in))

# ---- 5. people: nobody outside bowlers.csv is named
print("\n== Names")
out = {d for d in os.listdir("videos") if os.path.isdir("videos/" + d) and not d.startswith("_")} - who if os.path.isdir("videos") else set()
tracked = [f for f in run(["git", "ls-files"])[1].splitlines() if os.path.exists(f)]
ids = {os.path.splitext(f)[0].encode().lower() for d in out for f in os.listdir("videos/" + d)}; keys = {o.encode().lower() for o in out} | ids
blob = {f: open(f, "rb").read().lower() for f in tracked}
blob.update({f + " (text)": text(f).encode().lower() for f in tracked if f.endswith(".pdf")}); blob["slides (text)"] = D["slides"].encode().lower()
assert any(b"srijay" in b for b in blob.values()), "the name search itself does not work"
say(not [f for f, b in blob.items() if any(k in b for k in keys)], "no tracked file names anyone who is not in bowlers.csv", f"{len(blob)} files read")
say(not [f for f in tracked if f.startswith(("videos/", "work/", "Papers/", "for_")) or f.endswith((".mp4", ".mov"))], "no video or private folder is tracked")
pt = text("paper/paper.pdf").lower(); say(not [b for b in who - {"Parthasaradhi"} if re.search(r"\b" + b.lower() + r"\b", pt) and b != "Ram"], "the paper names no bowler")
priv = [p for p in glob.glob("work/**/*", recursive=True) + glob.glob("experiments/*/*") + glob.glob("review/*") if os.path.isfile(p) and p.endswith((".csv", ".py", ".json", ".txt", ".md", ".log", ".tex"))]
left = [p for p in priv if any(o.encode().lower() in open(p, "rb").read().lower() for o in out)]
say(not left, "private working files name nobody else either", "; ".join(left))

# ---- results of the slow parts
print("\n== Paper numbers, website port, PDF builds")
c, o = J["claims"].result(); att = [l for l in o.splitlines() if "ATTACK" in l and "0 ATTACK" not in l]; last = o.strip().splitlines()[-1]
say(c == 0 and not att and "checks, 0 ATTACK" in last, "check_claims.py", last if not att else "\n         ".join(att))
c, o = J["port"].result(); say(c == 0 and "ALL MATCH" in o, "website port gives Python's results on six clips")
for k, pdf in (("paper", "paper/paper.pdf"), ("report", "report/DS_Report.pdf")):
    log, tx = J[k].result(); e = re.findall(r"^! .*|.*undefined.*|.*multiply.*", log, re.M); say(not e, f"{k} builds without errors", "; ".join(e[:3]) or re.search(r"\((\d+ pages)", log).group(1))
    say(flat(tx) == flat(text(pdf)), f"{pdf} is up to date with its source")
if "--online" in sys.argv:
    print("\n== Live website"); res = list(pool.map(live, [f for f in tracked if f.startswith("docs/")])); no = [f"{f}: {r}" for f, r in res if r is not True]
    say(not no, "live files are identical to the last commit", "; ".join(no) or f"{len(res)} files")
print("\n== Git (for information)"); print(run(["git", "status", "-sb"])[1].strip())
pool.shutdown(); shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{good} ok, {len(bad)} PROBLEM, {time.time() - t0:.0f} s"); [print("  -", b) for b in bad]; sys.exit(len(bad))
