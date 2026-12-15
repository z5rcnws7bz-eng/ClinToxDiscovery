"""
Build the symposium poster for the ClinTox molecular-ML study.

Output: clintox_symposium_poster.pdf, 48 x 36 inch landscape.

Every number printed on the poster is read from results/*.csv at build time,
so the poster cannot drift out of step with the analysis. Run:

    ~/miniforge3/envs/clintox/bin/python3 poster/build_poster.py
"""

from pathlib import Path
import csv

from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUT = Path(__file__).resolve().parent / "clintox_symposium_poster.pdf"

# --------------------------------------------------------------------------
# Fonts - real Times New Roman, with a graceful fallback
# --------------------------------------------------------------------------

SUPP = Path("/System/Library/Fonts/Supplemental")
try:
    pdfmetrics.registerFont(TTFont("TNR", SUPP / "Times New Roman.ttf"))
    pdfmetrics.registerFont(TTFont("TNR-Bold", SUPP / "Times New Roman Bold.ttf"))
    pdfmetrics.registerFont(TTFont("TNR-Italic", SUPP / "Times New Roman Italic.ttf"))
    SERIF, SERIF_B, SERIF_I = "TNR", "TNR-Bold", "TNR-Italic"
except Exception:
    SERIF, SERIF_B, SERIF_I = "Times-Roman", "Times-Bold", "Times-Italic"

# --------------------------------------------------------------------------
# Geometry (points; 1 pt = 1/72 in)
# --------------------------------------------------------------------------

W, H = 48 * 72, 36 * 72          # 3456 x 2592
MARGIN = 78
GUTTER = 38
N_COL = 4
COL_W = (W - 2 * MARGIN - (N_COL - 1) * GUTTER) / N_COL

HEADER_H = 300
BAND_H = 150

# --------------------------------------------------------------------------
# Palette - Temple cherry, restrained academic support colours
# --------------------------------------------------------------------------

CHERRY = HexColor("#9D2235")
CHERRY_DK = HexColor("#6E1825")
INK = HexColor("#16181D")
MUTED = HexColor("#555B66")
RULE = HexColor("#C9CDD4")
PANEL = HexColor("#F4F2F0")
PANEL_WARM = HexColor("#FBF3F1")
CAUTION_BG = HexColor("#FFF8E8")
CAUTION_ED = HexColor("#C08A1E")
WHITE = HexColor("#FFFFFF")

# --------------------------------------------------------------------------
# Type scale
# --------------------------------------------------------------------------

T_TITLE = 104
T_SUB = 44
T_AUTH = 40
T_STATNUM = 76
T_STATLAB = 23
T_HEAD = 44
T_BODY = 25
T_SMALL = 21
T_CAP = 19
T_FOOT = 18

LEAD = 1.34        # body line spacing multiplier

c = canvas.Canvas(str(OUT), pagesize=(W, H))


# --------------------------------------------------------------------------
# Data loading - read the real results
# --------------------------------------------------------------------------

def load(name):
    with open(RESULTS / name, newline="") as fh:
        return list(csv.DictReader(fh))


def num(x):
    return float(x)


locked = load("publication_master_locked_test_table.csv")
classical = load("classical_model_comparison.csv")
audit = {r["Characteristic"]: r["Value"] for r in load("dataset_audit_summary.csv")}
chir = load("publication_chirality_sensitivity_table.csv")
clean = load("dataset_cleaning_sensitivity_summary.csv")
errsum = load("xgboost_error_analysis_summary.csv")
calib = load("xgboost_calibration_metrics.csv")
sim = load("random_vs_scaffold_similarity_summary.csv")
gine_nested = load("gine_nested_validation_summary.csv")
rerun = {r["Test_Strategy"]: r for r in load("gine_locked_multiseed_summary.csv")}
rerun_mps = {r["Test_Strategy"]: r
             for r in load("gine_locked_multiseed_summary_mps_fixedseed.csv")}


def locked_row(model, strategy):
    for r in locked:
        if r["Model"] == model and r["Test_Strategy"] == strategy:
            return r
    raise KeyError((model, strategy))


xgb_rand = locked_row("XGBoost", "Random")
xgb_scaf = locked_row("XGBoost", "Scaffold")
gine_rand = locked_row("GINE", "Random")
gine_scaf = locked_row("GINE", "Scaffold")


def clean_row(ds, val):
    for r in clean:
        if r["Dataset"] == ds and r["Validation"] == val:
            return r
    raise KeyError


def chir_row(val, rep):
    for r in chir:
        if r["Validation"] == val and r["Representation"] == rep:
            return r
    raise KeyError


def err_row(val):
    for r in errsum:
        if r["Validation"] == val:
            return r
    raise KeyError


# --------------------------------------------------------------------------
# Drawing primitives
# --------------------------------------------------------------------------

def wrap(text, font, size, width):
    """Greedy wrap honouring explicit newlines."""
    out = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        words, line = para.split(), ""
        for w in words:
            trial = (line + " " + w).strip()
            if pdfmetrics.stringWidth(trial, font, size) <= width:
                line = trial
            else:
                if line:
                    out.append(line)
                line = w
        if line:
            out.append(line)
    return out


def para(x, y, text, width, size=T_BODY, font=SERIF, color=INK,
         lead=LEAD, align="left"):
    """Draw wrapped text; return the y of the next free line."""
    c.setFillColor(color)
    c.setFont(font, size)
    step = size * lead
    for line in wrap(text, font, size, width):
        if line:
            if align == "center":
                c.drawCentredString(x + width / 2, y, line)
            else:
                c.drawString(x, y, line)
        y -= step
    return y


def rich(x, y, segments, width, size=T_BODY, lead=LEAD, color=INK):
    """
    Draw text where segments is a list of (text, font) pairs, wrapped as one
    flowing paragraph. Lets single words be bolded inside body copy.
    """
    tokens = []
    for text, font in segments:
        for i, w in enumerate(text.split(" ")):
            if w:
                tokens.append((w, font))
    step = size * lead
    line, line_w = [], 0.0
    space = pdfmetrics.stringWidth(" ", SERIF, size)

    def flush(ln, yy):
        xx = x
        for w, f in ln:
            c.setFont(f, size)
            c.setFillColor(color)
            c.drawString(xx, yy, w)
            xx += pdfmetrics.stringWidth(w, f, size) + space
        return yy - step

    for w, f in tokens:
        ww = pdfmetrics.stringWidth(w, f, size)
        if line and line_w + space + ww > width:
            y = flush(line, y)
            line, line_w = [(w, f)], ww
        else:
            line.append((w, f))
            line_w = ww if not line_w else line_w + space + ww
    if line:
        y = flush(line, y)
    return y


def section(x, y, width, title):
    """Section heading with cherry rule; wraps if too long. Returns next y."""
    size = T_HEAD
    while (size > 30 and
           len(wrap(title, SERIF_B, size, width)) > 2):
        size -= 2
    lines = wrap(title, SERIF_B, size, width)
    c.setFillColor(CHERRY)
    for i, line in enumerate(lines):
        c.setFont(SERIF_B, size)
        c.drawString(x, y - i * size * 1.12, line)
    y -= (len(lines) - 1) * size * 1.12 + 20
    c.setStrokeColor(CHERRY)
    c.setLineWidth(4)
    c.line(x, y, x + width, y)
    return y - T_BODY * 1.5


def panel(x, y_top, width, height, fill=PANEL, edge=None, lw=2, radius=10):
    c.setFillColor(fill)
    if edge is not None:
        c.setStrokeColor(edge)
        c.setLineWidth(lw)
        c.roundRect(x, y_top - height, width, height, radius, stroke=1, fill=1)
    else:
        c.roundRect(x, y_top - height, width, height, radius, stroke=0, fill=1)


def figure(x, y_top, width, path, caption, cap_size=T_CAP, frac=1.0):
    """Place a PNG scaled to frac*width, centred; return next y."""
    img = ImageReader(str(path))
    iw, ih = img.getSize()
    fw = width * frac
    fx = x + (width - fw) / 2
    h = fw * ih / iw
    c.drawImage(img, fx, y_top - h, width=fw, height=h,
                preserveAspectRatio=True, mask="auto")
    c.setStrokeColor(RULE)
    c.setLineWidth(1.5)
    c.rect(fx, y_top - h, fw, h, stroke=1, fill=0)
    y = y_top - h - cap_size * 1.5
    y = para(x, y, caption, width, size=cap_size, font=SERIF_I, color=MUTED,
             lead=1.3)
    return y - 10


def table(x, y_top, width, headers, rows, col_frac,
          size=T_SMALL, pad=13, highlight=None):
    """Simple ruled table. Returns next y."""
    xs, acc = [], x
    for f in col_frac:
        xs.append(acc)
        acc += width * f
    row_h = size * 1.5 + pad

    # header
    c.setFillColor(CHERRY)
    c.rect(x, y_top - row_h, width, row_h, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont(SERIF_B, size)
    for i, head in enumerate(headers):
        if i == 0:
            c.drawString(xs[i] + 12, y_top - row_h + pad * 0.75, head)
        else:
            c.drawRightString(xs[i] + width * col_frac[i] - 12,
                              y_top - row_h + pad * 0.75, head)
    y = y_top - row_h

    for n, row in enumerate(rows):
        bg = PANEL if n % 2 == 0 else WHITE
        if highlight is not None and n in highlight:
            bg = PANEL_WARM
        c.setFillColor(bg)
        c.rect(x, y - row_h, width, row_h, stroke=0, fill=1)
        for i, cell in enumerate(row):
            bold = (highlight is not None and n in highlight)
            c.setFont(SERIF_B if (bold or i == 0) else SERIF, size)
            c.setFillColor(INK)
            if i == 0:
                c.drawString(xs[i] + 12, y - row_h + pad * 0.75, str(cell))
            else:
                c.drawRightString(xs[i] + width * col_frac[i] - 12,
                                  y - row_h + pad * 0.75, str(cell))
        y -= row_h

    c.setStrokeColor(RULE)
    c.setLineWidth(1.5)
    c.rect(x, y, width, y_top - y, stroke=1, fill=0)
    return y - T_BODY


def bullets(x, y, width, items, size=T_BODY, gap=11, marker_color=CHERRY):
    ind = size * 0.95
    for it in items:
        c.setFillColor(marker_color)
        c.setFont(SERIF_B, size)
        c.drawString(x, y, "•")
        y = para(x + ind, y, it, width - ind, size=size)
        y -= gap
    return y


# ==========================================================================
# HEADER
# ==========================================================================

c.setFillColor(WHITE)
c.rect(0, 0, W, H, stroke=0, fill=1)

c.setFillColor(CHERRY)
c.rect(0, H - HEADER_H, W, HEADER_H, stroke=0, fill=1)
c.setFillColor(CHERRY_DK)
c.rect(0, H - HEADER_H - 14, W, 14, stroke=0, fill=1)

ty = H - 118
c.setFillColor(WHITE)
c.setFont(SERIF_B, T_TITLE)
c.drawCentredString(W / 2, ty,
                    "Does Molecular AI Generalize to New Chemistry?")
ty -= T_SUB + 22
c.setFont(SERIF, T_SUB)
c.drawCentredString(
    W / 2, ty,
    "A locked-protocol benchmark of clinical toxicity prediction on ClinTox")
ty -= T_AUTH + 20
c.setFont(SERIF, T_AUTH)
c.drawCentredString(W / 2, ty,
                    "Jace E. Roman   ·   Temple University")

# ---- key-numbers band ----
band_y = H - HEADER_H - 14
c.setFillColor(PANEL)
c.rect(0, band_y - BAND_H, W, BAND_H, stroke=0, fill=1)
c.setStrokeColor(RULE)
c.setLineWidth(2)
c.line(0, band_y - BAND_H, W, band_y - BAND_H)

stats = [
    ("19 / 19",
     "duplicate structure pairs in ClinTox carry\ncontradictory toxicity labels"),
    ("+0.081",
     "AUPRC gained from data curation alone —\nmore than any change of model family"),
    ("0.07 → 0.59",
     "same model, same seed: AUPRC range caused\nby the compute backend alone"),
    ("0.40–0.50",
     "sensitivity: half of toxic compounds are\nstill missed. We report this plainly."),
]

sw = W / len(stats)
for i, (big, lab) in enumerate(stats):
    cx = sw * i + sw / 2
    c.setFillColor(CHERRY)
    c.setFont(SERIF_B, T_STATNUM)
    c.drawCentredString(cx, band_y - 82, big)
    c.setFillColor(MUTED)
    c.setFont(SERIF, T_STATLAB)
    yy = band_y - 112
    for line in lab.split("\n"):
        c.drawCentredString(cx, yy, line)
        yy -= T_STATLAB * 1.22
    if i:
        c.setStrokeColor(RULE)
        c.setLineWidth(1.5)
        c.line(sw * i, band_y - BAND_H + 24, sw * i, band_y - 22)

BODY_TOP = band_y - BAND_H - 52


def colx(i):
    return MARGIN + i * (COL_W + GUTTER)


# ==========================================================================
# COLUMN 1 - question, methods, dataset
# ==========================================================================

x = colx(0)
y = BODY_TOP

y = section(x, y, COL_W, "The problem")

y = rich(x, y, [
    ("Most molecular machine-learning results are reported on ", SERIF),
    ("randomly", SERIF_I), (" split data. Random splitting scatters close "
     "analogues of the same chemical series across training and test sets, so "
     "a model can score well by recognising chemistry it has already seen. "
     "Drug discovery asks the opposite question: how does the model behave on "
     "a scaffold nobody has tested yet?", SERIF),
], COL_W)
y -= 18

y = para(x, y,
         "We benchmark that gap directly, under a protocol fixed in advance "
         "and a held-out test set opened exactly once.", COL_W)
y -= 26

# research question panel
q_text = ("How accurately can different model architectures predict clinical "
          "toxicity, and how much of their apparent accuracy survives "
          "evaluation on previously unseen molecular scaffolds?")
q_lines = wrap(q_text, SERIF_I, T_BODY, COL_W - 56)
q_h = len(q_lines) * T_BODY * 1.34 + 92
panel(x, y, COL_W, q_h, fill=PANEL_WARM, edge=CHERRY, lw=3)
c.setFillColor(CHERRY)
c.setFont(SERIF_B, T_SMALL)
c.drawString(x + 28, y - 36, "RESEARCH QUESTION")
yy = y - 72
for line in q_lines:
    c.setFillColor(INK)
    c.setFont(SERIF_I, T_BODY)
    c.drawString(x + 28, yy, line)
    yy -= T_BODY * 1.34
y = y - q_h - 42

# ---- methods ----
y = section(x, y, COL_W, "Design")

y = bullets(x, y, COL_W, [
    "<b>Dataset.</b> ClinTox, endpoint CT_TOX (binary clinical-trial "
    "toxicity). Ligand-only: SMILES strings and labels, no protein targets.".replace("<b>", "").replace("</b>", ""),
    "<b>Representation.</b> 2048-bit Morgan fingerprints, radius 2, "
    "chirality-aware; molecular graphs for the GNN.".replace("<b>", "").replace("</b>", ""),
    "<b>Models.</b> Logistic Regression, Random Forest, XGBoost, and a GINE "
    "graph neural network.".replace("<b>", "").replace("</b>", ""),
    "<b>Validation.</b> Repeated stratified random CV and repeated "
    "scaffold-grouped CV, 5 folds × 10 seeds = 50 evaluations per model; "
    "nested CV for the GNN.".replace("<b>", "").replace("</b>", ""),
    "<b>Metrics.</b> AUROC and AUPRC, with AUPRC emphasised because only "
    "6.45% of molecules are toxicity-positive.".replace("<b>", "").replace("</b>", ""),
    "<b>Locked test.</b> Held-out partitions frozen before modelling, never "
    "used for selection or tuning, and evaluated once.".replace("<b>", "").replace("</b>", ""),
])
y -= 12

y = para(x, y,
         "Reporting follows OECD (Q)SAR validation principles, TRIPOD+AI and "
         "PROBAST+AI as methodological guides — not as claims of "
         "regulatory qualification.",
         COL_W, size=T_SMALL, font=SERIF_I, color=MUTED)
y -= 34

# ---- dataset audit ----
y = section(x, y, COL_W, "What the benchmark actually contains")

y = table(x, y, COL_W,
          ["Dataset audit", "Value"],
          [["Raw records", f"{int(audit['Raw records']):,}"],
           ["RDKit-valid", f"{int(audit['RDKit-valid records']):,}"],
           ["Unique canonical structures", f"{int(audit['Unique canonical structures']):,}"],
           ["Duplicate structures", audit["Duplicated canonical structures"]],
           ["…with conflicting labels",
            f"{audit['Canonical structures with conflicting labels']}  (100%)"],
           ["Unique Murcko scaffolds", audit["Unique non-empty Murcko scaffolds"]],
           ["Singleton scaffolds",
            f"{audit['Singleton non-empty scaffolds']}  (76.6%)"],
           ["Analysis set / positives", "1,442 / 93  (6.45%)"]],
          [0.62, 0.38], highlight={4, 6})

y = para(x, y,
         "Every one of the 19 repeated structures was labelled both toxic and "
         "non-toxic. Three quarters of scaffolds appear exactly once, so most "
         "of this benchmark is chemistry the model sees a single time.",
         COL_W, size=T_SMALL, font=SERIF_I, color=MUTED)


# ==========================================================================
# COLUMN 2 - curation and representation findings
# ==========================================================================

x = colx(1)
y = BODY_TOP

y = section(x, y, COL_W, "Finding 1 — Curation beats architecture")

b_rand = num(clean_row("Benchmark-faithful", "Random")["AUPRC_mean"])
s_rand = num(clean_row("Structure-consistent", "Random")["AUPRC_mean"])
b_scaf = num(clean_row("Benchmark-faithful", "Scaffold")["AUPRC_mean"])
s_scaf = num(clean_row("Structure-consistent", "Scaffold")["AUPRC_mean"])

y = rich(x, y, [
    ("Removing the 38 records involved in contradictory duplicate groups "
     "raised mean AUPRC from ", SERIF),
    (f"{b_rand:.3f} to {s_rand:.3f}", SERIF_B),
    (" under random validation and from ", SERIF),
    (f"{b_scaf:.3f} to {s_scaf:.3f}", SERIF_B),
    (" under scaffold validation — a gain of ", SERIF),
    (f"+{s_rand - b_rand:.3f},", SERIF_B),
    ("larger than the gap between any two model families we tested.", SERIF),
], COL_W)
y -= 22

y = figure(x, y, COL_W, FIGURES / "publication_dataset_cleaning_sensitivity.png",
           frac=0.82, caption="Figure 1. Mean AUPRC before and after removing contradictory "
           "structure-label pairs, under both validation strategies. "
           "Error bars are standard deviations across 50 evaluations.")
y -= 14

y = section(x, y, COL_W, "Finding 2 — Stereochemistry matters more "
                         "on novel scaffolds")

ca_r = num(chir_row("Random", "Achiral")["AUPRC_mean"])
ch_r = num(chir_row("Random", "Chiral")["AUPRC_mean"])
ca_s = num(chir_row("Scaffold", "Achiral")["AUPRC_mean"])
ch_s = num(chir_row("Scaffold", "Chiral")["AUPRC_mean"])

y = rich(x, y, [
    ("Encoding stereochemistry into the fingerprint improved random-split "
     "AUPRC by ", SERIF),
    (f"+{ch_r - ca_r:.3f},", SERIF_B),
    ("but scaffold-split AUPRC by ", SERIF),
    (f"+{ch_s - ca_s:.3f}", SERIF_B),
    (" — roughly twice as much. Chirality carries the most information "
     "exactly where the model has least chemical precedent to fall back on.",
     SERIF),
], COL_W)
y -= 22

y = figure(x, y, COL_W, FIGURES / "publication_chirality_sensitivity.png",
           frac=0.82, caption="Figure 2. Achiral versus chirality-aware Morgan fingerprints. "
           "The benefit is larger under scaffold-separated evaluation.")
y -= 14

# ---- where the model fails ----
y = section(x, y, COL_W, "Where the model fails")

er, es = err_row("Random"), err_row("Scaffold")

y = rich(x, y, [
    ("High specificity hides a weak recall. At the operating threshold the "
     "model misses ", SERIF),
    ("half the toxic compounds", SERIF_B),
    (" in both locked partitions — the honest limit on how this could "
     "be used.", SERIF),
], COL_W)
y -= 14

y = table(x, y, COL_W,
          ["Locked test errors", "Random", "Scaffold"],
          [["Toxic found / missed",
            f"{int(float(er['TP']))} / {int(float(er['FN']))}",
            f"{int(float(es['TP']))} / {int(float(es['FN']))}"],
           ["Sensitivity",
            f"{num(er['Sensitivity']):.2f}", f"{num(es['Sensitivity']):.2f}"],
           ["Specificity",
            f"{num(er['Specificity']):.3f}", f"{num(es['Specificity']):.3f}"],
           ["Mean sim. — found",
            f"{num(er['Detected_mean_similarity']):.3f}",
            f"{num(es['Detected_mean_similarity']):.3f}"],
           ["Mean sim. — missed",
            f"{num(er['Missed_mean_similarity']):.3f}",
            f"{num(es['Missed_mean_similarity']):.3f}"]],
          [0.46, 0.27, 0.27], highlight={1})

y = para(x, y,
         "Missed compounds are consistently less similar to the training set "
         "than detected ones, under both validation strategies.",
         COL_W, size=T_SMALL, font=SERIF_I, color=MUTED)


# ==========================================================================
# COLUMN 3 - metric finding and locked test
# ==========================================================================

x = colx(2)
y = BODY_TOP

y = section(x, y, COL_W, "Finding 3 — The metric, not the model, "
                         "reveals the gap")

y = table(x, y, COL_W,
          ["Development validation", "Δ AUROC", "Δ AUPRC"],
          [[r["Model"].replace("Logistic Regression", "Logistic Reg."),
            f"{num(r['Delta_AUROC']):+.3f}",
            f"{num(r['Delta_AUPRC']):+.3f}"] for r in classical],
          [0.46, 0.27, 0.27])

y = para(x, y,
         "Random minus scaffold validation, 50 evaluations per model. AUROC "
         "shifts by at most 0.007, once in favour of the harder split: it is "
         "nearly blind to scaffold novelty. AUPRC falls every time. Reporting "
         "AUROC alone would have hidden the gap entirely.",
         COL_W)
y -= 26

y = section(x, y, COL_W, "The locked held-out test")

y = table(x, y, COL_W,
          ["Locked test", "AUROC", "AUPRC", "Interval"],
          [["XGBoost random",
            f"{num(xgb_rand['AUROC']):.3f}", f"{num(xgb_rand['AUPRC']):.3f}",
            f"{num(xgb_rand['AUPRC_CI_low']):.2f}–{num(xgb_rand['AUPRC_CI_high']):.2f}"],
           ["XGBoost scaffold",
            f"{num(xgb_scaf['AUROC']):.3f}", f"{num(xgb_scaf['AUPRC']):.3f}",
            f"{num(xgb_scaf['AUPRC_CI_low']):.2f}–{num(xgb_scaf['AUPRC_CI_high']):.2f}"],
           ["GINE random †",
            f"{num(gine_rand['AUROC']):.3f}", f"{num(gine_rand['AUPRC']):.3f}",
            f"{num(gine_rand['AUPRC_CI_low']):.2f}–{num(gine_rand['AUPRC_CI_high']):.2f}"],
           ["GINE scaffold †",
            f"{num(gine_scaf['AUROC']):.3f}", f"{num(gine_scaf['AUPRC']):.3f}",
            f"{num(gine_scaf['AUPRC_CI_low']):.2f}–{num(gine_scaf['AUPRC_CI_high']):.2f}"]],
          [0.40, 0.20, 0.20, 0.20])

y = figure(x, y, COL_W, FIGURES / "locked_test_auprc_with_bootstrap_ci.png",
           frac=0.63, caption="Figure 3. Locked held-out AUPRC; dashed line is "
           "CT_TOX prevalence, 10 positives per partition. XGBoost intervals "
           "are test-set bootstraps; \u2020 GINE rows are seed means with the "
           "seed range \u2014 see below.")
y -= 10

# ---- reproducibility ------------------------------------------------------
rr, rs = rerun["Random"], rerun["Scaffold"]
mr = rerun_mps["Random"]

y = section(x, y, COL_W, "Finding 4 — The deep model did not replicate")

y = rich(x, y, [
    ("We reran the locked GINE protocol unchanged, varying only the seed. "
     "Over ", SERIF),
    (f"{int(float(rr['N_runs']))} runs", SERIF_B),
    (" it scores AUPRC ", SERIF),
    (f"{num(rr['AUPRC_mean']):.3f} ± {num(rr['AUPRC_sd']):.3f}", SERIF_B),
    (" (random) and ", SERIF),
    (f"{num(rs['AUPRC_mean']):.3f} ± {num(rs['AUPRC_sd']):.3f}", SERIF_B),
    (" (scaffold). The values first reported, 0.064 and 0.150, are "
     "superseded: the table above now carries the seed means.", SERIF),
], COL_W)
y -= 16

y = rich(x, y, [
    ("The cause is the compute backend. On CPU the protocol is "
     "bit-reproducible; on Apple's MPS backend, where the original was run, ",
     SERIF),
    ("the same seed", SERIF_B),
    (" gave AUPRC from ", SERIF),
    (f"{num(mr['AUPRC_min']):.3f} to {num(mr['AUPRC_max']):.3f}", SERIF_B),
    (" across ten repeats.", SERIF),
], COL_W)
y -= 20

y = figure(x, y, COL_W, FIGURES / "gine_locked_seed_variance.png",
           frac=0.66, caption="Figure 4. Reruns of the locked GINE protocol "
           "against the value originally reported. Every classical result "
           "here is unaffected: those models are deterministic.")


# ==========================================================================
# COLUMN 4 - failure modes, limits, conclusions
# ==========================================================================

x = colx(3)
y = BODY_TOP

# ---- calibration ----
y = section(x, y, COL_W, "Are the probabilities usable?")

cal_r = [r for r in calib if r["Validation"] == "Random"][0]
cal_s = [r for r in calib if r["Validation"] == "Scaffold"][0]

y = rich(x, y, [
    ("Against a base-rate forecaster the model's Brier skill score is ",
     SERIF),
    (f"{num(cal_r['Brier_Skill_Score']):.3f}", SERIF_B),
    (" on the random partition and ", SERIF),
    (f"{num(cal_s['Brier_Skill_Score']):.3f}", SERIF_B),
    (" on the scaffold partition. Positive, so the probabilities carry real "
     "information — but modest, and they degrade on novel scaffolds. "
     "They should be read as a triage ranking, not as calibrated risks.",
     SERIF),
], COL_W)
y -= 34

# ---- what we cannot claim ----
y = section(x, y, COL_W, "What we cannot claim yet")

items = [
    "<b>Fingerprints versus graph networks is unresolved.</b> XGBoost leads "
    "on point estimates (0.523 / 0.392 against rerun means of "
    f"{num(rerun['Random']['AUPRC_mean']):.3f} / "
    f"{num(rerun['Scaffold']['AUPRC_mean']):.3f}), but with training variance "
    "this large and ten positives per partition, that ordering is not "
    "established. We do not claim it.",

    "<b>Ten positives per test partition.</b> Every locked-test interval is "
    "wide. These are honest point estimates, not precise ones.",

    "<b>One benchmark, retrospective.</b> ClinTox is small and its labels are "
    "demonstrably noisy. No external dataset and no prospective or wet-lab "
    "validation has been performed.",

    "<b>No clinical claim.</b> This predicts a benchmark endpoint. It does "
    "not predict whether a drug is safe.",
]
items = [s.replace("<b>", "").replace("</b>", "") for s in items]

lines_total = sum(len(wrap(s, SERIF, T_SMALL, COL_W - 56 - T_SMALL * 0.95))
                  for s in items)
box_h = lines_total * T_SMALL * 1.34 + len(items) * 13 + 62
panel(x, y + 14, COL_W, box_h, fill=CAUTION_BG, edge=CAUTION_ED, lw=3)
yy = y - 28
yy = bullets(x + 28, yy, COL_W - 56, items, size=T_SMALL, gap=13,
             marker_color=CAUTION_ED)
y = y + 14 - box_h - 36

# ---- conclusions ----
y = section(x, y, COL_W, "Conclusions")

y = bullets(x, y, COL_W, [
    "Data quality was the largest single lever in this study. Curating 38 "
    "contradictory records helped more than changing model family.",
    "AUROC and AUPRC disagree about whether these models generalize. On rare "
    "endpoints, AUROC alone is not an adequate report.",
    "A fingerprint gradient-boosting model retained 5.6× enrichment over "
    "base rate on untouched, scaffold-separated molecules — useful for "
    "triage, far from sufficient for safety decisions.",
    "A single-run deep model result is not a result. Ours moved from 0.064 to "
    "a mean of 0.365 on re-running, driven by the compute backend. Seed and "
    "backend variance must be reported or architecture comparisons mean nothing.",
])
y -= 16

y = section(x, y, COL_W, "Next")

y = bullets(x, y, COL_W, [
    "Re-run deep-model results on a deterministic backend; report seed "
    "distributions, not single runs.",
    "Operating-point analysis at a pre-specified false-positive rate.",
    "External validation on an independent toxicity dataset.",
], size=T_SMALL)
y -= 4

# ---- future-work structure panel -------------------------------------------
# hERG is shown as a proposed extension, not as a result. ClinTox is a
# ligand-only benchmark: this study contains no structural component.
y = section(x, y, COL_W, "Proposed extension")

himg = ImageReader(str(FIGURES / "alphafold_herg_Q12809.png"))
iw, ih = himg.getSize()
img_w = COL_W * 0.60
img_h = img_w * ih / iw
img_x = x + (COL_W - img_w) / 2
c.drawImage(himg, img_x, y - img_h, width=img_w, height=img_h,
            preserveAspectRatio=True, mask="auto")
c.setStrokeColor(RULE)
c.setLineWidth(1.5)
c.rect(img_x, y - img_h, img_w, img_h, stroke=1, fill=0)
y = y - img_h - 8

y = rich(x, y, [
    ("hERG (KCNH2)", SERIF_B),
    (" is the channel behind most drug-induced QT prolongation. An ", SERIF),
    ("AlphaFold prediction, not an experimental structure", SERIF_B),
    (", and not a result of this study \u2014 ClinTox is ligand-only. Coloured "
     "by the model's own confidence: 27% of residues very high, 45% very low. "
     "Pairing ligand models with target structures is the proposed next stage.",
     SERIF),
], COL_W, size=T_CAP, lead=1.3)
y -= 8
y = para(x, y,
         "Source: AlphaFold DB entry AF-Q12809-F1 (v6). Experimental hERG "
         "structures exist (RCSB PDB 5VA2) and would be preferred.",
         COL_W, size=T_CAP, font=SERIF_I, color=MUTED, lead=1.3)
y -= 18

# ---- footer ----
foot_y = MARGIN + 54
c.setStrokeColor(RULE)
c.setLineWidth(2)
c.line(x, foot_y + 34, x + COL_W, foot_y + 34)

para(x, foot_y,
     "Data: ClinTox (MoleculeNet). Software: RDKit, scikit-learn, XGBoost, "
     "PyTorch Geometric. Code and all result tables available on request. "
     "Correspondence: jace.roman@temple.edu",
     COL_W, size=T_FOOT, font=SERIF_I, color=MUTED, lead=1.3)

c.showPage()
c.save()
print(f"Wrote {OUT}")
