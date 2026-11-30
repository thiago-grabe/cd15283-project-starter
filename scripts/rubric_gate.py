#!/usr/bin/env python3
"""Rubric gate for the executed project notebook (starter/project_starter.ipynb).

Checks every rubric line against the notebook's sources and saved outputs, plus execution hygiene, the
written recommendation (length, plain language, traceable numbers) and, optionally, determinism and an
independent recomputation from the raw CSV.

Usage, from the repository root with the project environment:
    python scripts/rubric_gate.py starter/project_starter.ipynb
    python scripts/rubric_gate.py starter/project_starter.ipynb --compare /tmp/run1.ipynb
    python scripts/rubric_gate.py starter/project_starter.ipynb --recompute data/revenue.csv
    python scripts/rubric_gate.py --commit-msg /tmp/commit_message.txt   # before committing
    python scripts/rubric_gate.py --commit HEAD                          # after committing

The commit checks enforce the repository rule that commits carry no AI attribution: no co-author trailers,
no "Generated with" lines, no mention of AI, Claude or Anthropic, and no AI author/committer identity.

Exits with status 1 if any check fails.
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PLOT_CELLS = ["load-data", "phase1-plot", "phase2-plot", "phase3-plot", "backtest-plot"]
RESULT_MARKDOWN = [
    "phase1-takeaways", "arima-best-md", "sarimax-best-md", "diag-md", "phase2d-takeaways", "phase3-takeaways",
    "autoarima-takeaways", "backtest-takeaways", "scenarios-takeaways", "comparison-md", "reliability-md",
]
TABLE_MODELS = ["Naive", "6MA", "12MA", "Trend", "ARIMA: ", "SARIMAX: ", "N-BEATS", "Chronos-2",
                "Darts ARIMA(2,1,1)", "Auto-ARIMA"]
TABLE_COLUMNS = ["Dec 2026 Point Forecast", "95% Lower", "95% Upper", "Gap vs $4.1M"]
MEMO_ALLOWED_NUMBERS = {4.1, 95.0, 18.0}  # the VP target, "95 out of 100", the VP's growth claim
BANNED_TERMS = [
    r"\bAIC\b", r"\bBIC\b", r"\bp[- ]?values?\b", r"ljung", r"jarque", r"\barima", r"sarima", r"n-?beats",
    r"chronos", r"\bdarts\b", r"\blags?\b", r"\blagged\b", r"residual", r"autocorrelat", r"stationar",
    r"differencing", r"quantile", r"\bRMSE\b", r"\bMAE\b", r"\bMAPE\b", r"hyperparameter", r"\bepochs?\b",
    r"\bdrift\b", r"regression", r"coefficient", r"\bparameters?\b", r"confidence interval",
    r"prediction interval", r"standard (error|deviation)", r"gaussian", r"convergen", r"\(\d,\s?\d,\s?\d\)",
    r"holdout", r"backtest", r"zero-shot", r"foundation model", r"neural", r"likelihood", r"\bsigma\b",
    r"variance", r"heteros", r"white noise", r"overfit",
]
COMMIT_FORBIDDEN = [  # (pattern, case-sensitive)
    (r"co-authored-by", False), (r"\bclaude\b", False), (r"anthropic", False), (r"\bAI\b", True),
    (r"artificial intelligence", False), (r"generated (with|by)", False), (r"\U0001F916", False),
    (r"chatgpt|openai|copilot|\bgpt\b|\bllm\b", False),
]
MONEY_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)\s?[MK]?")
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
DECIMAL_RE = re.compile(r"(?<![\d.$\w])(\d+\.\d{2,})(?![\d%\w])")
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


# ------------------------------------------------------------------------------------------------ notebook access
def load(path):
    nb = json.loads(Path(path).read_text())
    return nb, {c.get("id"): c for c in nb["cells"]}


def source(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def stdout(cell):
    """stdout streams plus text/plain of displayed objects (figures excluded)."""
    parts = []
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream" and o["name"] == "stdout":
            parts.append("".join(o["text"]))
        elif o["output_type"] in ("execute_result", "display_data") and "image/png" not in o["data"]:
            parts.append("".join(o["data"].get("text/plain", "")))
    return "".join(parts)


def stderr(cell):
    return "".join("".join(o["text"]) for o in cell.get("outputs", [])
                   if o["output_type"] == "stream" and o["name"] == "stderr")


def images(cell):
    return [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]


def markdown_text(cell):
    return source(cell).replace("\\$", "$")


def key_figures(cells):
    return json.loads(stdout(cells["key-figures"]))


def flatten_numbers(obj):
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        return [v for x in obj.values() for v in flatten_numbers(x)]
    if isinstance(obj, list):
        return [v for x in obj for v in flatten_numbers(x)]
    return []


def output_numbers(cells):
    values = set()
    for cell in cells.values():
        if cell["cell_type"] == "code":
            for tok in NUMBER_RE.findall(stdout(cell)):
                values.add(float(tok.replace(",", "")))
    return values


def claimed_numbers(text):
    """(token, value, tolerance) for money, percentages and multi-decimal numbers quoted in markdown."""
    claims = []
    for regex in (MONEY_RE, PCT_RE, DECIMAL_RE):
        for m in regex.finditer(text):
            tok = m.group(1).replace(",", "")
            decimals = len(tok.split(".")[1]) if "." in tok else 0
            claims.append((m.group(0).strip(), float(tok), 0.5 * 10 ** -decimals + 1e-9))
    return claims


def untraced(text, pool):
    return sorted({tok for tok, value, tol in claimed_numbers(text) if not any(abs(value - p) <= tol for p in pool)})


def word_count(text):
    text = re.sub(r"[#*|>`]", " ", text)
    return len(re.findall(r"[A-Za-z0-9$][\w$%.,'’/-]*", text))


def find(pattern, text, flags=0):
    return re.search(pattern, text, flags)


# ------------------------------------------------------------------------------------------------ checks
class Gate:
    def __init__(self):
        self.results = []

    def check(self, group, name, ok, detail=""):
        self.results.append((group, name, bool(ok), detail))

    def report(self):
        width = max(len(f"{g}  {n}") for g, n, _, _ in self.results)
        for group, name, ok, detail in self.results:
            print(f"{'PASS' if ok else 'FAIL'}  {f'{group}  {name}':<{width}}  {detail}")
        failed = [r for r in self.results if not r[2]]
        print(f"\n{len(self.results) - len(failed)}/{len(self.results)} checks passed")
        return not failed


def check_hygiene(nb, cells, gate):
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    every_source = "\n".join(source(c) for c in nb["cells"])
    gate.check("G3", "no TODO / NotImplementedError", not find(r"TODO|NotImplementedError", every_source))
    gate.check("G3", "no placeholders left", not find(r"PENDING-RESULTS|\[Write your recommendation|YOUR WRITTEN RECOMMENDATION",
                                                       every_source))
    ellipsis_cells = []
    for c in code_cells:
        tree = ast.parse(source(c))
        if any(isinstance(n, ast.Constant) and n.value is Ellipsis for n in ast.walk(tree)):
            ellipsis_cells.append(c.get("id"))
    gate.check("G3", "no `...` blanks in code", not ellipsis_cells, ", ".join(ellipsis_cells))
    counts = [c.get("execution_count") for c in code_cells]
    gate.check("G2", "all code cells executed in order 1..N", counts == list(range(1, len(code_cells) + 1)),
               f"{len(code_cells)} code cells")
    errors = [c.get("id") for c in code_cells if any(o["output_type"] == "error" for o in c.get("outputs", []))]
    gate.check("G2", "no error outputs", not errors, ", ".join(errors))
    noisy = [c.get("id") for c in code_cells if stderr(c).strip()]
    gate.check("G2", "no stderr output (warnings, tracebacks)", not noisy, ", ".join(noisy))
    expected_ids = set(PLOT_CELLS + RESULT_MARKDOWN + ["recommendation", "key-figures", "comparison-table"])
    gate.check("G3", "all expected cell ids present", expected_ids <= set(cells), ", ".join(sorted(expected_ids - set(cells))))


def check_phase1(cells, gate):
    src, out = source(cells["phase1-baselines"]), stdout(cells["phase1-baselines"])
    for var, call in [("naive_fc", r"naive_forecast\(revenue"), ("ma6_fc", r"moving_average_forecast\(revenue, window=6"),
                      ("ma12_fc", r"moving_average_forecast\(revenue, window=12"), ("trend_fc", r"trend_forecast\(revenue")]:
        gate.check("P1", f"variable {var} from the helper", find(rf"^{var}\s*=\s*{call}", src, re.M))
    lines = re.findall(r"^\s*(Naive|6MA|12MA|Trend)\s*: \$\d+\.\d\dM -> \$\d+\.\d\dM \(\d+\.\d%\) (?:below|above) target$", out, re.M)
    gate.check("P1", "printed gap vs $4.1M for all four baselines", sorted(lines) == sorted(["Naive", "6MA", "12MA", "Trend"]),
               "; ".join(lines))
    helper = source(cells["phase1-helpers"])
    gate.check("P1", "baseline plot with target line", len(images(cells["phase1-plot"])) == 1 and "axhline" in helper)


def check_phase2(cells, gate):
    split = stdout(cells["phase2-split"])
    gate.check("P2a", "split at Dec 2024 (48 train / 12 test months)",
               find(r"Train: 2021-01-01.*to 2024-12-01.*\(48 months\)", split) and
               find(r"Test:\s+2025-01-01.*to 2025-12-01.*\(12 months\)", split))

    orders = {}
    for cid in ["arima-211", "arima-alt", "arima-third"]:
        m = find(r"fit_sarimax\(train, order=\((\d), (\d), (\d)\)", source(cells[cid]))
        orders[cid] = m.groups() if m else None
        gate.check("P2a", f"{cid} fit on train and converged", m and "converged: True" in stdout(cells[cid]),
                   f"order={orders[cid]}")
    gate.check("P2a", "first ARIMA is ARIMA(2,1,1) with trend='c'",
               find(r"order=\(2, 1, 1\), trend='c'", source(cells["arima-211"])))
    gate.check("P2a", "three distinct (p,d,q) orders", len({o for o in orders.values() if o}) == 3)

    for family, compare_id, best_md_id, n_rows in [("ARIMA", "arima-compare", "arima-best-md", 3),
                                                   ("SARIMAX", "sarimax-compare", "sarimax-best-md", 2)]:
        out = stdout(cells[compare_id])
        rows = re.findall(r"^(\S.*?)\s+True\s+\d+\s+-?\d+\.\d\d\s+\$[\d,]+\s+\$[\d,]+$", out, re.M)
        gate.check("P2" + ("a" if family == "ARIMA" else "b"), f"{family}: AIC, MAE, RMSE for all models",
                   len(rows) == n_rows, f"{len(rows)} rows: {rows}")
        selected = find(rf"Selected best {family}: (.+)", out)
        md = markdown_text(cells[best_md_id])
        gate.check("P2" + ("a" if family == "ARIMA" else "b"), f"best {family} stated in markdown matches the code",
                   selected and f"Best {family} model: {selected.group(1).strip()}" in md,
                   selected.group(1).strip() if selected else "no selection printed")

    s1, s2 = source(cells["sarimax-1"]), source(cells["sarimax-2"])
    gate.check("P2b", "SARIMAX(1,1,1)(1,1,1,12) on train",
               find(r"fit_sarimax\(\s*train,\s*order=\(1, 1, 1\),\s*seasonal_order=\(1, 1, 1, 12\)", s1))
    gate.check("P2b", "second SARIMAX on train, converged",
               find(r"fit_sarimax\(\s*train,", s2) and "converged: True" in stdout(cells["sarimax-2"]))

    for cid in ["diag-arima", "diag-sarimax"]:
        out = stdout(cells[cid])
        gate.check("P2c", f"{cid}: Ljung-Box (lag 12) and Jarque-Bera p-values",
                   "lags=12" in source(cells[cid]) and find(r"Ljung-Box p-value \(lag 12\): \d\.\d{4}", out)
                   and find(r"Jarque-Bera p-value: \d\.\d{4}", out))

    for cid in ["refit-arima", "refit-sarimax"]:
        out = stdout(cells[cid])
        gate.check("P2d", f"{cid}: refit on all data, Dec 2026 forecast + 95% CI",
                   find(r"fit_sarimax\(\s*revenue,", source(cells[cid])) and find(r"Dec 2026: \$\d\.\d\dM", out)
                   and find(r"95% CI: \[\$\d\.\d\dM, \$\d\.\d\dM\]", out))
    prob = stdout(cells["prob-target"])
    gate.check("P2d", "probability of reaching $4.1M for both models",
               find(r"ARIMA:\s+\d+\.\d%", prob) and find(r"SARIMAX:\s+\d+\.\d%", prob))
    plot_src = source(cells["phase2-plot"])
    gate.check("P2d", "prediction-interval plot for both models",
               len(images(cells["phase2-plot"])) == 1 and plot_src.count("fill_between") == 2 and "axhline(y=VP_TARGET" in plot_src)


def check_phase3(cells, gate):
    gate.check("P3", "new split before 2025-01-01 (48 / 12)",
               "split_before(pd.Timestamp('2025-01-01'))" in source(cells["phase3-split"])
               and "Train: 48 months" in stdout(cells["phase3-split"]) and "Test: 12 months" in stdout(cells["phase3-split"]))
    nb_src, nb_out = source(cells["nbeats-fit"]), stdout(cells["nbeats-fit"])
    gate.check("P3", "N-BEATS with QuantileRegression fit on the training set",
               "NBEATSModel(" in nb_src and "likelihood=QuantileRegression(" in nb_src and "nbeats.fit(train_scaled" in nb_src
               and "scaler.fit_transform(train_ts32)" in nb_src)
    gate.check("P3", "N-BEATS test-set MAE and RMSE",
               find(r"N-BEATS Test MAE: \$[\d,]+", nb_out) and find(r"N-BEATS Test RMSE: \$[\d,]+", nb_out))
    fc_src, fc_out = source(cells["nbeats-2026"]), stdout(cells["nbeats-2026"])
    gate.check("P3", "N-BEATS 100-sample Dec 2026 forecast vs target",
               "num_samples=100" in fc_src and "series=ts_scaled" in fc_src and "FORECAST_END" in fc_src
               and find(r"median of 100 samples", fc_out) and find(r"(below|above) target", fc_out))
    ch_src, ch_out = source(cells["chronos"]), stdout(cells["chronos"])
    gate.check("P3", "Chronos-2 with 'amazon/chronos-bolt-small', fit on the training set",
               '"amazon/chronos-bolt-small"' in ch_src and "Chronos2Model(" in ch_src and "chronos.fit(train_ts32" in ch_src
               and "Chronos-2 checkpoint in use:" in ch_out)
    cf_src, cf_out = source(cells["chronos-forecast"]), stdout(cells["chronos-forecast"])
    gate.check("P3", "Chronos-2 Dec 2026 forecast vs target",
               "series=ts32" in cf_src and find(r"Chronos-2 Dec 2026: \$\d\.\d\dM.*(below|above) target", cf_out))
    da_src, da_out = source(cells["darts-arima"]), stdout(cells["darts-arima"])
    gate.check("P3", "Darts ARIMA(2,1,1) Dec 2026 forecast vs target",
               "DartsARIMA(p=2, d=1, q=1" in da_src and "series=ts" in da_src
               and find(r"Darts ARIMA\(2,1,1\) Dec 2026: \$\d\.\d\dM.*(below|above) target", da_out))
    p_src = source(cells["phase3-plot"])
    gate.check("P3", "plot of N-BEATS, Chronos-2, Darts ARIMA forecasts with the $4.1M line",
               len(images(cells["phase3-plot"])) == 1 and "axhline(y=VP_TARGET" in p_src
               and all(k in p_src for k in ['"Darts ARIMA(2,1,1)"', '"N-BEATS"', '"Chronos-2"']))


def check_standout(cells, gate):
    bt = stdout(cells["backtest"])
    gate.check("SO", "rolling-origin backtest over 7 origins, with 95% coverage",
               len(re.findall(r"^20\d\d-\d\d\s+\$", bt, re.M)) == 7 and "95% coverage" in bt
               and len(images(cells["backtest-plot"])) == 1)
    gate.check("SO", "auto-ARIMA compared with the manual models", find(r"Auto-ARIMA choice on .*: ARIMA\(", stdout(cells["autoarima"])))
    gate.check("SO", "scenarios incl. growth needed for $4.1M",
               find(r"Growth needed for \$4\.1M", stdout(cells["scenarios"])) and "P(December 2026 revenue >= level)" in stdout(cells["scenarios"]))
    est = stdout(cells["estimation-check"])
    gate.check("SO", "estimation check: helper reproduces the exact-likelihood reference",
               "fit_sarimax reproduces the reference" in est)


def check_phase4(cells, gate):
    cell = cells["comparison-table"]
    tables = [o for o in cell.get("outputs", []) if o["output_type"] == "display_data" and "text/html" in o["data"]]
    text = "".join(tables[0]["data"]["text/plain"]) if tables else ""
    gate.check("P4", "single comparison table displayed", len(tables) == 1)
    gate.check("P4", "table includes every method", all(m in text for m in TABLE_MODELS),
               ", ".join(m for m in TABLE_MODELS if m not in text))
    gate.check("P4", "table has point, 95% bounds and gap columns", all(c in text for c in TABLE_COLUMNS),
               ", ".join(c for c in TABLE_COLUMNS if c not in text))

    memo = markdown_text(cells["recommendation"])
    n_words = word_count(memo)
    gate.check("G4", "recommendation is 500-1000 words", 500 <= n_words <= 1000, f"{n_words} words")
    headings = [h.lower() for h in re.findall(r"^#+\s*(.+)$", memo, re.M)]
    for phrase in ["realistic range", "plan for instead of", "forecasting approach"]:
        gate.check("G4", f"memo heading answers '{phrase}'", any(phrase in h for h in headings))
    banned = sorted({m.group(0) for pattern in BANNED_TERMS for m in re.finditer(pattern, memo, re.I)})
    gate.check("G4", "memo free of technical jargon", not banned, ", ".join(banned))
    pool = set(flatten_numbers(key_figures(cells))) | MEMO_ALLOWED_NUMBERS
    missing = untraced(memo, pool)
    gate.check("G4", "every memo figure traceable to KEY_FIGURES", not missing, ", ".join(missing))

    out_pool = output_numbers(cells)
    for cid in RESULT_MARKDOWN:
        missing = untraced(markdown_text(cells[cid]), out_pool)
        gate.check("G4", f"{cid}: figures match printed outputs", not missing, ", ".join(missing))


def check_figures(cells, gate):
    counts = {cid: len(images(cells[cid])) for cid in PLOT_CELLS}
    gate.check("G3", "exactly one chart per plot cell (no duplicate renders)", all(v == 1 for v in counts.values()),
               ", ".join(f"{k}={v}" for k, v in counts.items()))


# ------------------------------------------------------------------------------------------------ G5 determinism
def compare_runs(cells, other_path, gate):
    _, other = load(other_path)
    diffs = [cid for cid, c in cells.items() if c["cell_type"] == "code"
             and (cid not in other or stdout(c) != stdout(other[cid]) or stderr(c) != stderr(other[cid]))]
    gate.check("G5", "identical text outputs across two fresh executions", not diffs, ", ".join(diffs))
    gate.check("G5", "identical KEY_FIGURES", key_figures(cells) == key_figures(other))
    same_images = sum(hashlib.sha256(i.encode()).digest() == hashlib.sha256(j.encode()).digest()
                      for cid in PLOT_CELLS for i, j in zip(images(cells[cid]), images(other[cid])))
    gate.check("G5", "identical charts", same_images == len(PLOT_CELLS), f"{same_images}/{len(PLOT_CELLS)} identical")


# ------------------------------------------------------------------------------------------------ G6 recomputation
def recompute(cells, csv_path, gate):
    """Independent re-implementation of the baseline and statsmodels results, compared with the notebook outputs."""
    import warnings

    import numpy as np
    import pandas as pd
    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    warnings.filterwarnings("ignore")
    target = 4_100_000
    y = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")["revenue"].asfreq("MS")
    train, test = y[:"2024-12-01"], y["2025-01-01":]

    t = np.arange(len(y))
    baselines = {"Naive": y.iloc[-1], "6MA": y.iloc[-6:].mean(), "12MA": y.iloc[-12:].mean(),
                 "Trend": np.polyval(np.polyfit(t, y.values, 1), len(y) + 11)}
    out = stdout(cells["phase1-baselines"])
    for name, value in baselines.items():
        m = find(rf"^\s*{name}\s*: \$(\d+\.\d\d)M -> \$\d+\.\d\dM \((\d+\.\d)%\)", out, re.M)
        ok = m and abs(float(m.group(1)) - value / 1e6) < 0.0051 and abs(float(m.group(2)) - abs(value - target) / target * 100) < 0.051
        gate.check("G6", f"baseline {name} Dec 2026", ok, f"recomputed ${value / 1e6:.4f}M")

    specs = {
        "ARIMA(2,1,1) + drift": ((2, 1, 1), (0, 0, 0, 0), "c"),
        "ARIMA(1,1,1) + drift": ((1, 1, 1), (0, 0, 0, 0), "c"),
        "ARIMA(0,1,1) + drift": ((0, 1, 1), (0, 0, 0, 0), "c"),
        "SARIMAX(1,1,1)(1,1,1,12)": ((1, 1, 1), (1, 1, 1, 12), None),
        "SARIMAX(0,1,1)(0,1,1,12)": ((0, 1, 1), (0, 1, 1, 12), None),
    }
    def mle_fit(series, order, sorder, trend):
        """Revenue in $M, variance profiled out, best converged of the default start and 4 seeded restarts."""
        model = SARIMAX(series / 1e6, order=order, seasonal_order=sorder, trend=trend, concentrate_scale=True)
        first = model.fit(disp=False, maxiter=500)
        runs = [first]
        arma = [i for i, name in enumerate(first.param_names) if name.startswith(("ar.", "ma."))]
        rng = np.random.default_rng(42)
        for _ in range(4):
            start = first.params.values.copy()
            start[arma] = rng.uniform(-0.95, 0.95, size=len(arma))
            try:
                runs.append(model.fit(start_params=start, disp=False, maxiter=500))
            except (ValueError, np.linalg.LinAlgError):
                continue
        ok = [r for r in runs if r.mle_retvals.get("converged") and np.isfinite(r.llf)]
        return max(ok or runs, key=lambda r: r.llf)

    tables = stdout(cells["arima-compare"]) + stdout(cells["sarimax-compare"])
    fits, scores = {}, {}
    for label, (order, sorder, trend) in specs.items():
        res = mle_fit(train, order, sorder, trend)
        err = test - res.get_forecast(len(test)).predicted_mean * 1e6
        test_mae, test_rmse = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))
        fits[label], scores[label] = res, (test_mae, test_rmse)
        m = find(re.escape(label) + r"\s+True\s+\d+\s+(-?\d+\.\d\d)\s+\$([\d,]+)\s+\$([\d,]+)", tables)
        ok = m and abs(float(m.group(1)) - res.aic) < 0.0051 and abs(float(m.group(2).replace(",", "")) - test_mae) < 0.51 \
            and abs(float(m.group(3).replace(",", "")) - test_rmse) < 0.51
        gate.check("G6", f"{label} AIC / MAE / RMSE", ok, f"AIC {res.aic:.2f}, MAE {test_mae:,.0f}, RMSE {test_rmse:,.0f}")

    best = {}
    for family, labels in [("ARIMA", list(specs)[:3]), ("SARIMAX", list(specs)[3:])]:
        best[family] = min(labels, key=lambda lab: scores[lab])
        printed = find(rf"Selected best {family}: (.+)", stdout(cells[f"{family.lower()}-compare"]))
        gate.check("G6", f"best {family} under the selection rule", printed and printed.group(1).strip() == best[family], best[family])

    for family, cid in [("ARIMA", "diag-arima"), ("SARIMAX", "diag-sarimax")]:
        res = fits[best[family]]
        resid = res.resid.iloc[res.loglikelihood_burn:]
        lb = acorr_ljungbox(resid, lags=[12])["lb_pvalue"].iloc[0]
        jb = stats.jarque_bera(resid).pvalue
        out = stdout(cells[cid])
        m_lb, m_jb = find(r"Ljung-Box p-value \(lag 12\): (\d\.\d{4})", out), find(r"Jarque-Bera p-value: (\d\.\d{4})", out)
        ok = m_lb and m_jb and abs(float(m_lb.group(1)) - lb) < 0.00051 and abs(float(m_jb.group(1)) - jb) < 0.00051
        gate.check("G6", f"{family} residual diagnostics", ok, f"LB {lb:.4f}, JB {jb:.4f}")

    probs = stdout(cells["prob-target"])
    for family, cid in [("ARIMA", "refit-arima"), ("SARIMAX", "refit-sarimax")]:
        order, sorder, trend = specs[best[family]]
        fc = mle_fit(y, order, sorder, trend).get_forecast(12)
        mean, (lo, hi) = fc.predicted_mean.iloc[-1] * 1e6, fc.conf_int(alpha=0.05).iloc[-1] * 1e6
        p = float(stats.norm.sf(target, mean, fc.se_mean.iloc[-1] * 1e6))
        out = stdout(cells[cid])
        m = find(r"Dec 2026: \$(\d\.\d\d)M", out)
        ci = find(r"95% CI: \[\$(\d\.\d\d)M, \$(\d\.\d\d)M\]", out)
        mp = find(rf"^\s*{family}:\s+(\d+\.\d)%", probs, re.M)
        ok = m and ci and mp and fc.predicted_mean.index[-1] == pd.Timestamp("2026-12-01") \
            and abs(float(m.group(1)) - mean / 1e6) < 0.0051 and abs(float(ci.group(1)) - lo / 1e6) < 0.0051 \
            and abs(float(ci.group(2)) - hi / 1e6) < 0.0051 and abs(float(mp.group(1)) - p * 100) < 0.051
        gate.check("G6", f"{family} Dec 2026 forecast, 95% CI, P(>= $4.1M)", ok,
                   f"${mean / 1e6:.3f}M [{lo / 1e6:.3f}, {hi / 1e6:.3f}], P={p:.1%}")


# ------------------------------------------------------------------------------------------------ G9 commits
def forbidden_attribution(text):
    return sorted({m.group(0) for pattern, case in COMMIT_FORBIDDEN
                   for m in re.finditer(pattern, text, 0 if case else re.I)})


def check_commit_message(text, gate, label):
    hits = forbidden_attribution(text)
    gate.check("G9", f"{label}: no AI attribution in the commit message", not hits, ", ".join(hits))
    gate.check("G9", f"{label}: commit message is not empty", text.strip())


def check_commit(rev, gate):
    git = ["git", "log", "-1"]
    message = subprocess.run(git + ["--format=%B", rev], capture_output=True, text=True, check=True).stdout
    identity = subprocess.run(git + ["--format=%an <%ae>%n%cn <%ce>", rev], capture_output=True, text=True, check=True).stdout
    check_commit_message(message, gate, rev)
    hits = forbidden_attribution(identity) + (["noreply@anthropic.com"] if "anthropic" in identity.lower() else [])
    gate.check("G9", f"{rev}: author and committer are not an AI identity", not hits, identity.replace("\n", " / ").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", nargs="?")
    parser.add_argument("--compare", metavar="OTHER_NOTEBOOK", help="second execution of the same notebook (G5)")
    parser.add_argument("--recompute", metavar="CSV", help="raw revenue CSV for the independent recomputation (G6)")
    parser.add_argument("--commit-msg", metavar="FILE", help="commit message to validate before committing (G9)")
    parser.add_argument("--commit", metavar="REV", help="existing commit to validate (G9)")
    args = parser.parse_args()

    gate = Gate()
    if args.commit_msg or args.commit:
        if args.commit_msg:
            check_commit_message(Path(args.commit_msg).read_text(), gate, Path(args.commit_msg).name)
        if args.commit:
            check_commit(args.commit, gate)
        sys.exit(0 if gate.report() else 1)
    if not args.notebook:
        parser.error("a notebook path is required unless --commit-msg/--commit is given")

    nb, cells = load(args.notebook)
    if args.compare:
        compare_runs(cells, args.compare, gate)
    elif args.recompute:
        recompute(cells, args.recompute, gate)
    else:
        check_hygiene(nb, cells, gate)
        check_phase1(cells, gate)
        check_phase2(cells, gate)
        check_phase3(cells, gate)
        check_standout(cells, gate)
        check_phase4(cells, gate)
        check_figures(cells, gate)
    sys.exit(0 if gate.report() else 1)


if __name__ == "__main__":
    main()
