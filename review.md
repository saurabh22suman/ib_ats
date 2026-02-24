# Peer Review — ATS Scanner Codebase

**Reviewer:** Automated Code Reviewer  
**Date:** 2026-02-24  
**Scope:** Full codebase (`app.py`, `src/`, `tests/`)

---

## 🔴 Critical Issues

### 1. Triple text extraction — same PDFs parsed 3 times per analysis
**Files:** `app.py` lines 48–59, 81–94, 157–174  
**Severity:** Critical (Performance)

The `main()` function calls three separate functions, each of which independently calls `extract_text(upload.getvalue(), filename)` for every uploaded resume:

| Function | Purpose | Calls `extract_text`? |
|---|---|---|
| `run_screening_pipeline()` (line 928) | Score resumes | ✅ Yes, per resume |
| `_collect_detailed_analysis()` (line 929) | Parse sections, kw, skills | ✅ Yes, per resume |
| `_build_structured_scores()` (line 935) | Build structured scores | ✅ Yes, per resume |

For 10 resumes, this means **30 PDF parse calls** instead of 10. PDF parsing is the most expensive I/O operation in the pipeline.

**Recommendation:** Extract text once into a `dict[str, str]` and pass it downstream.

---

### 2. Dual ranking logic — scores ranked twice, possibly diverging
**Files:** `src/scoring.py` lines 194–220, `app.py` lines 138–155  
**Severity:** High (Correctness risk)

`score_resumes()` computes rankings based on `ats_score` from the semantic pipeline. Then `_apply_structured_scores_to_results()` **overwrites** `ats_score` with the structured score and **re-ranks**. The initial ranking from `score_resumes()` is computed but immediately discarded. This is not a bug per se, but it's confusing and fragile — any future developer might rely on the first ranking.

**Recommendation:** Remove ranking from `score_resumes()` (just return scored rows) and let `_apply_structured_scores_to_results()` handle all ranking in one place.

---

### 3. `_safe_ratio` returns 1.0 when denominator is 0
**File:** `src/scoring.py` line 23–26  
**Severity:** High (Logic error)

```python
def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 1.0
    return numerator / denominator
```

When `denominator == 0`, returning `1.0` (perfect score) is misleading. For example, if a JD has 0 required skills, every candidate gets a 100% skills score — even with 0 skills. Same for experience: if JD doesn't specify years, every candidate gets 100% experience fit.

**Recommendation:** Return `0.0` when both are zero, or `1.0` only when numerator is also 0 (i.e., nothing was required and nothing was missing — a true "not applicable").

---

## 🟠 Code Smells

### 4. `app.py` is a 1006-line monolith
**File:** `app.py`  
**Severity:** Medium (Maintainability)

A single file contains:
- Business logic (pipeline orchestration, scoring, name extraction)
- ~400 lines of inline CSS
- ~40 lines of inline SVG logo
- UI rendering functions
- Dialog/modal functions

**Recommendation:** Split into:
- `app.py` — Streamlit UI + routing (< 300 lines)
- `app_css.py` or `static/styles.css` — all CSS
- `app_components.py` — reusable HTML generators (`_ring`, `_badge`, `_progress_bar_html`)
- Move pipeline orchestration (`_build_structured_scores`, `_collect_detailed_analysis`) into `src/pipeline.py`

---

### 5. Dead CSS rules — `.result-header` and `.result-row` are unused
**File:** `app.py` lines 501–525  
**Severity:** Low (Dead code)

```css
.result-header {
    display: grid;
    grid-template-columns: 0.6fr 2.4fr 1.2fr 1.6fr 1.8fr 1.8fr 1fr;
    ...
}
.result-row { ... }
.result-row:hover { ... }
```

These CSS classes were the old grid-based table layout. After switching to `st.columns`, they are no longer referenced in any HTML output.

**Recommendation:** Remove lines 501–525.

---

### 6. Dead CSS classes — `.res-strength` and `.res-weakness` unused
**File:** `app.py` lines 530–531  
**Severity:** Low (Dead code)

```css
.res-strength { font-size: 0.85rem; color: #059669; ... }
.res-weakness { font-size: 0.85rem; color: #DC2626; ... }
```

These were used by the removed "Key Strengths" and "Identified Gaps" columns. No longer rendered.

**Recommendation:** Remove.

---

### 7. `src/charts.py` is never imported by the application
**File:** `src/charts.py`  
**Severity:** Low (Dead code)

`build_score_chart` is only used by `tests/test_charts.py`. The `app.py` file has no reference to `charts` at all. This module is dead code in production.

**Recommendation:** Either remove it or clearly mark it as "future use". Also consider removing `altair` from `requirements.txt` if nothing else uses it.

---

### 8. `extract_phrases()` is never called
**File:** `src/keywords.py` lines 93–109  
**Severity:** Low (Dead code)

`extract_phrases()` extracts bigram phrases but is never used by `build_keyword_report()` or anything else in the codebase. Only unigrams are used for keyword matching.

**Recommendation:** Remove or integrate into the keyword pipeline.

---

### 9. `_is_heading_line()` wraps `_classify_line()` superfluously
**File:** `src/sections.py` lines 111–114  
**Severity:** Low (Code smell)

```python
def _is_heading_line(line: str) -> bool:
    return _classify_line(line) is not None
```

This function is never called anywhere in the codebase. `_classify_line()` is used directly.

**Recommendation:** Remove `_is_heading_line`.

---

### 10. Inconsistent return types in `compare_skills()`
**File:** `src/skills.py` lines 153–186  
**Severity:** Medium (Type safety)

The function signature says `-> dict[str, list[str] | int]` but it returns a mix of `list[str]` and `int` values. Callers then do `.get("match_count", 0)` to access fields. This should be a proper dataclass or typed dict, not a loose dict.

**Recommendation:** Create a `SkillComparison` dataclass:
```python
@dataclass
class SkillComparison:
    filename: str
    jd_skills: list[str]
    resume_skills: list[str]
    matched: list[str]
    missing: list[str]
    extra: list[str]
    match_count: int
    miss_count: int
```

---

### 11. Broad `except Exception` used everywhere without logging
**Files:** `app.py` (lines 56, 93, 168), `src/parser.py` (line 173), `src/scoring.py` (line 174)  
**Severity:** Medium (Debuggability)

Multiple places catch all exceptions silently:
```python
except Exception:
    continue
```

This swallows ALL errors — including programming bugs (e.g., `TypeError`, `KeyError`, `AttributeError`). If a resume fails to parse due to a code bug, it silently disappears from results.

**Recommendation:** At minimum, add `logging.warning(...)` in every silent catch block. Consider catching only expected exceptions (`ValueError`, `IOError`).

---

### 12. Duplicate alpha-ratio check logic
**Files:** `src/parser.py` line 142, `src/validator.py` lines 79–89, 141–142  
**Severity:** Low (Duplication)

The alpha-ratio heuristic (checking if text has > 50% alphabetic characters) is independently implemented in both:
- `parser._is_good_extraction()` — `sum(c.isalpha() or c.isspace() for c in cleaned) / max(len(cleaned), 1)`
- `validator._check_alpha_ratio()` — `sum(1 for c in text if c.isalpha() or c.isspace())`
- `validator.validate_extraction()` — `sum(1 for c in text if c.isalpha() or c.isspace())`

All three do the same computation slightly differently.

**Recommendation:** Extract into a shared utility `text_utils.alpha_ratio(text: str) -> float`.

---

## 🟡 Minor Issues / Suggestions

### 13. Inline HTML/CSS strings are hard to maintain
Building HTML via string concatenation is error-prone and not testable. Consider using a light template engine (e.g., `string.Template` or Jinja2) or extract into `.html` template files.

### 14. Magic numbers scattered throughout
- `_sc()` thresholds: `80`, `60` (lines 182–184)
- `_progress_bar_html` max_val default: `100.0` (line 202)
- Column ratios: `[0.5, 2.5, 1.2, 2, 1]` repeated (lines 976, 993)
- Scoring weights: `0.35, 0.25, 0.20, 0.20` (scoring.py line 46-50)
- Bonus: `0.05` when skills > `0.85` (scoring.py line 61-62)

**Recommendation:** Define named constants for all thresholds and layout ratios.

### 15. No input sanitization on filenames
Filenames are used as dict keys and displayed in HTML. While `html.escape()` is used in `_candidate_name_html`, other places embed filenames directly into HTML or use them as keys without sanitization. A filename with special chars could cause unexpected behavior.

### 16. `st.session_state` used as a flat global store
Seven different keys are stored directly in `st.session_state`:
- `results_df`, `kw_map`, `sk_map`, `qu_map`, `structured_score_map`, `name_map`, `_is_analyzing`

**Recommendation:** Group into a single `AnalysisResult` dataclass stored under one key to avoid orphaned state.

### 17. `_loading_cta_html` timing logic is always wrong
```python
elapsed = time.time() - st.session_state.get("_analysis_started_at", time.time())
st.session_state["_show_progress_hint"] = elapsed >= 2
```
On the first run, `elapsed` will always be ~0 because `_analysis_started_at` is set immediately before. The progress hint will never show because the heavy work hasn't happened yet at this point. It will only be non-zero on subsequent reruns, which don't happen during the analysis.

### 18. Font loaded from Google CDN
`@import url('https://fonts.googleapis.com/...')` creates a dependency on Google's CDN. If the app runs air-gapped (which the offline model cache suggests it might), the font won't load.

**Recommendation:** Bundle the Inter font locally in `static/` or use a system font fallback stack.

---

## 📊 Summary

| Severity | Count | Items |
|---|---|---|
| 🔴 Critical | 3 | #1 (triple extraction), #2 (dual ranking), #3 (safe_ratio) |
| 🟠 Medium | 4 | #4 (monolith), #10 (loose dict), #11 (silent exceptions), #12 (duplication) |
| 🟡 Low | 5 | #5, #6, #7, #8, #9 (dead code) |
| 💡 Suggestions | 6 | #13–#18 |

### Estimated Effort to Resolve

| Priority | Items | Effort |
|---|---|---|
| **P0 — Fix now** | #1, #3 | ~2 hours |
| **P1 — Fix soon** | #2, #5, #6, #7, #8, #9, #11 | ~3 hours |
| **P2 — Improve later** | #4, #10, #12–#18 | ~1–2 days |
