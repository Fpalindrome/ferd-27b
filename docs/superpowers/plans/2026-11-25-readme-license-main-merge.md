# README + Apache-2.0 + merge-to-main — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `main` ends up holding the merged `ferd-moe` code, an Apache-2.0 LICENSE, two committed diagnostic figures, and a theory-forward README that shares the router-free MoE story with outsiders — pushed once, at the end.

**Architecture:** Docs-only additions on `main` after a `--no-ff` merge of `feat/second-order-moe` (30 commits, main is an ancestor — FF-clean). The README is an essay: idea → mechanics → measured proof → how to run. No product code changes; nothing under `runs/` is committed or modified (figures are copied into `docs/assets/`).

**Tech Stack:** git; GitHub CLI (`gh`, authenticated as `Fpalindrome`); plain Markdown; Apache license text from apache.org.

**Spec:** the approved short design (2026-11-25, chat): merge locally `--no-ff` with the `runs/pr_body.md` acceptance summary as merge message; README shape **B — theory-forward essay, results mid-document**; license **Apache-2.0** (base model `Qwen/Qwen3.8-27B` verified apache-2.0 on HF API); figures copied from `runs/eval/` to `docs/assets/`; repo visibility untouched (private); plan file itself committed on main before the merge.

## Global Constraints

- Every number in the README appears **verbatim from a committed doc or a `runs/` artifact** — nothing rounded, estimated, or restated from memory. Sources of truth: `docs/architecture-vs-base-qwen38-27b.md` (post-merge), `runs/eval/summary.json`, `runs/eval/downstream_benchmark.json`, `runs/pr_body.md`.
- `runs/` stays gitignored: originals under `runs/` are never moved or edited; committed copies live only under `docs/assets/`.
- Do NOT commit any file > 5 MiB (no `adapters.pt`, no `runs/` data).
- Push `origin main` exactly once, in Task 4, after LICENSE + README are committed — `main` must never exist on the remote in a state missing the README.
- English; no CI badges (no CI exists); don't mention repo visibility in the README.
- Author/copyright string for LICENSE: `Frederico Leite <fred.nog.lei@gmail.com>` (matches git author), year 2026.

## Review Focus

- README number vs artifact mismatch (a reader quotes a PPL we never measured) → Task 3 step "cross-check each number".
- Broken README links/images once on GitHub (paths that only exist locally as untracked `runs/` files) → Task 3 step "link check".
- GitHub not detecting Apache-2.0 (license text altered by a preamble) → Task 4 step "license API".
- Merge silently dropping feat-branch files → Task 1 step "file parity".
- Oversized artifact sneaking into a commit → Task 2 step "size guard" and Task 4 step "no runs/ paths on main".

---

### Task 1: Commit the plan, merge the code branch onto main

**Files:**
- Create: `docs/superpowers/plans/2026-11-25-readme-license-main-merge.md` (this file)
- Modify: git history of `main` only (merge commit). No push.

**Interfaces:**
- Produces: `main` = feat content + docs commits; working tree contains `src/ferd_moe/*.py`, `scripts/*.py`, `tests/*.py`, `Makefile`, `pyproject.toml`, `.gitignore` (the feat version, which ignores `runs/`), `docs/architecture-vs-base-qwen38-27b.md`, `docs/superpowers/plans/2026-11-21-gpu-runbook.md`. Task 2–4 consume that tree.

- [ ] **Step 1: Commit this plan on main** (cwd = repo root, branch `main`): `git add docs/superpowers/plans/2026-11-25-readme-license-main-merge.md && git commit -m "docs: add readme/license/merge plan"`.
- [ ] **Step 2: Merge** with message pinned below (heredoc into `-F -` so the body survives quoting):

```
merge: ferd-moe second-order MoE upcycling (v1 accepted)

Fast-forward-able merge of feat/second-order-moe (30 commits) implementing
docs/superpowers/specs/2026-11-20-second-order-moe-upcycling-design.md.
Two whole-branch reviews: first APPROVE, second "with fixes", all findings
fixed in bc544c4. On-GPU acceptance complete: smoke -> eval-func ->
train50 -> eval-t3 (all gates PASS: bitwise determinism, wikitext2 PPL
-0.8241 vs dense, c4 -0.0713, h_mean 0.9198, max_share 0.2305) ->
train500 (180.6M trainable params, adapters.pt). pytest: 82 passed (CPU).
```

```bash
git merge --no-ff -F msg.txt feat/second-order-moe   # msg.txt = heredoc of the message above; delete after
```

- [ ] **Step 3: Verify file parity.** `git ls-tree -r --name-only main | sort > main_files.txt; git ls-tree -r --name-only feat/second-order-moe | sort > feat_files.txt; diff feat_files.txt main_files.txt` → expected: diff shows only the new plan file as added, no deletions; both files then deleted (`rm`). Also `git status --short` shows no modifications (untracked `runs/`, `__pycache__`, `src/ferd_moe/__pycache__` fine).
- [ ] **Step 4: Confirm no push happened:** `git rev-parse origin/main` still equals the pre-merge main commit.

### Task 2: LICENSE + committed figures

**Files:**
- Create: `LICENSE`, `docs/assets/rel_mem.png`, `docs/assets/util_matrix.png`

- [ ] **Step 1: Fetch verbatim text:** `curl -sfL https://www.apache.org/licenses/LICENSE-2.0.txt -o LICENSE` → exit 0.
- [ ] **Step 2: Record the holder.** Leave the fetched canonical text byte-identical (GitHub's detector needs it; no preamble). Append at EOF, after one blank line, exactly this one line (leading three spaces match apache.org appendix indentation):

```
   Copyright 2026 Frederico Leite <fred.nog.lei@gmail.com>
```

   Verify with `diff <(curl -sfL https://www.apache.org/licenses/LICENSE-2.0.txt) <(head -c <offset> LICENSE)` style check, or simpler: `tail -2 LICENSE` shows the blank line + copyright line and `head -3 LICENSE` is verbatim Apache text.
- [ ] **Step 3: Copy figures** (originals untouched): `mkdir -p docs/assets && cp runs/eval/rel_mem.png docs/assets/rel_mem.png && cp runs/eval/util_matrix.png docs/assets/util_matrix.png`.
- [ ] **Step 4: Size guard + ignore check:** `find LICENSE docs/assets -type f -size +5M` → empty; `git status --short docs/ LICENSE` lists the 3 new paths; `git check-ignore docs/assets/rel_mem.png` → no output (not ignored).
- [ ] **Step 5: Commit:** `git add LICENSE docs/assets && git commit -m "chore: Apache-2.0 license; commit eval figures for README (base model is Apache-2.0)"`.

### Task 3: README.md — theory-forward essay

**Files:**
- Create: `README.md`
- Consumes: Task 1 tree (docs links, `runs/` artifacts on disk), Task 2 assets.

**Essay spec (pinned).** Sections in order, ~700–900 words total:

1. **Title + hook** — `# No Router, No Loss: Second-Order Observation MoE on Qwen3.8-27B` then a 3–4 sentence standup: what it is (16 full-attention MLPs of Qwen3.8-27B became top-2-of-8 LoRA experts that self-select by observing each other's observations; no router module, no auxiliary loss), 180.6 M trainable params over a frozen NF4 trunk, one RTX 3090, one-line result teaser (WikiText-2 PPL improves −0.82 vs dense while routing stays balanced with zero aux losses).
2. **The puzzle** — why a learned router is the standard answer, what aux losses buy and cost; the Luhmann motivation: systems that observe observing; self-selection replaces dispatch. 1–2 short paragraphs.
3. **The mechanics** — the actual forward-pass story, in reading order: first-order observations (stance `s_i = x·O_i`), second-order attention over the 8 expert slots (fixed random `W_q`/`W_k`, structural keys from SVD init), priors (relational-memory popularity, win-rate EMA, causal token fatigue), greedy stance-repulsion top-2 (two-pass, cosine redundancy penalty, deterministic tie-break), STE weights (hard forward / soft gradient so losers learn too), expert deltas reconstructed around the frozen trunk MLP. **Embed `docs/assets/util_matrix.png`** in this section (caption: expert utilization across layers — selection diversity, not collapse) and **`docs/assets/rel_mem.png`** in the proof section (caption: learned N×N relational memory between expert stances).
4. **The proof (mid-document)** — transcribe from `runs/eval/summary.json` (eval-t3, seq 2048) the gate table: `ppl_wikitext2_vs_dense`, `ppl_c4_vs_dense`, `h_mean`, `max_share`, determinism — with the thresholds the summary records; then the downstream table **verbatim** from `runs/eval/downstream_benchmark.json` (GSM8K, HumanEval, NIAH, code copy, tok/s, peak MiB — dense vs full), with the honest reading already written in `runs/pr_body.md`: quality-neutral-to-slightly-positive, costs −34% prefill / −38% decode / +172 MiB, NIAH/copy saturated at 100% both configs. Also: 82 CPU tests pass; eval determinism is bitwise.
5. **Run it yourself** — prerequisites exactly from the design spec §header (single RTX 3090 24 GB, 64 GB DDR5, Windows, Python 3.11, `pip install -e .[dev]`), then `make free-check`, `make smoke`, `make eval-func`, `make train50`, `make eval-t3` (one line each, what it does, expected duration from the Makefile comments), link the runbook `docs/superpowers/plans/2026-11-21-gpu-runbook.md`, note `runs/` is gitignored but is the resume evidence — keep it.
6. **Docs map** — bullet list with relative links: design spec, implementation plan, architecture-vs-base doc, GPU runbook; plus link `https://huggingface.co/Qwen/Qwen3.8-27B` as the base checkpoint.
7. **License** — one line: Apache-2.0, matches the base model's license.

- [ ] **Step 1: Write `README.md`** per the spec above. Numbers come from reading the artifacts/docs at implementation time; where an artifact and a doc disagree, the artifact wins — say so in the PR-able commit message if it ever matters.
- [ ] **Step 2: Link check.** For every relative link/`![..]` path in README.md, test it exists in the tree or on disk after Task 1/2 (`python -c` one-liner over `re.findall(r']\((?!http)[^)]+', ...)`) → expected: zero missing. External links: `https://huggingface.co/Qwen/Qwen3.8-27B` resolves (curl -I → 200).
- [ ] **Step 3: Number cross-check.** For each numeric claim in README.md, `grep -o` the same token in its source artifact/committed doc → every number found in exactly its source (`runs/eval/summary.json`, `runs/eval/downstream_benchmark.json`, `docs/architecture-vs-base-qwen38-27b.md`, `runs/pr_body.md`); no number in the README lacks a hit.
- [ ] **Step 4: Commit:** `git add README.md && git commit -m "docs: README — theory-forward story of the router-free second-order MoE"`.

### Task 4: Push and verify the shared state

- [ ] **Step 1: Push once:** `git push origin main`.
- [ ] **Step 2: License detected:** `gh api repos/Fpalindrome/ferd-llm --jq .license.spdx_id` → `Apache-2.0`.
- [ ] **Step 3: README on default branch:** `gh api repos/Fpalindrome/ferd-llm/contents/README.md --jq .size` → nonzero size.
- [ ] **Step 4: No runs/ or oversized paths on remote main:** `git ls-tree -r --name-only main | grep -E '^runs/|\.(pt|jsonl)$'` → empty. (`runs/*.png` never existed as tracked; the only committed figures are `docs/assets/`.)

## Self-review notes

- Coverage: merge→T1, license→T2, figures→T2, README→T3, push/verify→T4; design's non-goals (visibility, doc rewrites) respected — no task touches them.
- No code interfaces; tasks are sequential by construction (push gated last).
- Proportion: README essay itself (~900 words) is larger than this plan; plan pins values, not prose.
