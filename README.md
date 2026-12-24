# `shebeke` (شبکه) v0.2.0 — Comprehensive Technical & User Guide

**Package:** `shebeke-dimers` (`v0.2.0`)  
**PyPI:** https://pypi.org/project/shebeke-dimers/  
**GitHub:** https://github.com/aslansd/shebeke  
**License:** Apache-2.0 (source code; upstream EMBL-EBI AlphaFold Database datasets carry their respective terms)  
**Scope:** Strictly for scientific research use.

---

## 1. What `shebeke` Is and Why It Exists

`shebeke` (*network, lattice, interactome mesh* — shared across Persian, Azerbaijani, and Turkish) is an **on-device Python framework and zero-CDN localhost FastAPI workstation** for auditing precomputed **AlphaFold Database (AFDB) 2026 dimers** (homodimers, heterodimers, and VAD viral complexes) as well as **real `.cif` / `.pdb` + PAE `.json` structures** on an ordinary laptop, with **zero local AlphaFold 3 GPU inference required**.

Standard protein–protein interaction (PPI) browsers and single-metric scripts hide four recurring **silent failure modes** in structural interactomics:

1. **Monomer pLDDT Traps (`MONOMER_PLDDT_TRAP`):** Well-folded, rigid monomers (`interface pLDDT ≥ 85`) docked nonspecifically with failed inter-chain PAE (`pDockQ2_min < 0.23` or `ipSAE_max < 0.45`).
2. **Whole-Complex ipTM Tail Dilution & Directional Asymmetry (`IPTM_TAIL_DILUTION`, `DIRECTIONAL_PAE_ASYMMETRY`):** Genuine receptor–peptide or short linear motif (SLiM) interfaces (such as `EGFR–GRB2`, `TP53–MDM2`, and `DLG4–GRIN2B`) get penalized by disordered tails in whole-complex `ipTM` and `ipSAE_min`, even when the aligned pocket direction (`ipSAE_max`) and local contact confidence (`pDockQ2_min`) are strong.
3. **Steric Hub Contradictions (`XOR` vs. `AND`) & Competitive-Release Bypass:** 2D PPI graphs draw every partner around a hub protein simultaneously, hiding which partners compete for the exact same 3D residue patch (`XOR_MUTUALLY_EXCLUSIVE`, e.g., `RAF1`, `PIK3CA`, and `RALGDS` on `KRAS` Switch I) versus disjoint patches (`AND_COMPATIBLE`, e.g., `CCNA2` + `CKS1B` on `CDK2`, or `GRIN2B` + `SYNGAP1` on `DLG4`/PSD-95). Inhibiting one `XOR` effector frees hub binding capacity for its competing effectors, driving steric bypass resistance.
4. **Cellular Context Blindness:** Static 3D compatibility does not mean two proteins are co-expressed or co-localized in the same target cell state (e.g., tumor vs. healthy bystander, or active cortical synapse vs. glial bystander).

`shebeke` addresses all four layers locally, connects directly to **`kilid`** (phosphorylation switches) and **`derman`** (virtual-cell perturbation deltas), routes natural-language queries through an allowlist-guarded **`FunctionGemma`** router, and logs deterministic **SHA-256 `daftar`-compatible provenance receipts** on every run.

---

## 2. Architecture & Module Map

```text
shebeke/
├── pyproject.toml                  # SPDX Apache-2.0, CLI entry point `shebeke`
├── Dockerfile                      # Containerized localhost/on-prem deployment (port 8776)
├── src/shebeke/
│   ├── metrics.py                  # Pure-NumPy directional ipSAE, pDockQ2, LIS & contact footprints
│   ├── calibration.py              # 2D+Δ Joint Calibration & silent-failure trap classifier
│   ├── cif.py                      # Pure-Python mmCIF/PDB + AFDB/AF3/ColabFold PAE JSON parser
│   ├── store.py                    # Embedded SQLite store, CSV/TSV/JSONL/Parquet ingest, AFDB API helper
│   ├── steric.py                   # Hub XOR/AND steric solver, competitive-release bypass & kilid switches
│   ├── context.py                  # Paired Target vs. Healthy-Bystander .h5ad/CSV/JSON grounding (log2 CSI)
│   ├── bridges.py                  # kilid/derman Pareto rewiring, FunctionGemma router, daftar SHA-256 ledger
│   ├── service.py                  # Unified backend service used by CLI, Python API & FastAPI
│   ├── server.py                   # FastAPI REST endpoints + 0-CDN UI host (Python 3.10–3.14 clean)
│   ├── cli.py                      # `shebeke` command-line interface
│   └── static/index.html           # Single-file 0-CDN interactive SVG workbench (6 tabs)
└── tests/                          # 34 automated unit + FastAPI TestClient checks
```

---

## 3. Scientific Methodology

### 3.1 Pure-NumPy 2026 Interface Metrics (`shebeke.metrics`)

Given a full `(L_A + L_B) × (L_A + L_B)` PAE matrix, 3D chain coordinates (`Cβ`, with `Cα` fallback for Glycine), and per-residue `pLDDT`:

* **Directional `ipSAE(A→B)` and `ipSAE(B→A)`** (Dunbrack 2025/2026):
  * Evaluates inter-chain residue pairs passing `PAE < 10.0 Å` (and optional spatial distance `≤ 15.0 Å`).
  * Uses the TM-score length scale with a `1.0 Å` floor to prevent tiny lucky patches from inflating scores:

    ```text
    d0(n_i) = max(1.0, 1.24 · (n_i − 15)^(1/3) − 1.8)

    ipSAE(A→B) = max_i  mean_{j ∈ valid(i)} [ 1 / (1 + (PAE_ij / d0(n_i))^2) ]
    ```

  * Reports `ipsae_ab`, `ipsae_ba`, `ipsae_min`, `ipsae_max`, and directional asymmetry:

    ```text
    ΔipSAE = |ipSAE(A→B) − ipSAE(B→A)|
    ```

* **Directional & Minimum `pDockQ2`** (Zhu et al., *Bioinformatics* 2023):
  * Computes mean interface `pLDDT` and mean directional interface PAE (`iPAE`) across all inter-chain contacts within `8.0 Å`, transformed via the fitted sigmoid (`L = 1.31034849`, `x0 = 84.7336237`, `k = 0.0747393`, `b = 0.00501846`, `d0 = 10.0`):

    ```text
    x = mean_interface_pLDDT / (1 + (mean_iPAE / 10.0)^2)
    pDockQ2 = L / (1 + exp(−k · (x − x0))) + b
    ```

  * Returns `pdockq2_ab`, `pdockq2_ba`, `pdockq2_min`, and exact 1-indexed interface residue footprints on both chains.
* **Local Interaction Score (`LIS`)** (Kim et al. 2024):
  * Mean `(12.0 − PAE) / 12.0` across all inter-chain residue pairs with `PAE ≤ 12.0 Å`.

### 3.2 2D+Δ Joint Interface Calibration (`shebeke.calibration`)

Anchored to the AFDB 2026 quaternary-structure acceptance gate (`pDockQ2_min ≥ 0.23` and `ipSAE ≥ 0.60`), every complex is assigned a tier, a calibrated weight `w ∈ [0, 1]`, and explicit silent-failure flags:

| Calibration Tier | Criteria Summary | Interpretation |
| :--- | :--- | :--- |
| **`CONFIDENT_COMPLEX`** | `pDockQ2_min ≥ 0.23`, `ipSAE_min ≥ 0.60`, `LIS ≥ 0.35`, `if-pLDDT ≥ 65` | Passes symmetrically in both alignment directions. |
| **`ASYMMETRIC_MOTIF_RESCUE`** | `pDockQ2_min ≥ 0.23`, `ipSAE_max ≥ 0.65`, `LIS ≥ 0.30`, `if-pLDDT ≥ 65`, `ΔipSAE ≥ 0.15` | Rescues genuine SLiM/peptide or receptor-tail interfaces (`EGFR–GRB2`, `TP53–MDM2`, `DLG4–GRIN2B`) despite `ipTM` tail dilution. |
| **`TRANSIENT_OR_FLEXIBLE`** | Borderline `ipSAE_max ≥ 0.45–0.50` and moderate `LIS` / `pDockQ2_min` | Hypothesis requiring contextual co-expression or mutational verification (e.g., `PINK1–PRKN`). |
| **`ABSTAIN_ARTIFACT`** | Fails joint gate or `if-pLDDT < 65` | Explicitly abstains (`weight = 0.0`); automatically pruned from steric hub assemblies. |

**Silent-Failure Flags Audited:**
`MONOMER_PLDDT_TRAP`, `IPTM_TAIL_DILUTION`, `DIRECTIONAL_PAE_ASYMMETRY`, `DISORDERED_PACKING_ARTIFACT`, `SINGLE_METRIC_DISCORDANCE`, `HIGH_IDR_EXPOSURE`.

### 3.3 Hub Steric Competition, Competitive Release & `kilid` Switches (`shebeke.steric`)

* **Footprint Overlap (`XOR` vs. `AND`):** Computes residue-level Jaccard and containment overlaps across all retained partners of a hub:
  * `XOR_MUTUALLY_EXCLUSIVE`: `Jaccard ≥ 0.25` or `containment ≥ 0.40`.
  * `PARTIAL_CLASH`: `containment ≥ 0.15` or `≥ 2` shared residues.
  * `AND_COMPATIBLE`: disjoint binding surfaces.
* **Maximum Simultaneous Assembly:** Exact branch-and-bound Maximum Independent Set solver (with min-degree greedy fallback for hubs of degree `> 24`) identifying the largest complex that can physically assemble at once (e.g., `KRAS → RAF1 + KRAS_HOMODIMER`; `CDK2 → CCNA2 + CKS1B`; `DLG4 → GRIN2B + SYNGAP1`).
* **Steric Competitive-Release Simulator:** Partitions a hub's partners into connected steric-conflict patches and applies mass-action occupancy reallocation when one partner is inhibited by fraction `f ∈ [0, 1]`. Inhibiting `RAF1` on `KRAS` drives a `>25%` bypass occupancy surge onto `PIK3CA` and `RALGDS` (`HIGH_BYPASS_SURGE`), while disjoint `AND` partners (`KRAS_HOMODIMER`, or `CKS1B` on `CDK2`) exhibit `0.0%` spillover (`INDEPENDENT_STABLE`).
* **`kilid` Phosphosite–Interface Collisions:** Cross-checks phosphorylation sites (`CDK2_T160`, `EGFR_Y1068`, `TP53_T18`, `GRIN2B_S1480`, `PRKN_S65`, or custom lists) against 3D interface footprints to flag `DIRECT_INTERFACE_SWITCH` (`0 aa`) vs. `PROXIMAL_ALLOSTERIC_RING` (`≤ 3 aa`).

### 3.4 Paired `.h5ad` Cellular Grounding & `kilid`/`derman` Pareto Bridge (`context.py`, `bridges.py`)

* **Paired Grounding:** Projects calibrated complexes onto paired **Target vs. Healthy-Bystander** expression profiles (`.h5ad` via optional `anndata`, CSV/TSV, JSON, or two built-in offline cohorts: `kras_luad_tumor_vs_bystander` and `cortical_excitatory_ltp_vs_resting`):

  ```text
  Active complex flux:         C_AB = sqrt(e_A · e_B) · coloc_AB · w_cal
  Complex Selectivity Index:   CSI  = log2((C_target + ε) / (C_healthy + ε))
  ```

  * Verdicts: `TARGET_ENRICHED`, `HOUSEKEEPING_SHARED`, `HEALTHY_ENRICHED`, `COMPARTMENT_MISMATCH`, `SILENT_UNEXPRESSED`, `STRUCTURAL_ABSTAIN`.
* **Multi-Scale `kilid` + `derman` Rewiring:** Applies `derman` log-expression perturbation deltas and `kilid` phosphosite switch multipliers (`disrupt` vs. `recruit`) to rank complexes on the non-dominated **Target Suppression vs. Healthy Collateral** Pareto frontier.

### 3.5 Offline Curated Benchmark Pack (15 Complexes)

Running `shebeke` out of the box seeds 15 curated complexes into SQLite:
* **Cell-cycle & oncogenic hubs:** `CDK2–CKS1B` (`1BUH`), `CDK2–CCNA2`, `KRAS–RAF1`, `KRAS–PIK3CA`, `KRAS–RALGDS`, `KRAS–KRAS` homodimer, `EGFR–GRB2`, `TP53–MDM2`.
* **Neuroscience & mitophagy:** `DLG4` (PSD-95)–`GRIN2B`, `DLG4–SYNGAP1`, `PINK1–PRKN` (transient bridge to `kilid` singleton rescue).
* **Standards & viral:** `HBA1–HBB` (`2HHB`), `AF-VAD-SARS2-MPRO` (AFDB 2026 VAD obligate viral homodimer).
* **Planted negative audit controls:** `AF-TRAP-PLDDT-001` (`KRAS–HBB`, monomer pLDDT trap) and `AF-TRAP-IDR-002` (`TP53–SYNGAP1`, disordered packing artifact).

---

## 4. Installation Instructions (macOS / Linux)

Always install inside a dedicated virtual environment (avoids Homebrew PEP 668 `externally-managed-environment` errors on macOS):

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2. Install from PyPI (core: NumPy + FastAPI + Uvicorn)
python -m pip install shebeke-dimers

# Optional extras:
#   h5ad    -> AnnData + SciPy for direct .h5ad single-cell cohorts
#   parquet -> PyArrow for Parquet dimer tables
#   daftar  -> Live daftar provenance adapter hook
#   dev     -> pytest + httpx for full test suite
python -m pip install "shebeke-dimers[h5ad,parquet,daftar]"
```

If installing from your local GitHub clone:

```bash
git clone https://github.com/aslansd/shebeke.git
cd shebeke
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -v
```

> **Note for mirror users:** If your `pip` points to a regional mirror that hasn't synced a brand-new release yet, install directly from upstream PyPI with:
> `python -m pip install --index-url https://pypi.org/simple shebeke-dimers`

---

## 5. CLI Command Reference

Global flag: `--db <path.db>` (defaults to an in-memory SQLite store auto-seeded with the 15-complex benchmark pack).

| Command | Purpose | Example |
| :--- | :--- | :--- |
| **`shebeke seed`** | Create & seed a persistent SQLite database | `shebeke seed --out shebeke.db` |
| **`shebeke ingest`** | Import AFDB 2026 dimer tables (`.csv`, `.tsv`, `.jsonl`, `.json`, `.parquet`) | `shebeke ingest dimers.csv --out shebeke.db` |
| **`shebeke audit-cif`** | Score a real `.cif`/`.pdb` + AFDB/AF3/ColabFold PAE `.json` directly (pure Python) | `shebeke --db shebeke.db audit-cif model.cif pae.json --gene-a KRAS --gene-b RAF1 --save` |
| **`shebeke hub`** | Audit hub steric `XOR`/`AND` footprints, max assembly & `kilid` phospho-switches | `shebeke --db shebeke.db hub KRAS` |
| **`shebeke release`** | Simulate mass-action competitive-release bypass when one hub partner is inhibited | `shebeke --db shebeke.db release KRAS --inhibit RAF1 --fraction 0.85` |
| **`shebeke ground`** | Ground calibrated dimers onto a built-in cohort or local `.h5ad`/`.csv`/`.json` | `shebeke --db shebeke.db ground --cohort cortical_excitatory_ltp_vs_resting` |
| **`shebeke export`** | Generate a reproducible Markdown audit report with SHA-256 receipts | `shebeke --db shebeke.db export --out shebeke_audit.md` |
| **`shebeke fetch-afdb`** | Fetch post-June 2026 EMBL-EBI AFDB array metadata for a UniProt ID | `shebeke fetch-afdb P01116` |
| **`shebeke serve`** | Launch the 0-CDN localhost FastAPI workbench | `shebeke serve --port 8776` |

### Enabling Local Ollama `FunctionGemma` Routing
To delegate natural-language routing in Tab 6 to a local Ollama `functiongemma` instance (while retaining strict read-only allowlist enforcement and automatic offline fallback):

```bash
shebeke --db shebeke.db serve --port 8776 --ollama-url http://127.0.0.1:11434 --ollama-model functiongemma
```

### Running via Docker

```bash
docker build -t shebeke:0.2.0 .
docker run --rm -p 8776:8776 shebeke:0.2.0
```

---

## 6. Localhost Workbench Guide (`http://127.0.0.1:8776`)

The single-file FastAPI UI uses **zero external CDNs** (100% air-gap friendly) and provides six interactive tabs:

1. **Interactome & 2D Calibration:** Clickable SVG interactome graph (click any protein node to jump straight to its hub steric audit), live 2D `pDockQ2_min × ipSAE_max` scatter plot shaded at the AFDB `0.23 × 0.60` gate, and filterable dimer table with silent-failure badges.
2. **Hub XOR/AND & Bypass Release:** Inspect pairwise residue-footprint overlaps, Maximum Simultaneous Assembly, `kilid` phosphosite collisions, and run the **Steric Competitive-Release Simulator** by choosing any partner and inhibition fraction.
3. **Paired `.h5ad` Grounding:** Switch between Tumor vs. Healthy-Bystander and Cortical Pyramidal Synapse vs. Glial Bystander cohorts to inspect compartment overlap, target/healthy flux, and `log2 CSI` selectivity verdicts.
4. **`kilid` / `derman` Rewiring:** Enter JSON log-expression perturbation deltas (e.g., `{"KRAS":-2.1,"CDK2":-1.5,"EGFR":-0.8}`) to compute joint phosphorylation-modulated rewiring and highlight non-dominated **Pareto frontier** complexes.
5. **mmCIF + PAE Heatmap Auditor:** Test three built-in matrix presets (`Confident Complex`, `Asymmetric SLiM Rescue`, `Rigid Monomer pLDDT Trap`) or upload a real `.cif`/`.pdb` + PAE `.json` pair from AFDB, AlphaFold Server (AF3), or ColabFold to render a live 2D SVG PAE heatmap, inspect calibrated metrics, and optionally persist the result into SQLite.
6. **FunctionGemma & Export:** Issue natural-language structural queries (with a quick test button confirming out-of-scope clinical queries are blocked by the guardrail), inspect the immutable SHA-256 provenance ledger, and download a Markdown audit report.

---

## 7. REST API Endpoints Summary

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | 0-CDN HTML workbench |
| `GET /api/overview` | Indexed dimer counts, calibration tier counts, hubs, cohorts, `daftar` status |
| `GET /api/dimers` | Filterable dimer list (`?gene=`, `?pathway=`, `?complex_type=`, `?limit=`) |
| `GET /api/hub/{hub_gene}` | Hub steric `XOR`/`AND` audit + `kilid` phosphosite collisions (`?include_abstained=false`) |
| `POST /api/steric-release` | Mass-action competitive-release bypass simulation |
| `GET /api/ground/{cohort_id}` | Paired Target vs. Healthy cellular grounding (`log2 CSI`) |
| `POST /api/bridge/rewire` | Multi-scale `kilid` + `derman` rewiring & Pareto frontier calculation |
| `POST /api/score-pae` | Live pure-NumPy directional `ipSAE` / `pDockQ2` / `LIS` scoring + PAE heatmap |
| `POST /api/audit-cif` | Real `.cif`/`.pdb` + PAE `.json` parsing, scoring, calibration & optional SQLite save |
| `POST /api/router` | Allowlist-guarded `FunctionGemma` natural-language router |
| `GET /api/export/report` | Reproducible audit report (`?format=json` or `?format=markdown`) |
| `GET /api/provenance` | Recent immutable SHA-256 provenance receipts (`?limit=25`) |

---

## 8. Python API Quick Example

```python
from shebeke import ShebekeService

svc = ShebekeService(":memory:")

# 1. Audit KRAS steric XOR competition and maximum simultaneous assembly
hub = svc.audit_hub("KRAS")
print("Max simultaneous assembly:", hub["max_simultaneous_assembly"])
print("XOR pairs:", hub["xor_clique_count"])

# 2. Simulate steric competitive-release bypass when RAF1 is inhibited by 85%
rel = svc.simulate_steric_release("KRAS", "RAF1", cohort_id="kras_luad_tumor_vs_bystander", inhibition_fraction=0.85)
print("Bypass surge partners:", rel["bypass_escape_partners"])

# 3. Ground calibrated interactome onto cortical synaptic cohort
syn = svc.ground_cohort("cortical_excitatory_ltp_vs_resting")
print("Top enriched complex:", syn["grounded_edges"][0]["chain_a_gene"], syn["grounded_edges"][0]["chain_b_gene"])

# 4. Inspect immutable SHA-256 provenance receipts
print("Latest receipt:", svc.ledger.recent(limit=1)[0])
svc.close()
```

---

## 9. Ecosystem Position (`Turan-Cybernetics` AlphaFold Triad)

* **Card 1 (`kilid` · amber):** AlphaFold Kinome phosphorylation signalling, 2D singleton-rescue calibration (`PINK1` on `PRKN_S65`), and Noisy-OR bypass auditing.
* **Card 2 (`shebeke` · sky):** AlphaFold DB 2026 dimers & viral complexes, directional `ipSAE`/`pDockQ2`/`LIS` calibration, hub steric `XOR`/`AND` & competitive-release bypass, mmCIF+PAE auditing, and `kilid`/`derman` bridging.
* **Card 3 (`fark` · emerald — next):** AFDB v6 alternative isoforms + AlphaMissense + SIFTS literature residue microscopy and `nishan` (`MedGemma`) bridging.
