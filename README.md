# shebeke (شبکه) v0.2.0 — Proteome-Scale AlphaFold Dimer & Interactome Auditor

**shebeke** (*network, lattice, mesh* — shared across Persian, Azerbaijani, and Turkish) is an on-device Python framework and zero-CDN localhost FastAPI workstation for auditing precomputed **AlphaFold Database 2026 dimers** (2.2M+ NVIDIA homodimers/heterodimers and VAD viral complexes) and **real mmCIF/PDB + PAE JSON structures** without requiring local AlphaFold 3 GPU inference.

## What's New in v0.2.0

- **Pure-Python mmCIF / PDB + AF2/AF3/ColabFold PAE Auditor (`shebeke.cif`):** Zero C dependencies; parses real `.cif` / `.pdb` files (Cβ/Cα coordinates + B-factor `pLDDT`) and AFDB / AF3 / ColabFold PAE JSONs directly from CLI (`shebeke audit-cif`) or browser upload, with live 2D SVG PAE heatmap rendering and optional SQLite persistence.
- **Steric Competitive-Release / Bypass-Resistance Simulator (`shebeke.steric.simulate_competitive_release`):** Models mass-action hub occupancy reallocation when an XOR effector (e.g., `RAF1` on `KRAS`) is inhibited—flagging compensatory surge on `PIK3CA` and `RALGDS` while keeping disjoint `AND` partners (`KRAS_HOMODIMER`, `CDK2–CKS1B`) stable.
- **Python 3.14 + FastAPI Compatibility Fix:** All Pydantic request schemas live at module scope so every POST endpoint works cleanly under PEP 563 across Python 3.10–3.14, plus warning-free SPDX metadata (`setuptools>=77`).
- **Optional Local Ollama `FunctionGemma` Routing & Markdown Provenance Export (`shebeke export`):** Full SHA-256 `daftar`-compatible audit reports.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest -v

# Seed local SQLite store
shebeke seed --out shebeke.db

# Audit KRAS steric XOR/AND competition & competitive-release bypass
shebeke --db shebeke.db hub KRAS
shebeke --db shebeke.db release KRAS --inhibit RAF1

# Audit a real mmCIF + PAE JSON pair and optionally save it into SQLite
shebeke --db shebeke.db audit-cif model.cif pae.json --gene-a KRAS --gene-b RAF1 --save

# Export reproducible Markdown audit report
shebeke --db shebeke.db export --out shebeke_audit.md

# Launch zero-CDN localhost FastAPI workbench
shebeke serve --port 8776
```

## Licensing & Research Disclaimer

Source code is licensed under **Apache-2.0**. Precomputed EMBL-EBI AlphaFold Database structures carry their upstream terms. **Strictly for research use only.**
