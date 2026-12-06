> **Superseded.** This report describes the pre-hardening gym (internal-context reference, half-test split, labels in the data parquet). The current design and its checks are in `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed full Waterbirds ViT-B/32 artifacts for CLIP, the internal-context proposed variant, and the virtual-context proposed variant. The claimed milestone remains justified: the reproduced Waterbirds scores closely match the paper's reported ViT-B/32 numbers and demonstrate improvement in both average accuracy and worst-group robustness over the CLIP baseline.

The previous turn also prepared an external-context Waterbirds run using Places365 scene images. That run has not completed, so it is not counted toward the verified milestone or current `scores.json`.

## Issues Found

- Minor, fixed: `action.yaml` was still set to submit the prepared external-context job. For final verification, the correct terminal action is `done` at the already justified `core_claim_plus` milestone.
- Cosmetic, fixed: generated `__pycache__` directories were present under the workspace root and source folders.

No critical issues were found in the reproduced score surface, evaluator separation, download portability, or train/test split.

## Fixes Applied

- Replaced the stale submit action with a final `done` action while keeping the milestone unchanged.
- Removed generated Python cache directories.
- Refreshed this verification report to reflect the current state of the workspace.

## Final Judgment

The workspace is ready to serve as a research gym. The method-agnostic files describe the problem and evaluation without leaking implementation details, `eval/` and `data/` do not import from `method/`, `scripts/evaluate.sh` scores method-emitted prediction artifacts, and `python validate.py --compare` passes. The scoring rubric emphasizes worst-group robustness while preserving average accuracy and penalizing context-reliance gaps, which matches the paper's central claim.

All URLs in `scripts/download.sh` were checked with `curl -I -L --max-time 15` and resolved to accessible files. Train/test evaluators are present, enumerate all discovered methods, write separate score files, and preserve matching method keys.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: verified reproduction is focused on full Waterbirds ViT-B/32 internal and virtual context variants; COCO-GB, UrbanCars, NICO, efficiency tables, and the newly prepared Places365 external-context run are not yet verified score entries.
