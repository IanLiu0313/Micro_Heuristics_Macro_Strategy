"""Build a Word (.docx) draft from docs/manuscript.md with the figures embedded.

Inserts an embedded figure gallery before the ODD+D appendix, then calls pandoc.
  python analysis/build_docx.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIGS = ROOT / "figs"

# (figure number, caption, [image files]) — mirrors the manuscript Figure list
GALLERY = [
    (1, "Model architecture and the annual decision–execution–selection loop.", ["fig1_architecture.png"]),
    (2, "Baseline macro dynamics with 95% confidence bands (diffusion S-curve, active-firm shakeout, rising concentration).", ["fig2_baseline_dynamics.png"]),
    (3, "Phase diagrams — winning mode vs. two key conditions (the signature figure). Each of build/partner/acquire wins its own low-own-cost region.", ["exp3_phase_diagrams.png"]),
    (4, "First-mover-advantage contingency curve with the randomized-timing (K3) counterfactual overlaid.", ["exp2_fma_contingency_curve.png"]),
    (5, "Knockout panel — each headline with vs. without its generating mechanism (the emergence evidence).", ["knockout_panel.png"]),
    (6, "Sobol first-/total-order sensitivity indices per outcome.", ["exp3_sobol_indices.png"]),
    (7, "Emergent market architecture: node composition, vehicle survival by mode, and an explicitly illustrative network.", ["exp4_node_composition.png", "exp4_vehicle_survival.png", "exp4_illustrative_network.png"]),
    (8, "Endogenous sorting: mode shares and outcomes by initial-resource quantile, with the K4 decomposition.", ["exp5_sorting.png", "exp5_k4_decomposition.png"]),
]


def build_markdown():
    md = (DOCS / "manuscript.md").read_text()
    # Build the embedded gallery
    block = ["\n\n---\n\n# Figures\n"]
    for num, cap, files in GALLERY:
        for i, f in enumerate(files):
            p = FIGS / f
            if not p.exists():
                print(f"WARNING missing figure: {p}", file=sys.stderr)
                continue
            label = f"**Figure {num}.** {cap}" if i == 0 else f"**Figure {num} (cont.)**"
            block.append(f"![{label}]({p.as_posix()})\n\n{label}\n")
    gallery = "\n".join(block)
    # Insert the gallery right before the ODD+D appendix
    anchor = "# Appendix A. ODD+D protocol"
    if anchor in md:
        md = md.replace(anchor, gallery + "\n\n" + anchor, 1)
    else:
        md = md + gallery
    out = DOCS / "_manuscript_with_figures.md"
    out.write_text(md)
    return out


def main():
    src = build_markdown()
    docx = DOCS / "manuscript.docx"
    cmd = ["pandoc", str(src), "-o", str(docx),
           "--toc", "--toc-depth=2",
           "-V", "geometry:margin=1in",
           "--resource-path", str(FIGS)]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    print(f"wrote {docx} ({docx.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
