# Supplementary material

`main.tex` contains the total-complex-modal-phase formulation and its inverse
spherical Bessel example, moved in full from the former Section 8 of the main paper.
Section S2 contains the direct verification of reconstruction, moved from the
main-paper appendix, including its theorem, proof and compatibility conditions.
Section S3 contains the former Section 4.1 in full: higher-degree scalar curves,
the N-extended Euler system, and the Fermat/incomplete-beta example.
The equations and figure have S-prefixed numbering. The notation, derivations,
mode solutions and numerical comparison are retained.

- [Read the supplementary PDF](main.pdf).
- `references.bib` is this document's own bibliography file.
- `figures/case1_plot_1.pdf` is this document's own copy of the Bessel figure.
- S-prefixed references resolve within this document; ordinary main-paper
  section and equation numbers are given as plain text.
- There are no external-document imports, links or auxiliary-file dependencies.

To build the supplement independently, run from the repository root:

```sh
cd supplementary
latexmk -interaction=nonstopmode -halt-on-error main.tex
```

Build products are confined to `build/`. Building the main paper first is not
necessary. For a separate submission, this folder contains all of its source
dependencies: `main.tex`, `references.bib`, and `figures/`, with `.latexmkrc`
providing the optional build configuration.

After a successful build, refresh its PDF snapshot from the repository root:

```sh
cp supplementary/build/main.pdf supplementary/main.pdf
```

The main paper's `latex/` folder likewise builds independently. It refers to
the supplement by ordinary prose, without linked equation or section imports.
If main-paper equation numbering changes, the plain-text references in this
supplement should be updated editorially; they have no build-time connection.
The computational derivations and checks remain in
`code/03_total_phase.py` and `code/07_inverse_spherical_bessel.py`.
