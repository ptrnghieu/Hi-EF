# Course report: Participant-Level Visual Evidence Preservation for Multimodal Affective Forecasting in Conversation

LaTeX source of the report (UET thesis template), compiled with **XeLaTeX**.

Build locally or on Overleaf (compiler: XeLaTeX):

    xelatex main && bibtex main && makeglossaries main && xelatex main && xelatex main

- `main.tex`, `chapters/`, `frontmatter/`, `refs.bib`: text of the report.
- `figures/*.pdf`: figures used by the report.
- `figures/src/`: scripts that rebuild the figures (`build_figures.sh DATA_DIR`; data figures from the saved
  prediction archives of the experiments, diagrams from `diagrams.tex`).
- `main.pdf`: compiled report.
