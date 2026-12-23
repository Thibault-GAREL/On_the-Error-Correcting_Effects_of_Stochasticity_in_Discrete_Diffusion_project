# Build the report: pdflatex, bibtex, then pdflatex twice, then the README page images.
Set-Location $PSScriptRoot
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
Select-String -Path main.log -Pattern "Output written|Overfull|undefined" | ForEach-Object { $_.Line }
# Refresh the report pages shown in the README (assets/paper/page-N.png)
& c:\0-Code_py_temp\basic_env\Scripts\python.exe ..\tools\paper_to_png.py
