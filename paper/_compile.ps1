# Build the report and its supplement, then the README page images.
# They point at each other's figures (package xr), so each is built twice, after bibtex.
# The tables and figures come from: python tools/report_table.py and tools/supplement_results.py (pytorch_py310)
Set-Location $PSScriptRoot
foreach ($doc in "main", "supplement") { pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" }
bibtex main   # the supplement links to the paper, no bibliography
foreach ($pass in 1, 2) {
    foreach ($doc in "main", "supplement") { pdflatex -interaction=nonstopmode "$doc.tex" }
}
foreach ($doc in "main", "supplement") {
    Select-String -Path "$doc.log" -Pattern "Output written|Overfull|undefined" | ForEach-Object { "${doc}: " + $_.Line }
}
# Refresh the report pages shown in the README (assets/paper/page-N.png and supplement-N.png)
& c:\0-Code_py_temp\basic_env\Scripts\python.exe ..\tools\paper_to_png.py
