# Build the report and its supplement: pdflatex, bibtex, then pdflatex twice, then the README page images.
# The tables and figures of the supplement come from: python tools/supplement_results.py (pytorch_py310)
Set-Location $PSScriptRoot
foreach ($doc in "main", "supplement") {
    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex"
    if ($doc -eq "main") { bibtex main }   # the supplement links to the paper, no bibliography
    pdflatex -interaction=nonstopmode "$doc.tex"
    pdflatex -interaction=nonstopmode "$doc.tex"
    Select-String -Path "$doc.log" -Pattern "Output written|Overfull|undefined" | ForEach-Object { "${doc}: " + $_.Line }
}
# Refresh the report pages shown in the README (assets/paper/page-N.png and supplement-N.png)
& c:\0-Code_py_temp\basic_env\Scripts\python.exe ..\tools\paper_to_png.py
