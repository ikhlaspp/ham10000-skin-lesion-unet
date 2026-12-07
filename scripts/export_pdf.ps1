$rootDir  = Split-Path -Parent $PSScriptRoot
$docxPath = Join-Path $rootDir "docs\23081010024_Ikhlas Putra Pambagyo_Laporan Akhir PCD.docx"
$pdfPath  = Join-Path $rootDir "docs\23081010024_Ikhlas Putra Pambagyo_Laporan Akhir PCD.pdf"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$word.Options.ConfirmConversions = $false
try {
    $doc = $word.Documents.Open($docxPath, $false, $false, $false)
    Write-Output "Opened DOCX"
    foreach ($toc in $doc.TablesOfContents) {
        $toc.Update()
    }
    Write-Output "Updated TOC"
    $doc.Repaginate()
    $doc.Save()
    Write-Output "Saved DOCX"
    if (Test-Path $pdfPath) { Remove-Item $pdfPath -Force }
    # ExportAsFixedFormat(OutputFileName, ExportFormat=17 PDF, OpenAfterExport=false, OptimizeFor=0, Range=0, From=1, To=1, Item=0, IncludeDocProps=true, KeepIRM=true, CreateBookmarks=1)
    $doc.ExportAsFixedFormat([string]$pdfPath, 17, $false, 0, 0, 1, 1, 0, $true, $true, 1)
    $doc.Close([ref]$false)
    Write-Output "PDF berhasil diekspor: $pdfPath"
} finally {
    $word.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
