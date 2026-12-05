$rootDir  = Split-Path -Parent $PSScriptRoot
$docxPath = Join-Path $rootDir "docs\23081010024_Ikhlas Putra Pambagyo_Laporan Akhir PCD.docx"
$pdfPath  = Join-Path $rootDir "docs\23081010024_Ikhlas Putra Pambagyo_Laporan Akhir PCD.pdf"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docxPath)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) {
        $toc.Update()
    }
    $doc.Repaginate()
    $doc.Save()
    # 17 = wdFormatPDF
    $doc.SaveAs([ref]$pdfPath, [ref]17)
    $doc.Close($false)
    Write-Output "PDF berhasil diekspor: $pdfPath"
} finally {
    $word.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
