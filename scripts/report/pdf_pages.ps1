# Render every page of a PDF to PNG with the PDF engine of Windows (no extra software), to check the layout.
#   powershell -File scripts/report/pdf_pages.ps1 <pdf> <output directory> [width in pixels]
param([string]$Pdf, [string]$OutDir, [int]$Width = 1100)

Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType = WindowsRuntime] | Out-Null

$methods = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$asTaskOp = ($methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asTaskAction = ($methods | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]

function Wait-Operation($Operation, [Type]$ResultType) {
    $task = $asTaskOp.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.Wait() | Out-Null
    $task.Result
}

function Wait-Action($Action) {
    $task = $asTaskAction.Invoke($null, @($Action))
    $task.Wait() | Out-Null
}

$Pdf = (Resolve-Path $Pdf).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$file = Wait-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($Pdf)) ([Windows.Storage.StorageFile])
$doc = Wait-Operation ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
for ($i = 0; $i -lt $doc.PageCount; $i++) {
    $page = $doc.GetPage($i)
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $options = New-Object Windows.Data.Pdf.PdfPageRenderOptions
    $options.DestinationWidth = $Width
    Wait-Action ($page.RenderToStreamAsync($stream, $options))
    $reader = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream.GetInputStreamAt(0))
    $target = [System.IO.File]::Create((Join-Path $OutDir ("page_{0:d2}.png" -f ($i + 1))))
    $reader.CopyTo($target)
    $target.Close()
    $page.Dispose()
}
"$($doc.PageCount) pages written to $OutDir"
