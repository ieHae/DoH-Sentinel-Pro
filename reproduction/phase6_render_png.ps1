param([Parameter(Mandatory=$true)][string]$OutputDir)
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = 'Stop'
$figDir = Join-Path $OutputDir "figures"
$manifestPath = Join-Path $OutputDir "comparison\figure_data_manifest.csv"
$rows = Import-Csv -LiteralPath $manifestPath
$display = @{ fcn="FCN"; lstm="LSTM"; bilstm="biLSTM"; gru="GRU"; deeprnn="deep RNN" }
$width=1160; $height=850; $x0=200; $y0=130; $cell=340; $barX=925; $barY=55; $barW=26; $barH=750
$fontTitle = [System.Drawing.Font]::new("Arial",32,[System.Drawing.FontStyle]::Regular)
$fontAxis = [System.Drawing.Font]::new("Arial",29,[System.Drawing.FontStyle]::Regular)
$fontTick = [System.Drawing.Font]::new("Arial",23,[System.Drawing.FontStyle]::Regular)
$fontCell = [System.Drawing.Font]::new("Arial",34,[System.Drawing.FontStyle]::Regular)
$formatCenter = [System.Drawing.StringFormat]::new()
$formatCenter.Alignment = [System.Drawing.StringAlignment]::Center
$formatCenter.LineAlignment = [System.Drawing.StringAlignment]::Center
$formatRight = [System.Drawing.StringFormat]::new()
$formatRight.Alignment = [System.Drawing.StringAlignment]::Far
$formatRight.LineAlignment = [System.Drawing.StringAlignment]::Center

function Get-HeatColor([double]$value,[double]$maximum) {
    if ($maximum -le 0) { $t=0.0 } else { $t=[Math]::Max(0.0,[Math]::Min(1.0,$value/$maximum)) }
    $sr=247; $sg=251; $sb=255; $er=8; $eg=48; $eb=107
    $r=[int][Math]::Round($sr+($er-$sr)*$t)
    $g=[int][Math]::Round($sg+($eg-$sg)*$t)
    $b=[int][Math]::Round($sb+($eb-$sb)*$t)
    return [System.Drawing.Color]::FromArgb($r,$g,$b)
}
function New-RectF([double]$x,[double]$y,[double]$w,[double]$h) {
    return [System.Drawing.RectangleF]::new([single]$x,[single]$y,[single]$w,[single]$h)
}

foreach ($row in $rows) {
    $layer=[int]$row.layer; $model=[string]$row.model; $num=[int]$row.figure
    $labels = if ($layer -eq 1) { @("DoH","non-DoH") } else { @("Benign","Malicious") }
    $values = @([int]$row.TN,[int]$row.FP,[int]$row.FN,[int]$row.TP)
    $maximum=($values | Measure-Object -Maximum).Maximum
    $bitmap=[System.Drawing.Bitmap]::new($width,$height)
    $graphics=[System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode=[System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.TextRenderingHint=[System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $graphics.Clear([System.Drawing.Color]::White)
    $title="Figure $num - $($display[$model]), layer $layer"
    $graphics.DrawString($title,$fontTitle,[System.Drawing.Brushes]::Black,(New-RectF 0 0 $width 46),$formatCenter)
    $graphics.DrawString("Predicted class",$fontAxis,[System.Drawing.Brushes]::Black,(New-RectF $x0 46 (2*$cell) 36),$formatCenter)
    for($j=0;$j -lt 2;$j++) {
        $graphics.DrawString($labels[$j],$fontTick,[System.Drawing.Brushes]::Black,(New-RectF ($x0+$j*$cell) 82 $cell 36),$formatCenter)
        $graphics.DrawString($labels[$j],$fontTick,[System.Drawing.Brushes]::Black,(New-RectF 15 ($y0+$j*$cell) 170 $cell),$formatRight)
    }
    $graphics.TranslateTransform(42,470)
    $graphics.RotateTransform(-90)
    $graphics.DrawString("Actual class",$fontAxis,[System.Drawing.Brushes]::Black,(New-RectF -105 -22 210 44),$formatCenter)
    $graphics.ResetTransform()
    for($i=0;$i -lt 2;$i++) {
        for($j=0;$j -lt 2;$j++) {
            $idx=$i*2+$j; $value=$values[$idx]; $x=$x0+$j*$cell; $y=$y0+$i*$cell
            $brush=[System.Drawing.SolidBrush]::new((Get-HeatColor $value $maximum))
            $graphics.FillRectangle($brush,$x,$y,$cell,$cell)
            $graphics.DrawRectangle([System.Drawing.Pens]::White,$x,$y,$cell,$cell)
            $ink=if($value -gt ($maximum*.52)){[System.Drawing.Brushes]::White}else{[System.Drawing.Brushes]::Black}
            $graphics.DrawString(([int]$value).ToString("N0",[Globalization.CultureInfo]::InvariantCulture),$fontCell,$ink,(New-RectF $x $y $cell $cell),$formatCenter)
            $brush.Dispose()
        }
    }
    for($k=0;$k -lt 100;$k++) {
        $v=$maximum*(1.0-$k/99.0); $brush=[System.Drawing.SolidBrush]::new((Get-HeatColor $v $maximum))
        $yy=$barY+$k*$barH/100.0
        $graphics.FillRectangle($brush,$barX,$yy,$barW,$barH/100.0+1)
        $brush.Dispose()
    }
    $graphics.DrawRectangle([System.Drawing.Pens]::Black,$barX,$barY,$barW,$barH)
    for($tick=0;$tick -le 5;$tick++) {
        $fraction=$tick/5.0; $value=[int][Math]::Round($maximum*$fraction)
        $yy=$barY+$barH*(1.0-$fraction)
        $graphics.DrawLine([System.Drawing.Pens]::Black,$barX+$barW,$yy,$barX+$barW+8,$yy)
        $graphics.DrawString($value.ToString("N0",[Globalization.CultureInfo]::InvariantCulture),$fontTick,[System.Drawing.Brushes]::Black,(New-RectF ($barX+$barW+14) ($yy-18) 190 36))
    }
    $graphics.DrawRectangle([System.Drawing.Pens]::Black,$x0,$y0,2*$cell,2*$cell)
    $pngPath=Join-Path $figDir ("figure_{0:D2}_{1}_layer{2}.png" -f $num,$model,$layer)
    $bitmap.Save($pngPath,[System.Drawing.Imaging.ImageFormat]::Png)
    $graphics.Dispose(); $bitmap.Dispose()
}
$fontTitle.Dispose(); $fontAxis.Dispose(); $fontTick.Dispose(); $fontCell.Dispose(); $formatCenter.Dispose(); $formatRight.Dispose()
Write-Output "Rendered $($rows.Count) visual inspection PNGs under $figDir"
