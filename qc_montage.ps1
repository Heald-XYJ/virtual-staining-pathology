param(
  [string]$Root = 'D:\AIGC\paired_virtual_staining',
  [string]$Out  = 'C:\Users\zyx\Documents\deepseek-harness\default-workspace\virtual_staining\qc',
  [int]$Count   = 4,
  [int]$W = 360
)
Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Force -Path $Out | Out-Null

$bmap = @{}
Get-ChildItem -LiteralPath "$Root\train\B" -File | ForEach-Object {
  $bmap[($_.Name -replace '^transformed_', '')] = $_.FullName
}
$names = Get-ChildItem -LiteralPath "$Root\train\A" -File |
  ForEach-Object { $_.Name } |
  Where-Object { $bmap.ContainsKey($_) } |
  Sort-Object | Select-Object -First $Count

function Scale-Image([string]$path, [int]$w) {
  $img = [System.Drawing.Image]::FromFile($path)
  $h = [int][math]::Round($img.Height * $w / $img.Width)
  $bmp = New-Object System.Drawing.Bitmap($w, $h)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $g.InterpolationMode = 'HighQualityBicubic'
  $g.DrawImage($img, 0, 0, $w, $h)
  $g.Dispose(); $img.Dispose()
  return $bmp
}

function Stretch-Gray([System.Drawing.Bitmap]$src) {
  $w = $src.Width; $h = $src.Height
  $vals = New-Object 'System.Collections.Generic.List[int]'
  for ($y = 0; $y -lt $h; $y += 2) {
    for ($x = 0; $x -lt $w; $x += 2) {
      $c = $src.GetPixel($x, $y)
      $vals.Add([int](($c.R + $c.G + $c.B) / 3))
    }
  }
  $sorted = $vals | Sort-Object
  $lo = $sorted[[int]($sorted.Count * 0.02)]
  $hi = $sorted[[int]($sorted.Count * 0.995)]
  if ($hi -le $lo) { $hi = $lo + 1 }
  $outBmp = New-Object System.Drawing.Bitmap($w, $h)
  for ($y = 0; $y -lt $h; $y++) {
    for ($x = 0; $x -lt $w; $x++) {
      $c = $src.GetPixel($x, $y)
      $v = [int](($c.R + $c.G + $c.B) / 3)
      $v = [int](255 * ($v - $lo) / ($hi - $lo))
      if ($v -lt 0) { $v = 0 }; if ($v -gt 255) { $v = 255 }
      $outBmp.SetPixel($x, $y, [System.Drawing.Color]::FromArgb($v, $v, $v))
    }
  }
  return @{ Bitmap = $outBmp; Lo = $lo; Hi = $hi }
}

function Blend([System.Drawing.Bitmap]$a, [System.Drawing.Bitmap]$b, [double]$alpha) {
  $w = $a.Width; $h = $a.Height
  $o = New-Object System.Drawing.Bitmap($w, $h)
  for ($y = 0; $y -lt $h; $y++) {
    for ($x = 0; $x -lt $w; $x++) {
      $ca = $a.GetPixel($x, $y); $cb = $b.GetPixel($x, $y)
      $o.SetPixel($x, $y, [System.Drawing.Color]::FromArgb(
        [int]($alpha * $ca.R + (1 - $alpha) * $cb.R),
        [int]($alpha * $ca.G + (1 - $alpha) * $cb.G),
        [int]($alpha * $ca.B + (1 - $alpha) * $cb.B)))
    }
  }
  return $o
}

$pad = 24
$rows = @()
foreach ($n in $names) {
  $pa = Scale-Image "$Root\train\A\$n" $W
  $pb = Scale-Image $bmap[$n] $W
  $st = Stretch-Gray $pa
  $bl = Blend $st.Bitmap $pb 0.5
  $rows += [pscustomobject]@{ Name = $n; A = $pa; S = $st.Bitmap; B = $pb; Blend = $bl; Lo = $st.Lo; Hi = $st.Hi }
}
$cw = $W; $ch = $rows[0].A.Height
$canvas = New-Object System.Drawing.Bitmap(($cw * 4), ($rows.Count * ($ch + $pad)))
$g = [System.Drawing.Graphics]::FromImage($canvas)
$g.Clear([System.Drawing.Color]::White)
$g.InterpolationMode = 'HighQualityBicubic'
$font = New-Object System.Drawing.Font('Consolas', 10)
$i = 0
foreach ($r in $rows) {
  $y = $i * ($ch + $pad)
  $g.DrawString("A raw  $($r.Name)", $font, [System.Drawing.Brushes]::Black, [float]4, [float]($y + 2))
  $g.DrawImage($r.A, 0, $y + $pad)
  $g.DrawString("A stretch [$($r.Lo)-$($r.Hi)]", $font, [System.Drawing.Brushes]::Black, [float]($cw + 4), [float]($y + 2))
  $g.DrawImage($r.S, $cw, $y + $pad)
  $g.DrawString("B target", $font, [System.Drawing.Brushes]::Black, [float](2 * $cw + 4), [float]($y + 2))
  $g.DrawImage($r.B, 2 * $cw, $y + $pad)
  $g.DrawString("overlay 50/50", $font, [System.Drawing.Brushes]::Black, [float](3 * $cw + 4), [float]($y + 2))
  $g.DrawImage($r.Blend, 3 * $cw, $y + $pad)
  $i++
}
$g.Dispose()
$canvas.Save("$Out\align_check.png", [System.Drawing.Imaging.ImageFormat]::Png)
$canvas.Dispose()
foreach ($r in $rows) { $r.A.Dispose(); $r.S.Dispose(); $r.B.Dispose(); $r.Blend.Dispose() }
"saved $Out\align_check.png"
foreach ($r in $rows) { "{0}  A-stretch range {1}-{2}" -f $r.Name, $r.Lo, $r.Hi }
