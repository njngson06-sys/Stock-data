# QuantPulse VN - Kich ban khoi chay TCBS OpenAPI WebSocket 2 lop tren Windows
# LUU Y BAO MAT: Dat file nay O NGOAI thu muc repo Git (vi du: C:\QuantPulse_Local\)

$ErrorActionPreference = 'Stop'

# Bat UTF-8 de hien thi tieng Viet va emoji tu realtime_ws.py khong bi loi font / UnicodeEncodeError
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

# ==============================================================================
# 1. CAU HINH DUONG DAN & BIEN MOI TRUONG (GIU NGUYEN DAU NHAY DON '...')
#    Dung nhay don de cac ky tu dac biet nhu $, &, |, % khong bi PowerShell bien doi.
# ==============================================================================
$RepoDir = 'C:\QuantPulse\Stock-data'   # Sua dung duong dan thu muc repo chua config.py, notify.py, realtime_ws.py

# Khoan bi mat (thay noi dung ben trong cap dau nhay don)
$env:NEON_DATABASE_URL  = 'DAN_NEON_DATABASE_URL_VAO_DAY'
$env:TELEGRAM_BOT_TOKEN = 'DAN_TELEGRAM_BOT_TOKEN_VAO_DAY'
$env:TELEGRAM_CHAT_ID   = 'DAN_TELEGRAM_CHAT_ID_VAO_DAY'
$env:TCBS_API_KEY       = 'DAN_TCBS_API_KEY_VAO_DAY'

# 3 thong so giao thuc TCBS (doi chieu muc 5.2: https://developers.tcbs.com.vn/docs/v1.0.0/stock/ws-price-board/)
$env:TCBS_WS_URL             = 'wss://openapi.tcbs.com.vn/ws/thesis/v1/stream/normal'
$env:TCBS_HEARTBEAT_MSG      = 'd|p|||'
$env:TCBS_SUBSCRIBE_TEMPLATE = 'DAN_CHUOI_SUBSCRIBE_CO_CHUA_{symbols}_VAO_DAY'

# Danh sach ma Lop 2 & nguong canh bao
$env:RT_WATCHLIST       = 'FPT,HPG,ACB,SSI,MWG,VCB'
$env:RT_RULES_FILE      = 'watchlist_rules.json'   # Neu de file canh file ps1 nay, thay bang: (Join-Path $PSScriptRoot 'watchlist_rules.json')
$env:RT_COOLDOWN_SEC    = '1800'
$env:RT_L1_COOLDOWN_SEC = '900'
$env:RT_FLUSH_SEC       = '5'
$env:RT_VOL_PACE_RATIO  = '2.0'
$env:RT_MIN_ELAPSED_MIN = '15'
$env:RT_PCT_JUMP        = '3.0'

# Lan dau chay trong gio giao dich de '1' de in 10 goi [DEBUG s|4/5/6]. On dinh thi doi thanh '0'.
$env:TCBS_DEBUG         = '1'

# Xoa token/OTP cu de luon hoi Smart OTP moi moi sang
$env:TCBS_JWT_TOKEN = ''
$env:TCBS_OTP       = ''

# ==============================================================================
# 2. KIEM TRA NHANH TRUOC KHI CHAY (PREFLIGHT)
# ==============================================================================
Write-Host '=== QuantPulse VN - TCBS Realtime (Windows) ===' -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $RepoDir -PathType Container)) {
    Write-Host "[LOI] Khong tim thay thu muc repo: $RepoDir" -ForegroundColor Red
    Write-Host "      Hay sua bien `$RepoDir o dau file start_realtime.ps1." -ForegroundColor Yellow
    exit 1
}

foreach ($req in @('config.py', 'notify.py', 'realtime_ws.py')) {
    $fullPath = Join-Path $RepoDir $req
    if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
        Write-Host "[LOI] Thieu file $req trong $RepoDir" -ForegroundColor Red
        exit 1
    }
}

$placeholderVars = @(
    'NEON_DATABASE_URL',
    'TELEGRAM_BOT_TOKEN',
    'TELEGRAM_CHAT_ID',
    'TCBS_API_KEY',
    'TCBS_SUBSCRIBE_TEMPLATE'
)
$missing = @()
foreach ($name in $placeholderVars) {
    $val = [Environment]::GetEnvironmentVariable($name, 'Process')
    if ([string]::IsNullOrWhiteSpace($val) -or $val.StartsWith('DAN_')) {
        $missing += $name
    }
}
if ($missing.Count -gt 0) {
    Write-Host '[LOI] Ban chua dien gia tri that cho cac bien sau trong start_realtime.ps1:' -ForegroundColor Red
    foreach ($m in $missing) {
        Write-Host "      - $m" -ForegroundColor Yellow
    }
    exit 1
}

if (-not $env:TCBS_SUBSCRIBE_TEMPLATE.Contains('{symbols}')) {
    Write-Host '[LOI] TCBS_SUBSCRIBE_TEMPLATE phai chua {symbols} de script tu chen danh sach ma.' -ForegroundColor Red
    exit 1
}

if (-not ($env:NEON_DATABASE_URL.StartsWith('postgres://') -or $env:NEON_DATABASE_URL.StartsWith('postgresql://'))) {
    Write-Host '[CANH BAO] NEON_DATABASE_URL thuong bat dau bang postgresql:// hoac postgres://' -ForegroundColor Yellow
}

# Tim lenh Python (uu tien python, du phong py -3)
$PyExe = $null
$PyArgs = @()
if (Get-Command 'python' -ErrorAction SilentlyContinue) {
    $PyExe = 'python'
} elseif (Get-Command 'py' -ErrorAction SilentlyContinue) {
    $PyExe = 'py'
    $PyArgs = @('-3')
} else {
    Write-Host '[LOI] Chua tim thay Python tren may. Hay cai Python 3.10+ (tich chon "Add Python to PATH").' -ForegroundColor Red
    exit 1
}

Set-Location -LiteralPath $RepoDir

if (-not (Test-Path -LiteralPath $env:RT_RULES_FILE -PathType Leaf)) {
    Write-Host "[CANH BAO] Chua thay file $($env:RT_RULES_FILE) -> tam thoi chi chay Lop 2 (tu Neon)." -ForegroundColor Yellow
}

# Chuyen sang 'Continue' khi goi lenh native (python/pip) de stderr/warning tren PowerShell 5.1 khong ngat script som
$ErrorActionPreference = 'Continue'

Write-Host '[OK] Dang kiem tra thu vien Python...' -ForegroundColor Gray
& $PyExe @PyArgs -c "import websockets, pandas, requests, sqlalchemy, psycopg2" 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[LOI] Thieu thu vien Python. Dang cai dat tu requirements.txt + websockets...' -ForegroundColor Yellow
    & $PyExe @PyArgs -m pip install -r requirements.txt "websockets>=12.0"
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[LOI] Cai dat thu vien that bai. Hay kiem tra mang hoac chay tay trong PowerShell.' -ForegroundColor Red
        exit 1
    }
}

Write-Host "[OK] San sang! Thu muc lam viec: $RepoDir" -ForegroundColor Green
Write-Host '[OK] Khi duoc hoi Smart OTP, mo app TCInvest lay ma iOTP 6 so va nhap vao.' -ForegroundColor Green
Write-Host '     Nhan Ctrl+C de dung chuong trinh.' -ForegroundColor Gray
Write-Host ''

# ==============================================================================
# 3. CHAY SCRIPT REAL-TIME
# ==============================================================================
try {
    & $PyExe @PyArgs realtime_ws.py
} finally {
    $env:TCBS_OTP = ''
    $env:TCBS_JWT_TOKEN = ''
}
