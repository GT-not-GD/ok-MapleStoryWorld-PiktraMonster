# PIKTRA GitHub sync - ASCII only, PowerShell 5.1 compatible
$ErrorActionPreference = 'Continue'
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $dir
$log = Join-Path $dir 'sync_log.txt'
function Log($m) {
    $line = ('[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m)
    Add-Content -Path $log -Value $line -Encoding UTF8
}
function Step($m) {
    Write-Host $m
    Log $m
}
Log '=== sync run start ==='
$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $git) {
    Write-Host '[ERROR] git not found. Install Git for Windows first:'
    Write-Host '    https://git-scm.com/download/win'
    Log 'git not found'
    exit 1
}
Write-Host ('[OK] git found: ' + $git.Source)
Log 'git found'

if (Test-Path (Join-Path $dir '.git')) {
    Step '[OK] repo exists'
} else {
    Step '[INIT] creating repo...'
    & git init -b main 2>&1 | Out-Null
    Log ('init rc=' + $LASTEXITCODE)
}
& git remote get-url origin 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Step '[INIT] adding remote origin...'
    & git remote add origin https://github.com/GT-not-GD/ok-MapleStoryWorld-PiktraMonster.git
    Log 'remote added'
}
$name = (& git config user.name 2>$null)
if (-not $name) {
    Step '[INIT] setting git identity for this repo...'
    & git config user.name 'GT-not-GD'
    & git config user.email 'GT-not-GD@users.noreply.github.com'
}
Step '[ADD] staging all files (first run may take a moment)...'
& git add -A
Log ('add rc=' + $LASTEXITCODE)
& git diff --cached --quiet
if ($LASTEXITCODE -eq 0) {
    Step '[SKIP] nothing new to commit.'
} else {
    Step '[COMMIT] committing...'
    & git commit -m ('sync ' + (Get-Date -Format 'yyyy-MM-dd HH:mm'))
    Log ('commit rc=' + $LASTEXITCODE)
}
& git branch -M main
Step '[PUSH] uploading to github...'
& git push -u origin main
$rc = $LASTEXITCODE
Log ('push rc=' + $rc)
if ($rc -eq 0) {
    Write-Host ''
    Write-Host '[OK] synced to github.com/GT-not-GD/ok-MapleStoryWorld-PiktraMonster'
    Log 'sync OK'
    exit 0
}
Write-Host '[RETRY] push rejected - pulling remote first...'
& git pull origin main --allow-unrelated-histories --no-edit
Log ('pull rc=' + $LASTEXITCODE)
& git push -u origin main
$rc = $LASTEXITCODE
Log ('push2 rc=' + $rc)
if ($rc -eq 0) {
    Write-Host ''
    Write-Host '[OK] synced to github.com/GT-not-GD/ok-MapleStoryWorld-PiktraMonster'
    Log 'sync OK (after pull)'
    exit 0
}
Write-Host ''
Write-Host '[ERROR] push failed. Common fixes:'
Write-Host '1. A login window should appear on first push - sign in with GitHub.'
Write-Host '2. No window? Run:  git config --global credential.helper manager'
Write-Host '3. Or use a Personal Access Token with repo scope as the password.'
Write-Host '4. The GitHub repo must exist and be EMPTY - no README inside.'
Write-Host '5. Full details in sync_log.txt next to this file.'
Log 'sync FAILED'
exit 1
