<#
  Final phase: run every experiment in order (resumable). Equivalent to
      python experiments/run_all.py
  Keep the computer on mains power with the lid open. After any interruption, run it again:
  finished work is skipped.
#>
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"
$env:PYTHONWARNINGS = "ignore"
python -u experiments/run_all.py @args
