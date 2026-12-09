@echo off
setlocal
cd /d "%~dp0"
if not exist "BBBP_fixed_setup_configs\configs\fixed_setup.json" (
  echo Extract these files into the root of the bbbp-model-comparison checkout.
  echo The existing BBBP_fixed_setup_configs folder should be beside this file.
  exit /b 1
)
if not exist ".venv-bbbp\Scripts\python.exe" (
  py -3.12 -m venv .venv-bbbp
  if errorlevel 1 (
    echo Install 64-bit Python 3.12 with the Windows py launcher, then try again.
    exit /b 1
  )
)
set "PY=.venv-bbbp\Scripts\python.exe"
set "PYTHONUTF8=1"
"%PY%" -m pip install --disable-pip-version-check -r requirements-lock.txt
if errorlevel 1 exit /b 1
"%PY%" -m pip check
if errorlevel 1 exit /b 1
"%PY%" scripts\run_all.py %*
exit /b %errorlevel%
