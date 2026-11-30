@echo off
rem Bring the data up to date (no dates to edit) and rebuild prices.csv.
rem Optional: put your own tickers, one per line, in my_stocks.txt to also build a custom universe.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m pip install --quiet numpy
set PYTHONPATH=%~dp0python
set PYTHONUTF8=1
set EXTRA=
if exist my_stocks.txt set EXTRA=--symbols-file my_stocks.txt
%PY% python\scripts\update_data.py --bhav nse_bhav --out data\real %EXTRA%
pause
