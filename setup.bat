@echo off
color 0A
title Aviator Predictor CLI Launcher - Green Theme

:: Request admin rights, restart as admin if not already elevated
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo Requesting administrative privileges...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb runAs"
    exit
)

:matrix_intro
setlocal ENABLEDELAYEDEXPANSION
for /L %%i in (1,1,8) do (
    set line=
    for /L %%j in (1,1,60) do (
        set /A "rand=!random! %% 2"
        if !rand! EQU 0 (set char=0) else (set char=1)
        set line=!line!!char!
    )
    echo !line!
    ping -n 1 -w 60 127.0.0.1 >nul
)
endlocal

:menu
cls
echo.
echo ===========================================
echo        Aviator Multiplier Predictor CLI
echo                Green Theme Launcher
echo ===========================================
echo.
echo Press 1 to run Aviator Predictor CLI
echo Press 0 to Exit
echo.
set /p choice=Enter your choice: 

if "%choice%"=="1" goto run_cli
if "%choice%"=="0" goto exit_program
echo Invalid choice, please try again.
timeout /t 2 /nobreak >nul
goto menu

:run_cli
cls
echo Running Aviator Predictor CLI...
cd /d "%~dp0"
python aviator_predictor.py
echo.
echo Press any key to return to menu...
pause >nul
goto menu

:exit_program
echo Exiting launcher. Goodbye!
timeout /t 2 /nobreak >nul
exit
