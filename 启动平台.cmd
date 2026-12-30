@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title 羽动 Motion Studio - 羽毛球动作分析平台

cd /d "%~dp0"
set "ROOT=%CD%"
set "PY=%ROOT%\.venv-python\Scripts\python.exe"

echo ========================================================
echo   羽动 Motion Studio ^|^| 羽毛球动作分析平台 (v1.0)
echo ========================================================
echo.

if not exist "%PY%" (
    echo [错误] 未找到 Python 虚拟环境：.venv-python
    echo 请参考 README.md 创建环境并安装依赖后再运行。
    echo.
    pause
    exit /b 1
)

"%PY%" -c "import fastapi, uvicorn, bleak" >nul 2>&1
if errorlevel 1 (
    echo [错误] 虚拟环境缺少必要依赖 ^(fastapi / uvicorn / bleak^)。
    echo 请先安装 requirements.txt 后重试。
    echo.
    pause
    exit /b 1
)

set "PYTHONUTF8=1"
set "PIP_CACHE_DIR=%ROOT%\.cache\pip"
set "YOLO_CONFIG_DIR=%ROOT%\.config\ultralytics"
set "MPLCONFIGDIR=%ROOT%\.cache\matplotlib"
set "TORCH_HOME=%ROOT%\.cache\torch"
set "XDG_CACHE_HOME=%ROOT%\.cache"
set "RTMLIB_HOME=%ROOT%\.cache\rtmlib"
set "MOTION_HOST=127.0.0.1"

set "PORT=%MOTION_PORT%"
if "%PORT%"=="" set "PORT=8000"

set "PORT_STATE=FREE"
set "PORT_VAL=%PORT%"
for /f "tokens=1,2 delims=:" %%A in ('.venv-python\Scripts\python.exe local_runtime.py --check-port %PORT%') do (
    set "PORT_STATE=%%A"
    set "PORT_VAL=%%B"
)

if "%PORT_STATE%"=="ALIVE" (
    echo [提示] 平台服务已在 http://127.0.0.1:%PORT_VAL% 运行。
    if not "%MOTION_NO_BROWSER%"=="1" (
        start "" "http://127.0.0.1:%PORT_VAL%"
        timeout /t 2 >nul
    )
    exit /b 0
)

if "%PORT_STATE%"=="SHIFT" (
    echo [提示] 端口 %PORT% 已被其他程序占用，已自动切换至空闲端口 %PORT_VAL%
    set "PORT=%PORT_VAL%"
)

if "%PORT_STATE%"=="FULL" (
    echo [错误] 端口 %PORT% 起连续 20 个端口均被占用，请释放端口或手动设置 MOTION_PORT。
    echo.
    pause
    exit /b 1
)

set "MOTION_PORT=%PORT%"
set "URL=http://127.0.0.1:%PORT%"

echo [信息] 工作目录: %ROOT%
echo [信息] 访问地址: %URL%
echo [信息] 服务就绪后将自动打开浏览器；按 Ctrl+C 可安全停止服务。
echo.

if not "%MOTION_NO_BROWSER%"=="1" (
    start "" /b "%PY%" "%ROOT%\local_runtime.py" --open-when-ready "%URL%"
)

"%PY%" "%ROOT%\server.py"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [错误] 服务异常退出 ^(退出码: %EXIT_CODE%^)。请检查上方日志信息。
    echo.
    pause
)
exit /b %EXIT_CODE%
