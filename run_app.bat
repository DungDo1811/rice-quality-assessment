@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "APP_URL=http://127.0.0.1:8501"
set "HEALTH_URL=http://127.0.0.1:8501/_stcore/health"
set "IMAGE_NAME=dungdo1811/rice-quality-app:latest"
set "FORCE_BUILD=0"

if /i "%~1"=="--build" set "FORCE_BUILD=1"
if /i "%~1"=="build" set "FORCE_BUILD=1"
if /i "%~1"=="--local" goto run_local
if /i "%~1"=="local" goto run_local

if not exist "batch_dataset" mkdir "batch_dataset"
if not exist "features_dataset" mkdir "features_dataset"
if not exist "presets" mkdir "presets"

if not exist "features_dataset\reference_grain_features.csv" (
    echo [CANH BAO] Chua thay features_dataset\reference_grain_features.csv
    echo            Web van chay bang nguong fallback TV4.
    echo            De khop day du TV4, dat file CSV mau vao features_dataset\
    echo            hoac tai len truc tiep tren thanh ben sidebar.
    echo.
)

set "COMPOSE_FILE="
if exist "docker-compose.yml" set "COMPOSE_FILE=docker-compose.yml"
if "%COMPOSE_FILE%"=="" if exist "compose.yaml" set "COMPOSE_FILE=compose.yaml"

where docker >nul 2>nul
if errorlevel 1 (
    echo [INFO] Khong thay Docker tren may. Chuyen sang chay local...
    goto run_local
)
if "%COMPOSE_FILE%"=="" (
    echo [INFO] Khong thay docker-compose.yml hoac compose.yaml. Chuyen sang chay local...
    goto run_local
)

docker info >nul 2>nul
if not errorlevel 1 goto start_docker

echo [INFO] Dang khoi dong Docker Desktop...
set "DOCKER_EXE="
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" set "DOCKER_EXE=%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
if "%DOCKER_EXE%"=="" if exist "%LOCALAPPDATA%\Programs\Docker\Docker\Docker Desktop.exe" set "DOCKER_EXE=%LOCALAPPDATA%\Programs\Docker\Docker\Docker Desktop.exe"
if not "%DOCKER_EXE%"=="" start "" "%DOCKER_EXE%"

set "TRIES=0"

:wait_docker
timeout /t 3 /nobreak >nul
docker info >nul 2>nul
if not errorlevel 1 goto start_docker
set /a TRIES+=1
echo [INFO] Dang cho Docker Engine... !TRIES!/30
if !TRIES! lss 30 goto wait_docker
echo [CANH BAO] Docker chua san sang sau 90 giay. Chuyen sang chay local...
goto run_local

:start_docker
if "%FORCE_BUILD%"=="1" goto docker_build

docker image inspect "%IMAGE_NAME%" >nul 2>nul
if errorlevel 1 goto docker_build

echo [INFO] Da co image san, dang bat nhanh rice_quality_app...
docker compose -f "%COMPOSE_FILE%" up -d
goto check_compose

:docker_build
echo [INFO] Dang build va khoi dong rice_quality_app (lan dau co the mat vai phut)...
docker compose -f "%COMPOSE_FILE%" up -d --build

:check_compose
if errorlevel 1 (
    echo.
    echo [LOI] Docker Compose that bai (xem log phia tren).
    echo       Nhan phim bat ky de thu chuyen sang chay local...
    pause >nul
    goto run_local
)

where curl >nul 2>nul
if errorlevel 1 (
    timeout /t 4 /nobreak >nul
    goto open_browser
)

set "READY_TRIES=0"

:wait_web
curl -fsS "%HEALTH_URL%" >nul 2>nul
if not errorlevel 1 goto open_browser
set /a READY_TRIES+=1
if !READY_TRIES! geq 15 goto open_browser
timeout /t 1 /nobreak >nul
goto wait_web

:open_browser
echo [OK] Web dang chay tai %APP_URL%
start "" "%APP_URL%"
echo [MEO] Sau khi sua code hoac requirements.txt, chay: run_app.bat --build
timeout /t 3 /nobreak >nul
endlocal
exit /b 0

:run_local
echo [INFO] Dang tim moi truong Python local...
set "PYTHONPATH=%cd%"
set "PY_EXE="
set "PY_ARGS="

if defined RICE_PY if exist "%RICE_PY%" set "PY_EXE=%RICE_PY%"
if defined PY_EXE goto check_streamlit

if exist ".venv\Scripts\python.exe" set "PY_EXE=%cd%\.venv\Scripts\python.exe"
if defined PY_EXE goto check_streamlit

if exist "venv\Scripts\python.exe" set "PY_EXE=%cd%\venv\Scripts\python.exe"
if defined PY_EXE goto check_streamlit

if exist "env\Scripts\python.exe" set "PY_EXE=%cd%\env\Scripts\python.exe"
if defined PY_EXE goto check_streamlit

python -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY_EXE=python"
if defined PY_EXE goto check_streamlit

py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 (
    set "PY_EXE=py"
    set "PY_ARGS=-3"
)
if defined PY_EXE goto check_streamlit

echo.
echo [LOI] Khong tim thay Docker lan Python hop le tren may.
echo Cach khac phuc:
echo   1. Cai va mo Docker Desktop, roi chay lai run_app.bat
echo   2. Hoac tao virtualenv va cai thu vien:
echo      python -m venv .venv
echo      .venv\Scripts\activate
echo      pip install -r requirements.txt
echo   3. Hoac dat bien moi truong RICE_PY tro toi python.exe can dung.
goto end

:check_streamlit
"%PY_EXE%" %PY_ARGS% -c "import streamlit" >nul 2>nul
if not errorlevel 1 goto start_streamlit
echo.
echo [LOI] Moi truong "%PY_EXE%" %PY_ARGS% chua cai streamlit.
echo Chay lenh sau roi mo lai run_app.bat:
echo   "%PY_EXE%" %PY_ARGS% -m pip install -r requirements.txt
goto end

:start_streamlit
echo [INFO] Dang chay Streamlit bang "%PY_EXE%" %PY_ARGS% tai %APP_URL%
"%PY_EXE%" %PY_ARGS% -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

:end
echo.
pause
endlocal