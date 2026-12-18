@echo off
REM Ejecuta el entrenamiento en un entorno virtual de Python (Windows)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creando entorno virtual .venv ...
  python -m venv .venv
  if errorlevel 1 (
    echo ERROR: No se pudo crear el entorno virtual. Verifica que Python este instalado.
    exit /b 1
  )
) else (
  echo [1/4] Entorno virtual ya existe.
)

echo [2/4] Activando entorno virtual...
call ".venv\Scripts\activate.bat"

echo [3/4] Instalando dependencias...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: Fallo la instalacion de dependencias.
  exit /b 1
)

echo [4/4] Iniciando entrenamiento...
python train.py %*
if errorlevel 1 (
  echo ERROR: El entrenamiento fallo.
  exit /b 1
)

echo.
echo Listo. Modelo y resultados en la carpeta outputs\
pause
