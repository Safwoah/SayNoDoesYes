
@echo off
call "D:\Workspace\Miniconda3\condabin\conda.bat" activate "D:\Workspace\Environments\agentguard"

if errorlevel 1 (
    echo Environment activation failed.
    pause
    exit /b 1
)

echo.
echo AgentGuard research environment activated!
python --version
