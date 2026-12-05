@echo off
chcp 65001 >nul
title 多路口车流量统计
cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 conda，请先安装 Miniconda 并加入 PATH
    pause
    exit /b 1
)

call conda activate yolo
if errorlevel 1 (
    echo [错误] 未找到 conda 环境 yolo，按 README 的安装步骤创建
    pause
    exit /b 1
)

echo.
echo   环境 [yolo] 已就绪
echo   目录 %CD%
echo.
echo   示例：
echo     python src\04_count_lanes.py test3
echo.

cmd /k
