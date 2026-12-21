@echo off
chcp 65001 >nul
title Goruntu ile Alisveris
rem Bu dosyanın bulunduğu klasöre geç (nereden çift tıklanırsa tıklansın)
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python bulunamadi. https://www.python.org adresinden kurup "Add python.exe to PATH" kutusunu isaretleyin.
    pause
    exit /b 1
)

rem İlk açılışta (ya da .venv bozuksa) sanal ortamı kur ve kütüphaneleri yükle
if not exist ".venv\Scripts\python.exe" (
    echo Ilk kurulum yapiliyor, birkac dakika surebilir...
    python -m venv .venv
    if errorlevel 1 goto hata
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
)

rem requirements.txt değiştiyse (yeni kütüphane eklendiyse) eksikleri yükle
fc /b requirements.txt ".venv\kurulu.txt" >nul 2>nul
if errorlevel 1 (
    echo Kutuphaneler yukleniyor...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto hata
    copy /y requirements.txt ".venv\kurulu.txt" >nul
)

echo Uygulama baslatiliyor... Kapatmak icin bu pencereyi kapatin.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto hata
exit /b 0

:hata
echo.
echo Bir hata olustu. Yukaridaki mesaji kontrol edin.
pause
exit /b 1
