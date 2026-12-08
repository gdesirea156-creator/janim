@echo off
setlocal
title janim installer
echo Installing janim for Claude...
set "SRC=%~dp0skills\janim"
set "DST=%USERPROFILE%\.claude\skills\janim"
if not exist "%SRC%\SKILL.md" (
  echo Please unzip the whole download first, then run INSTALL.bat from the unzipped folder.
  goto :end
)
rem only janim's own folder is replaced
if exist "%DST%" rmdir /s /q "%DST%"
xcopy "%SRC%" "%DST%\" /e /i /q /y >nul
if errorlevel 1 (
  echo Could not copy the skill to %DST%
  goto :end
)
echo Skill copied to %DST%
where python >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python is missing. Install Python 3.11 from python.org, tick "Add python.exe to PATH", then run this again.
  goto :end
)
python "%DST%\scripts\janim.py" setup
if errorlevel 1 (
  echo.
  echo Something is still missing, see the message above. Blender is a free download at blender.org
  goto :end
)
echo.
echo Done. Restart Claude, then attach a video and type:  /janim
:end
echo.
if not "%JANIM_NOPAUSE%"=="1" pause
