@echo off
rem  This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
rem  email: ferdinjoe@gmail.com for any enquiry.

rem ==========================================================================
rem  LiteResident one-line setup for Windows
rem
rem      setup_all.bat --apply
rem
rem  Installs Ollama when it is missing, pulls and imports every model source
rem  named in config/models.yaml, creates the virtualenv and installs the
rem  package, clones llama.cpp at the pinned commit and builds the sharded
rem  runtime, inventories and generates the shard sidecars, then opens the
rem  chat page.
rem
rem  With no flag this file is a dry run: it prints every command and changes
rem  and downloads nothing. --apply is the approval that installs software and
rem  starts the downloads, so the script can be read before it is trusted.
rem
rem      setup_all.bat                            print the plan only
rem      setup_all.bat --apply                    run the plan, one prompt
rem      setup_all.bat --apply --yes              run the plan, no prompt
rem      setup_all.bat --apply --skip-native      stop before the MSVC build
rem      setup_all.bat --apply --pull qwen38-27b-cpu,gpt-oss:20b
rem      setup_all.bat --apply --shards "qwen38-27b-cpu gpt-oss:20b"
rem      setup_all.bat --apply --port 7778        open the chat elsewhere
rem
rem  Every step is idempotent. An existing virtualenv, .env file, Ollama blob,
rem  checkout or built llama-server is reported as [skip] and reused, so
rem  running this again after a failure resumes instead of starting over.
rem
rem  Sizes to expect on the default run: the llama.cpp clone is a large
rem  repository, and the registered model sources together are tens of GB of
rem  Ollama downloads. Narrow either one with --pull or --shards.
rem ==========================================================================
setlocal enabledelayedexpansion

set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"
set "CHECKOUT=.scratch\llama.cpp"
set "BIN_DIR=.scratch\llama.cpp\build\bin\Release"
set "SERVER_EXE=%ROOT%.scratch\llama.cpp\build\bin\Release\llama-server.exe"
set "SPLITTER_EXE=%ROOT%.scratch\llama.cpp\build\bin\Release\llama-gguf-split.exe"
set "PINNED=115deee8ecfbbacb1ab8a6137b62aac1f2f0724d"
set "LLAMA_REPO=https://github.com/ggml-org/llama.cpp"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "BASE_PY="
set "MODE=plan"
set "PORT=7777"
set "PULL_ARGS="
set "SHARD_ARGS="
set "HAVE_GIT=0"
set "CONTEXT=4096"
set "PHASE=preflight"

cd /d "%ROOT%" 2>nul
if not exist "%ROOT%config\settings.yaml" goto :not_a_repo

:parse
if "%~1"=="" goto :parsed
set "ARG=%~1"
if /i "%ARG%"=="--apply" set "MODE=apply"
if /i "%ARG%"=="--plan" set "MODE=plan"
if /i "%ARG%"=="--yes" set "ASSUME_YES=1"
if /i "%ARG%"=="--skip-native" set "SKIP_NATIVE=1"
if /i "%ARG%"=="--port" set "PORT=%~2"
if /i "%ARG%"=="--port" shift
if /i "%ARG%"=="--pull" set "PULL_ARGS=--models %~2"
if /i "%ARG%"=="--pull" shift
if /i "%ARG%"=="--shards" set "SHARD_ARGS=--models %~2"
if /i "%ARG%"=="--shards" shift
if /i "%ARG%"=="--help" goto :usage
if /i "%ARG%"=="/?" goto :usage
shift
goto :parse

:parsed
if "%PORT%"=="" set "PORT=7777"
if not defined ASSUME_YES set "ASSUME_YES=0"
if not defined SKIP_NATIVE set "SKIP_NATIVE=0"

echo.
echo LiteResident setup
echo =================================================================
echo    repository   %ROOT%
echo    mode         %MODE%
echo.
echo    plan prints every command and writes nothing. apply runs them.
echo =================================================================

call :machine_facts
where git >nul 2>nul
if not errorlevel 1 set "HAVE_GIT=1"
call :find_python
if errorlevel 1 goto :no_python
echo.
if "%MODE%"=="apply" call :confirm
if "%MODE%"=="apply" if errorlevel 1 goto :declined

set "PHASE=virtualenv and package"
call :python_env
if errorlevel 1 goto :failed

set "PHASE=Ollama and model sources"
call :model_sources
if errorlevel 1 goto :failed

set "PHASE=native sharded runtime"
call :native_runtime
if errorlevel 1 goto :failed

set "PHASE=shard inventory and sidecars"
call :shard_artifacts
if errorlevel 1 goto :failed

set "PHASE=chat service"
call :start_chat
if errorlevel 1 goto :failed

echo.
echo =================================================================
echo    Setup finished in %MODE% mode.
echo.
echo    plan    Re-run with --apply to execute the commands above.
echo    apply   Chat page:  http://127.0.0.1:%PORT%/
echo            API health: http://127.0.0.1:%PORT%/health
echo.
echo    The service reads config/settings.yaml by walking up from the
echo    working directory, so start it from this folder. Hardware
echo    figures stay static: if this machine is not the 32 GB laptop
echo    the defaults describe, edit the hardware block before loading
echo    a large profile.
echo =================================================================
goto :end

rem --------------------------------------------------------------------------
rem  Steps
rem --------------------------------------------------------------------------

:machine_facts
echo.
echo    Reading this machine's real figures - advisory only.
if not exist "%POWERSHELL%" goto :facts_missing
"%POWERSHELL%" -NoProfile -Command "$os=Get-CimInstance Win32_OperatingSystem; $cs=Get-CimInstance Win32_ComputerSystem; Write-Host ('   machine     ' + [math]::Round($os.TotalVisibleMemorySize/1MB,0) + ' GiB RAM, ' + $cs.NumberOfLogicalProcessors + ' logical processors. config/settings.yaml currently declares its own numbers.')"
goto :eof

:facts_missing
echo    [info]   PowerShell not found at %POWERSHELL%, so the RAM and thread
echo             figures were not read. Check them yourself before loading a
echo             profile larger than the hardware block allows.
goto :eof

:find_python
if exist "%VENV_PY%" (
    echo    [found]  the project virtualenv
    exit /b 0
)
if not defined LITERESIDENT_PYTHON goto :scan_paths
if not exist "%LITERESIDENT_PYTHON%" goto :scan_paths
set BASE_PY="%LITERESIDENT_PYTHON%"
:scan_paths
for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%ProgramFiles%\Python313\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%ProgramFiles%\Python311\python.exe"
) do if not defined BASE_PY if exist %%P set "BASE_PY=%%P"
if defined BASE_PY goto :base_found
where py >nul 2>nul
if not errorlevel 1 set "BASE_PY=py -3.11"
if defined BASE_PY goto :base_found
where python >nul 2>nul
if not errorlevel 1 set "BASE_PY=python"
if defined BASE_PY goto :base_found
exit /b 1

:base_found
echo    [found]  interpreter %BASE_PY%
goto :eof

:confirm
if "%ASSUME_YES%"=="1" exit /b 0
echo.
echo    --apply will install Ollama when it is missing, download the model
echo    sources listed in config/models.yaml, clone llama.cpp, and build it
echo    with MSVC. That is tens of GB and can take a long while.
echo.
set "REPLY="
set /p "REPLY=Type the word apply to continue: "
if /i not "%REPLY%"=="apply" exit /b 1
exit /b 0

:python_env
if not exist "%VENV_PY%" call :run %BASE_PY% -m venv "%ROOT%.venv"
if errorlevel 1 exit /b 1
if not exist "%VENV_PY%" if "%MODE%"=="apply" exit /b 1
call :run "%VENV_PY%" -m pip install -e ".[dev]"
if errorlevel 1 exit /b 1
if exist "%ROOT%.env" goto :env_present
call :run copy ".env.example" ".env"
if errorlevel 1 exit /b 1
echo    [note]   .env now exists with non-secret defaults. Add a vendor key
echo             only if you want that cloud model offered. Never commit it.
exit /b 0

:env_present
echo    [skip]   .env already exists and was left untouched
exit /b 0

:model_sources
rem The fetch list is printed only once the package is installed, because
rem setup_ollama.py needs PyYAML to read config/models.yaml at all.
if "%MODE%"=="apply" if exist "%VENV_PY%" "%VENV_PY%" scripts\setup_ollama.py %PULL_ARGS% --dry-run
echo.
call :run "%VENV_PY%" scripts\setup_ollama.py %PULL_ARGS%
if errorlevel 1 exit /b 1
echo    [note]   setup_ollama.py installs Ollama through winget when absent,
echo             starts it, pulls each source and imports the two Hugging
echo             Face GGUF files under the names the registry uses.
exit /b 0

:native_runtime
if "%SKIP_NATIVE%"=="1" goto :native_skipped
if exist "%SERVER_EXE%" goto :native_present
if "%HAVE_GIT%"=="0" goto :native_no_git
if not exist "%VSWHERE%" goto :native_no_msvc
if not exist "%ROOT%%CHECKOUT%\.git" call :run git clone "%LLAMA_REPO%" "%CHECKOUT%"
if errorlevel 1 exit /b 1
call :run git -C "%CHECKOUT%" checkout %PINNED%
if errorlevel 1 exit /b 1
call :run "%VENV_PY%" scripts\build_sharded_llama_cpp.py --checkout "%CHECKOUT%" --build-dir build
if errorlevel 1 exit /b 1
exit /b 0

:native_present
echo    [skip]   the native runtime is already built at %BIN_DIR%
exit /b 0

:native_skipped
echo    [skip]   --skip-native given, so llama.cpp was not cloned or built.
goto :native_tail

:native_no_git
echo    [skip]   git is not on PATH, so llama.cpp cannot be cloned here.
goto :native_tail

:native_no_msvc
echo    [skip]   no Visual Studio C++ toolset found at %VSWHERE%.
echo             Install Desktop development with C++ and re-run this file,
echo             or use an external engine or a cloud profile instead.
:native_tail
echo             The service still runs: it answers from the profiles you
echo             enable under backends.external and from cloud providers.
echo             The sixteen native-sharded profiles will refuse until the
echo             runtime exists. See the Windows setup section of README.md.
exit /b 0

:shard_artifacts
if not exist "%SPLITTER_EXE%" goto :shards_skipped
call :run "%VENV_PY%" scripts\inventory_shards.py --context %CONTEXT%
if errorlevel 1 exit /b 1
call :run "%VENV_PY%" scripts\generate_runtime_shards.py %SHARD_ARGS%
if errorlevel 1 exit /b 1
echo    [note]   Sidecars land in data\runtime_shards and are ignored by Git.
echo             Generating a set costs about the size of its source GGUF,
echo             so pass --shards to limit this to the profiles you want.
exit /b 0

:shards_skipped
echo    [skip]   %BIN_DIR%\llama-gguf-split.exe is not present, so no sidecars
echo             were generated. Re-run this file after the native build.
exit /b 0

:start_chat
call :run "%VENV_PY%" scripts\launch_chat.py --port %PORT%
if errorlevel 1 exit /b 1
echo    [note]   launch_chat.py refuses a stale server on the port instead of
echo             opening a page with no layout, and adopts an llama-server
echo             already running, so a restart costs no model load time.
exit /b 0

rem --------------------------------------------------------------------------
rem  Runner: prints the command, executes it only in apply mode
rem --------------------------------------------------------------------------

:run
set "CMD=%*"
echo    [%MODE%]  %CMD%
if "%MODE%"=="plan" exit /b 0
call %CMD%
if errorlevel 1 exit /b 1
exit /b 0

:usage
echo.
echo   setup_all.bat [mode] [steps]
echo.
echo     (no flag)        print every command, change nothing   - default
echo     --apply          run the commands
echo     --yes            skip the confirmation prompt
echo     --skip-native    do not clone or build llama.cpp
echo     --pull   "a,b"   fetch only these registry model sources
echo     --shards "a b"   generate sidecars only for these profiles
echo     --port   N       chat port to open, default 7777
echo     --help           this text
echo.
goto :end

:declined
echo.
echo    Nothing was installed and nothing was downloaded.
echo    Re-run with --apply and type apply at the prompt.
goto :end

:not_a_repo
echo    setup_all.bat must sit in the LiteResident repository root next to
echo    config\settings.yaml. It found neither, so it stopped before running
echo    anything. Clone the repository and run it from inside that folder.
goto :end

:no_python
echo.
echo =================================================================
echo    No Python 3.11 or newer interpreter was found.
echo.
echo    Checked the virtualenv at .venv\Scripts\python.exe, then these
echo    absolute locations, because a double-clicked batch file does not
echo    inherit the PATH of an opened terminal:
echo.
echo        %%LOCALAPPDATA%%\Programs\Python\Python311 to 313
echo        %%ProgramFiles%%\Python311 to 313
echo        the py launcher, then python
echo.
echo    Install Python 3.11 or newer, or point this run at it:
echo.
echo        set LITERESIDENT_PYTHON=C:\path\to\python.exe
echo        setup_all.bat --apply
echo.
echo    Nothing was installed and nothing was downloaded.
echo =================================================================
goto :end

:failed
echo.
echo =================================================================
echo    Setup stopped during: %PHASE%
echo.
echo    Nothing in that step was left half-applied in a way that needs
echo    cleaning up: the virtualenv, .env, the Ollama blob store, the
echo    llama.cpp checkout and data\runtime_shards are all reused, so
echo    fixing the cause and re-running the same command continues from
echo    here instead of repeating finished work.
echo.
echo    Resume with:  setup_all.bat --apply --yes
echo =================================================================
goto :end

:end
endlocal
