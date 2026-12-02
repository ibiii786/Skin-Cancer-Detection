"""
One-click launcher for the Skin Cancer Detection website.

Started by "Start Skin Cancer Detection.bat". The computer does not need Python or
anything else installed:
  * ZIP package: Python (python311) and all libraries (venv311) ship inside the project.
  * GitHub download: the .bat downloads a private Python into
    %LOCALAPPDATA%\SkinCancerDetection, and this script installs the libraries there
    (a short folder, because TensorFlow's file paths are too long for most download
    folders) and downloads the trained model from the GitHub release.

What it does, in order:
  1. Checks the computer (64-bit Windows 10/11).
  2. Prepares the Python environment (creates it on the first start if needed).
  3. Makes sure the Microsoft Visual C++ runtime that TensorFlow needs is available
     (uses the bundled copy; downloads Microsoft's installer only as a last resort),
     installs / checks every Python package the website needs, and downloads the
     trained AI model if it is not there yet.
  4. Prepares the database (with the site's example pages on a new database).
  5. Starts the website and loads the AI model.
  6. Opens Google Chrome (installing it if missing; Microsoft Edge as a fallback)
     in its own profile, already signed in and on the Diagnosis page.

Closing the black window stops the website.
Everything is logged to launcher/launcher.log and launcher/server.log.
"""
import os
import sys
import time
import json
import shutil
import socket
import secrets
import platform
import subprocess
import urllib.request

LAUNCHER_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(LAUNCHER_DIR)
USER_HOME = os.path.join(os.environ.get('LOCALAPPDATA', APP_DIR), 'SkinCancerDetection')
if os.path.exists(os.path.join(APP_DIR, 'python311', 'python.exe')):   # ZIP package: everything bundled
    PY_HOME = os.path.join(APP_DIR, 'python311')
    VENV = os.path.join(APP_DIR, 'venv311')
else:                                                                   # GitHub download: private copy in AppData
    PY_HOME = os.path.join(USER_HOME, 'python311')
    VENV = os.path.join(USER_HOME, 'venv')
BASE_PY = os.path.join(PY_HOME, 'python.exe')
VENV_PY = os.path.join(VENV, 'Scripts', 'python.exe')
RUNTIME_DIR = os.path.join(LAUNCHER_DIR, 'vcruntime')
LOG_FILE = os.path.join(LAUNCHER_DIR, 'launcher.log')
SERVER_LOG = os.path.join(LAUNCHER_DIR, 'server.log')
READY_MARKER = os.path.join(LAUNCHER_DIR, 'ready.json')
TEMP_DIR = os.path.join(os.environ.get('TEMP', LAUNCHER_DIR), 'SkinCancerDetection')
PROFILE_DIR = os.path.join(USER_HOME, 'ChromeProfile')
MODEL_FILE = os.path.join(APP_DIR, 'skin_lesion_classifier.h5')
MODEL_URL = 'https://github.com/ibiii786/Skin-Cancer-Detection/releases/download/model-v1/skin_lesion_classifier.h5'
MODEL_SIZE = 532807768
DB_FILE = os.path.join(APP_DIR, 'db.sqlite3')

VC_REDIST_URL = 'https://aka.ms/vs/17/release/vc_redist.x64.exe'
CHROME_URL = 'https://dl.google.com/chrome/install/latest/chrome_installer.exe'
RUNTIME_DLLS = ['vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_1.dll',
                'msvcp140_2.dll', 'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll', 'concrt140.dll']
CHECK_IMPORTS = 'import django, jazzmin, PIL, numpy, sklearn, h5py, tensorflow; print("IMPORTS-OK")'
PIP_SHOW = ('Collecting', 'Downloading', 'Installing collected', 'Successfully installed', 'ERROR')
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW


# ---------------------------------------------------------------- output helpers
def log(msg):
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')
    except OSError:
        pass


def say(msg=''):
    print(msg, flush=True)
    log(msg)


def step(n, total, msg):
    say(f'  [{n}/{total}] {msg}')


def ok(msg='OK'):
    say(f'        {msg}')


class Fail(Exception):
    """A problem we can explain to the user in plain words."""


def fail_screen(title, detail):
    say('')
    say('  ' + '=' * 66)
    say('   SOMETHING WENT WRONG: ' + title)
    say('  ' + '=' * 66)
    for line in detail.splitlines():
        say('   ' + line)
    say('')
    say('   Technical details were saved in:')
    say('   ' + LOG_FILE)
    say('')
    try:
        input('   Press Enter to close this window...')
    except EOFError:
        pass


def clean_env(**extra):
    env = dict(os.environ)
    for k in ('PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONUSERBASE', 'VIRTUAL_ENV', '__PYVENV_LAUNCHER__'):
        env.pop(k, None)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONNOUSERSITE'] = '1'
    env['TF_CPP_MIN_LOG_LEVEL'] = '2'
    env['TF_ENABLE_ONEDNN_OPTS'] = '1'
    env.update(extra)
    return env


def run(cmd, timeout=None, **kw):
    log('RUN ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout, env=clean_env(), cwd=APP_DIR, creationflags=NO_WINDOW, **kw)
    log(f'EXIT {r.returncode}\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}')
    return r


def internet_ok():
    for host in ('www.microsoft.com', 'dl.google.com', 'pypi.org'):
        try:
            socket.create_connection((host, 443), timeout=5).close()
            return True
        except OSError:
            continue
    return False


def download(url, dest, label):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    say(f'        Downloading {label} ...')
    part = dest + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        done, last = 0, -10
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = done * 100 // total
                if pct >= last + 10:
                    print(f'          {pct}%', flush=True)
                    last = pct
    os.replace(part, dest)
    log(f'downloaded {url} -> {dest} ({done} bytes)')


# ---------------------------------------------------------------- checks
def check_windows():
    if os.name != 'nt':
        raise Fail('Unsupported system', 'This package only runs on Windows 10 or Windows 11.')
    if platform.machine().upper() not in ('AMD64', 'X86_64', 'ARM64'):
        raise Fail('32-bit Windows', 'This program needs 64-bit Windows 10 or Windows 11.')
    build = sys.getwindowsversion()
    if build.major < 10:
        raise Fail('Windows is too old', 'This program needs Windows 10 or Windows 11.')
    ok(f'Windows {"11" if build.build >= 22000 else "10"} (64-bit)')


def check_files():
    missing = [p for p in (BASE_PY, os.path.join(APP_DIR, 'manage.py'),
                           os.path.join(APP_DIR, 'requirements.txt')) if not os.path.exists(p)]
    if missing:
        raise Fail('Program files are missing',
                   'Some files of the project are missing:\n  ' + '\n  '.join(missing) +
                   '\n\nExtract the whole ZIP file again (right-click > Extract All...)\n'
                   'and start "Start Skin Cancer Detection.bat" from the extracted folder.')
    ok('All program files present')


def pip_install(*args):
    """Run pip in the website's environment and show its progress lines."""
    cmd = [VENV_PY, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input',
           '--no-cache-dir', '--progress-bar', 'off', *args]
    log('RUN ' + ' '.join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding='utf-8', errors='replace', env=clean_env(), cwd=APP_DIR,
                            creationflags=NO_WINDOW)
    tail = []
    for line in proc.stdout:
        line = line.rstrip()
        log(line)
        tail = (tail + [line])[-30:]
        if line.lstrip().startswith(PIP_SHOW):
            print('          ' + line.strip()[:100], flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise Fail('Could not install the Python packages',
                   'Check the internet connection and start the program again.\n\n' + '\n'.join(tail[-12:]))


def need_internet(what):
    if not internet_ok():
        raise Fail('No internet connection',
                   f'The first start needs the internet to download {what}.\n'
                   'Connect this computer to the internet and start the program again.')


def ensure_venv():
    """Create the website's Python environment on the first start (GitHub download)."""
    if os.path.exists(VENV_PY):
        fix_venv_paths()
        return False
    need_internet('the AI libraries (about 600 MB)')
    say('        Creating the Python environment ...')
    r = run([BASE_PY, '-m', 'venv', VENV], timeout=600)
    if r.returncode != 0 or not os.path.exists(VENV_PY):
        raise Fail('Could not create the Python environment', (r.stdout + r.stderr)[-1500:])
    ok('Python environment created in ' + VENV)
    return True


def install_packages():
    say('        Installing the AI libraries: Django, TensorFlow, scikit-learn ...')
    say('        (about 600 MB to download; 5-20 minutes, only on the first start)')
    pip_install('-r', os.path.join(APP_DIR, 'requirements.txt'))
    ok('Python packages installed')


def ensure_model():
    if os.path.exists(MODEL_FILE) and os.path.getsize(MODEL_FILE) == MODEL_SIZE:
        ok('Trained AI model present')
        return
    need_internet('the trained AI model (533 MB)')
    download(MODEL_URL, MODEL_FILE, 'the trained AI model (533 MB, a few minutes)')
    if os.path.getsize(MODEL_FILE) != MODEL_SIZE:
        os.remove(MODEL_FILE)
        raise Fail('The AI model download was incomplete', 'Start the program again to retry the download.')
    ok('Trained AI model downloaded')


def fix_venv_paths():
    """The Python environment stores the folder it lives in; update it for this computer."""
    cfg = os.path.join(VENV, 'pyvenv.cfg')
    want = (f'home = {PY_HOME}\n'
            f'include-system-site-packages = false\n'
            f'version = 3.11.9\n'
            f'executable = {BASE_PY}\n'
            f'command = {BASE_PY} -m venv {VENV}\n')
    try:
        current = open(cfg, encoding='utf-8').read()
    except OSError:
        current = ''
    if current != want:
        with open(cfg, 'w', encoding='utf-8') as f:
            f.write(want)
        log('pyvenv.cfg updated for ' + APP_DIR)
    ok('Python environment set up for this folder')


def system_has_vc_runtime():
    sysdir = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32')
    return all(os.path.exists(os.path.join(sysdir, d)) for d in ('msvcp140.dll', 'msvcp140_1.dll', 'vcruntime140_1.dll'))


def place_bundled_runtime():
    """Copy the bundled Visual C++ runtime next to the Python executables (no install, no admin)."""
    for target in (PY_HOME, os.path.join(VENV, 'Scripts')):
        for dll in RUNTIME_DLLS:
            src, dst = os.path.join(RUNTIME_DIR, dll), os.path.join(target, dll)
            if os.path.exists(src) and (not os.path.exists(dst) or os.path.getsize(src) != os.path.getsize(dst)):
                shutil.copy2(src, dst)
    log('bundled VC++ runtime placed next to python.exe')


def install_vc_redist():
    if not internet_ok():
        raise Fail('Microsoft Visual C++ runtime is missing',
                   'The AI library needs the "Microsoft Visual C++ Redistributable".\n'
                   'Connect this computer to the internet and start the program again;\n'
                   'it will download and install it automatically.')
    exe = os.path.join(TEMP_DIR, 'vc_redist.x64.exe')
    download(VC_REDIST_URL, exe, 'Microsoft Visual C++ Redistributable (about 25 MB)')
    say('        Installing it. If Windows asks "Do you want to allow this app to make changes",')
    say('        click YES.')
    ps = ("Start-Process -FilePath '{}' -ArgumentList '/install','/quiet','/norestart' -Verb RunAs -Wait"
          .format(exe.replace("'", "''")))
    subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', ps],
                   creationflags=NO_WINDOW)


def check_packages(first_run, installed_now=False):
    """Import every library the website needs. Repairs (re)install only when something is broken."""
    if not system_has_vc_runtime():
        place_bundled_runtime()
        ok('Microsoft Visual C++ runtime: using the copy included in this package')
    else:
        ok('Microsoft Visual C++ runtime: already installed on this computer')

    if not first_run:
        ok('Python packages: checked on an earlier start')
        return
    if installed_now:
        install_packages()

    say('        Checking the AI libraries (first start only, can take a minute) ...')
    r = run([VENV_PY, '-c', CHECK_IMPORTS], timeout=600)
    if 'IMPORTS-OK' in r.stdout:
        ok('Python packages: Django, TensorFlow, scikit-learn, NumPy, Pillow all working')
        return

    err = (r.stdout + r.stderr)
    if 'dll' in err.lower() or 'msvcp' in err.lower():
        say('        The Visual C++ runtime does not work yet - installing it from Microsoft.')
        install_vc_redist()
    else:
        say('        Some Python packages are missing or damaged - installing them from the internet.')
        need_internet('the missing Python packages')
        pip_install('-r', os.path.join(APP_DIR, 'requirements.txt'))

    r = run([VENV_PY, '-c', CHECK_IMPORTS], timeout=600)
    if 'IMPORTS-OK' not in r.stdout:
        raise Fail('The AI libraries do not load on this computer', (r.stdout + r.stderr)[-1500:])
    ok('Python packages: working')


def prepare_database():
    new_db = not os.path.exists(DB_FILE)
    r = run([VENV_PY, 'manage.py', 'migrate', '--noinput'], timeout=300)
    if r.returncode != 0:
        raise Fail('Could not prepare the database', (r.stdout + r.stderr)[-1500:])
    if new_db:
        r = run([VENV_PY, 'manage.py', 'loaddata', 'site_content'], timeout=300)
        if r.returncode == 0:
            ok('New database created with the skin-condition and health-topic pages')
        else:
            say('        Warning: the example pages (skin conditions, health topics) could not be loaded.')
    ok('Database ready')


def free_port(start=8000, end=8100):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    raise Fail('No free network port', 'Ports 8000-8099 on this computer are all in use.\nRestart the computer and try again.')


def start_server(port, token):
    out = open(SERVER_LOG, 'w', encoding='utf-8', errors='replace')
    env = clean_env(SKIN_DEMO_TOKEN=token, SKIN_WARMUP='1', PYTHONUNBUFFERED='1')
    proc = subprocess.Popen([VENV_PY, 'manage.py', 'runserver', f'127.0.0.1:{port}', '--noreload'],
                            cwd=APP_DIR, env=env, stdout=out, stderr=subprocess.STDOUT)
    log(f'server pid {proc.pid} on port {port}')
    return proc


def server_log_text():
    try:
        return open(SERVER_LOG, encoding='utf-8', errors='replace').read()
    except OSError:
        return ''


def wait_for_server(proc, port, timeout=180):
    url = f'http://127.0.0.1:{port}/'
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise Fail('The website stopped while starting', server_log_text()[-1500:])
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    ok('Website is running')
                    return
        except Exception:
            pass
        time.sleep(1)
    raise Fail('The website did not start in time', server_log_text()[-1500:])


def wait_for_model(proc, timeout=300):
    deadline = time.time() + timeout
    shown = False
    while time.time() < deadline:
        text = server_log_text()
        if 'AI model loaded and ready.' in text:
            ok('AI model loaded')
            return
        if 'model warm-up failed' in text or 'Failed to load model' in text:
            say('        Warning: the AI model could not be preloaded; see launcher\\server.log')
            return
        if proc.poll() is not None:
            raise Fail('The website stopped while loading the AI model', text[-1500:])
        if not shown:
            say('        (this takes about 30-60 seconds)')
            shown = True
        time.sleep(1)
    say('        The AI model is still loading; the first result may take a little longer.')


# ---------------------------------------------------------------- browser
def _app_path(exe_name):
    try:
        import winreg
    except ImportError:
        return None
    key = r'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\\' + exe_name
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for flag in (0, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | flag) as k:
                    val = winreg.QueryValue(k, None).strip('"')
                    if val and os.path.exists(val):
                        return val
            except OSError:
                continue
    return None


def find_chrome():
    found = _app_path('chrome.exe')
    if found:
        return found
    for base in (os.environ.get('ProgramFiles'), os.environ.get('ProgramFiles(x86)'), os.environ.get('LOCALAPPDATA')):
        if base:
            p = os.path.join(base, 'Google', 'Chrome', 'Application', 'chrome.exe')
            if os.path.exists(p):
                return p
    return None


def find_edge():
    found = _app_path('msedge.exe')
    if found:
        return found
    for base in (os.environ.get('ProgramFiles(x86)'), os.environ.get('ProgramFiles')):
        if base:
            p = os.path.join(base, 'Microsoft', 'Edge', 'Application', 'msedge.exe')
            if os.path.exists(p):
                return p
    return None


def install_chrome():
    if not internet_ok():
        return None
    exe = os.path.join(TEMP_DIR, 'chrome_installer.exe')
    try:
        download(CHROME_URL, exe, 'Google Chrome')
        say('        Installing Google Chrome (1-3 minutes) ...')
        subprocess.run([exe, '/silent', '/install'], timeout=900)
    except Exception as e:
        log(f'chrome install failed: {e}')
        return None
    for _ in range(60):
        found = find_chrome()
        if found:
            return found
        time.sleep(2)
    return None


def get_browser():
    chrome = find_chrome()
    if chrome:
        ok('Google Chrome found')
        return chrome, 'Google Chrome'
    say('        Google Chrome is not installed - installing it now.')
    chrome = install_chrome()
    if chrome:
        ok('Google Chrome installed')
        return chrome, 'Google Chrome'
    edge = find_edge()
    if edge:
        ok('Could not install Chrome; using Microsoft Edge instead')
        return edge, 'Microsoft Edge'
    ok('Using the default web browser')
    return None, 'your web browser'


def open_browser(exe, url):
    if exe:
        os.makedirs(PROFILE_DIR, exist_ok=True)
        subprocess.Popen([exe, f'--user-data-dir={PROFILE_DIR}', '--no-first-run',
                          '--no-default-browser-check', '--start-maximized', '--new-window', url])
    else:
        import webbrowser
        webbrowser.open(url)


# ---------------------------------------------------------------- main
def main():
    os.system('')  # enable colours / clean console on Windows 10+
    log('=' * 60)
    log(f'launch from {APP_DIR}; python {sys.version}')
    say('')
    say('  ==================================================================')
    say('     SKIN CANCER DETECTION  -  starting, please wait ...')
    say('  ==================================================================')
    say('     Everything is prepared automatically. Do not close this window.')
    say('')

    try:
        marker = json.load(open(READY_MARKER, encoding='utf-8'))
    except (OSError, ValueError):
        marker = {}
    first_run = marker.get('app_dir') != APP_DIR

    total = 6
    step(1, total, 'Checking this computer')
    check_windows()
    check_files()

    step(2, total, 'Preparing Python')
    created = ensure_venv()

    step(3, total, 'Checking required software and the AI model')
    check_packages(first_run or created, installed_now=created)
    ensure_model()

    step(4, total, 'Preparing the database')
    prepare_database()
    try:
        json.dump({'app_dir': APP_DIR, 'time': time.ctime()}, open(READY_MARKER, 'w', encoding='utf-8'))
    except OSError:
        pass

    step(5, total, 'Starting the website and loading the AI model')
    token = secrets.token_urlsafe(32)
    port = free_port()
    proc = start_server(port, token)
    try:
        wait_for_server(proc, port)
        wait_for_model(proc)

        step(6, total, 'Opening the browser')
        exe, name = get_browser()
        if os.environ.get('SKIN_NO_BROWSER') != '1':
            open_browser(exe, f'http://127.0.0.1:{port}/accounts/demo-login/?token={token}')

        say('')
        say('  ==================================================================')
        say('     READY!  The website is open in ' + name + '.')
        say('')
        say('     Website address:  http://127.0.0.1:' + str(port) + '/')
        say('     To check a skin image: Diagnosis > choose an image > Submit.')
        say('     Sample images are in the "Sample Images" folder.')
        say('')
        say('     KEEP THIS WINDOW OPEN while using the website.')
        say('     When you are finished, close this window to stop the website.')
        say('  ==================================================================')
        proc.wait()
        raise Fail('The website stopped unexpectedly', server_log_text()[-1500:])
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == '__main__':
    try:
        main()
    except Fail as e:
        log('FAIL ' + e.args[0] + '\n' + (e.args[1] if len(e.args) > 1 else ''))
        fail_screen(e.args[0], e.args[1] if len(e.args) > 1 else '')
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as e:
        import traceback
        log(traceback.format_exc())
        fail_screen('Unexpected error', f'{type(e).__name__}: {e}')
        sys.exit(1)
