
"""Launcher terpadu untuk menjalankan Phase 6 Portfolio Projects."""
import subprocess
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

PROJECTS = [
    ("P01 Research Assistant", "Project 01 - AI Research Assistant", "http://localhost:8501"),
    ("P02 Autonomous Agent", "Project 02 - Autonomous AI Agent", "http://localhost:8502"),
    ("P03 Content Studio", "Project 03 - Multi-Agent Content Studio", "http://localhost:8503"),
]


def main():
    processes = []

    print("=" * 65)
    print("Menjalankan Phase 6 Portfolio Projects (P01 - P03)")
    print("=" * 65)

    try:
        for name, folder, url in PROJECTS:
            project_dir = BASE_DIR / folder
            python_exe = project_dir / ".venv" / "Scripts" / "python.exe"
            script = project_dir / "run.py"

            if not project_dir.is_dir():
                raise FileNotFoundError(f"Folder tidak ditemukan: {project_dir}")

            if not python_exe.is_file():
                raise FileNotFoundError(f"Virtual environment tidak ditemukan: {python_exe}")

            if not script.is_file():
                raise FileNotFoundError(f"File run.py tidak ditemukan: {script}")

            print(f"\n-> Memulai {name}")
            print(f"   URL: {url}")

            process = subprocess.Popen(
                [str(python_exe), str(script)],
                cwd=str(project_dir)
            )
            processes.append(process)
            time.sleep(2)

        print("\nSemua project sudah dijalankan.")
        print("Tekan Ctrl+C untuk menghentikan semuanya.")

        while any(p.poll() is None for p in processes):
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nMenghentikan semua project...")

    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()

        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
