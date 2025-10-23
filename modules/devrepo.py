from .common_imports import *

def _dev_episode(repo: str, extra_args: str | None = None, timeout_sec: int = 1200) -> Tuple[bool, Dict[str, Any]]:
    """Run one dev loop episode on a repo; return (ok, info)."""
    root = Path(__file__).resolve().parents[3]
    dev_script = root / 'scripts' / 'loops' / 'run_loop_dev.py'
    if not dev_script.exists():
        return False, {"error": "dev_script_not_found", "path": str(dev_script)}
    cmd = f"python {dev_script} --repo {repo} --apply-meta"
    if extra_args and extra_args.strip():
        cmd = f"{cmd} {extra_args.strip()}"
    try:
        p = subprocess.run(shlex.split(cmd), cwd=str(root), capture_output=True, text=True, timeout=timeout_sec)
        ok = (p.returncode == 0)
        info = {"returncode": p.returncode, "stdout": p.stdout[-2000:], "stderr": p.stderr[-1000:]}
        return ok, info
    except Exception as e:
        return False, {"error": str(e)}

def _ensure_local_repo(local_uri: str) -> str:
    """Ensure a local:/abs/path repo directory exists; return normalized URI."""
    try:
        if local_uri.startswith("local:"):
            p = Path(local_uri.split(":", 1)[1]).resolve()
            p.mkdir(parents=True, exist_ok=True)
            # Optionally seed a README to keep directory non-empty
            readme = p / "README.md"
            if not readme.exists():
                try:
                    readme.write_text("selfplay scratch repo\n", encoding="utf-8")
                except Exception:
                    pass
            # Initialize a minimal git repo so dev loop patch/apply works
            try:
                if not (p / ".git").exists():
                    import subprocess as _sp  # type: ignore
                    _sp.run(["git", "init"], cwd=str(p), check=False, capture_output=True)
                    # Configure a local identity if not set
                    _sp.run(["git", "config", "user.email", "selfplay@peytontolbert.com"], cwd=str(p), check=False, capture_output=True)
                    _sp.run(["git", "config", "user.name", "Selfplay"], cwd=str(p), check=False, capture_output=True)
                    # Seed a trivial file to allow diffs (no tests to avoid masking failures)
                    seed = p / "main.py"
                    if not seed.exists():
                        try:
                            seed.write_text("def hello():\n    return 'hello'\n", encoding="utf-8")
                        except Exception:
                            pass
                    _sp.run(["git", "add", "."], cwd=str(p), check=False, capture_output=True)
                    _sp.run(["git", "commit", "-m", "init selfplay scratch"], cwd=str(p), check=False, capture_output=True)
            except Exception:
                pass
            # Do not auto-seed tests; leave repo empty so real tests must be provided
            return f"local:{str(p)}"
    except Exception:
        pass
    return local_uri

def _is_local_repo_usable(local_uri: str) -> bool:
    """Heuristic: a local repo is usable if it contains a .git dir or more than a trivial README."""
    try:
        if not local_uri.startswith("local:"):
            return True
        p = Path(local_uri.split(":", 1)[1]).resolve()
        if not p.exists():
            return False
        if (p / ".git").exists():
            return True
        # Count non-hidden files
        count = 0
        for child in p.iterdir():
            if child.name.startswith("."):
                continue
            if child.is_file() and child.name.lower() == "readme.md":
                # ignore seed readme
                continue
            count += 1
            if count >= 1:
                return True
        return False
    except Exception:
        return False

