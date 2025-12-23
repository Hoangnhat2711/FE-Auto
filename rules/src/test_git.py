import subprocess

def get_git_info(repo_path):
    def run_git_command(cmd):
        return subprocess.check_output(cmd, cwd=repo_path, stderr=subprocess.DEVNULL).strip().decode("utf-8")

    branch = run_git_command(["git", "rev-parse", "--abbrev-ref", "HEAD"])

    commit_hash = run_git_command(["git", "rev-parse", "HEAD"])

    commit_message = run_git_command(["git", "log", "-1", "--pretty=%B"])

    try:
        version = run_git_command(["git", "describe", "--tags", "--abbrev=0"])
    except subprocess.CalledProcessError:
        version = run_git_command(["git", "rev-parse", "--short", "HEAD"])

    commit_message = commit_message.replace("\n"," ")
    return {
        "branch": branch,
        "commit_hash": commit_hash,
        "commit_message": commit_message,
        "version": version
    }


if __name__ == "__main__":
    info = get_git_info("./eme-ai")
    # message = .replace("\n"," ")
    print(f"Branch: {info['branch']}")
    print(f"Commit: {info['commit_hash']}")
    print(f"Message: {info['commit_message']}")
    print(f"Version: {info['version']}")
