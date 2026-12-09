import difflib
import json
import os
from pathlib import Path
import re
import subprocess


SOURCE_REPO = "jolars/libslope"
SOURCE_URL = f"https://github.com/{SOURCE_REPO}"
SOURCE_API = f"https://api.github.com/repos/{SOURCE_REPO}"
RECIPE_PATH = "S/slope/build_tarballs.jl"
RECIPE_URL = f"https://github.com/JuliaPackaging/Yggdrasil/blob/master/{RECIPE_PATH}"
RECIPE_RAW_URL = (
    f"https://raw.githubusercontent.com/JuliaPackaging/Yggdrasil/master/{RECIPE_PATH}"
)
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
ISSUE_TITLE = "Update slope_jll in Yggdrasil"
ISSUE_VERSION = re.compile(rf"^<!-- libslope-yggdrasil: v({VERSION}) -->")
VERSION_LINE = re.compile(rf'^(version[ \t]*=[ \t]*v")({VERSION})"', re.MULTILINE)
SOURCE_PIN = re.compile(
    rf'(GitSource\(\s*"{re.escape(SOURCE_URL)}\.git",\s*")([0-9a-f]{{40}})"'
)


def get_public_url(url):
    return subprocess.check_output(
        [
            "curl", "--fail", "--silent", "--show-error", "--retry", "3",
            "--max-time", "15", url,
        ],
        text=True,
    )


def version_key(version):
    return tuple(map(int, version.split(".")))


def recipe_diff(recipe, version, commit):
    versions = list(VERSION_LINE.finditer(recipe))
    pins = list(SOURCE_PIN.finditer(recipe))
    if len(versions) != 1 or len(pins) != 1:
        raise ValueError("Could not identify the version and libslope pin in the Yggdrasil recipe.")

    current_version = versions[0].group(2)
    if current_version == version and pins[0].group(2) != commit:
        raise ValueError(f"Yggdrasil already uses v{version} with a different commit.")
    if version_key(current_version) >= version_key(version):
        return "", current_version

    updated = VERSION_LINE.sub(rf'\g<1>{version}"', recipe)
    updated = SOURCE_PIN.sub(rf'\g<1>{commit}"', updated)
    diff = difflib.unified_diff(
        recipe.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile=f"a/{RECIPE_PATH}", tofile=f"b/{RECIPE_PATH}", n=1,
    )
    return "".join(diff), current_version


def update_tracking_issue(repository, version, body):
    endpoint = f"repos/{repository}/issues"
    pages = json.loads(subprocess.check_output(
        ["gh", "api", "--paginate", "--slurp", f"{endpoint}?state=all&per_page=100"],
        text=True,
    ))
    for page in pages:
        for issue in page:
            author = (issue.get("user") or {}).get("login")
            tracked_version = ISSUE_VERSION.match(issue.get("body") or "")
            if author != "github-actions[bot]" or "pull_request" in issue or not tracked_version:
                continue
            if version_key(tracked_version[1]) >= version_key(version):
                return issue["html_url"]

            return subprocess.check_output(
                [
                    "gh", "api", "--method", "PATCH", f"{endpoint}/{issue['number']}",
                    "-f", f"body={body}", "-f", "state=open", "--jq", ".html_url",
                ],
                text=True,
            ).strip()

    return subprocess.check_output(
        [
            "gh", "api", "--method", "POST", endpoint,
            "-f", "assignees[]=jolars", "-f", f"title={ISSUE_TITLE}", "-f", f"body={body}",
            "--jq", ".html_url",
        ],
        text=True,
    ).strip()


def main():
    tag = json.loads(get_public_url(f"{SOURCE_API}/releases/latest")).get("tag_name", "")
    if not re.fullmatch(rf"v{VERSION}", tag):
        raise ValueError(f"Unexpected libslope release tag {tag!r}.")

    version = tag[1:]
    release_commit = json.loads(get_public_url(f"{SOURCE_API}/commits/tags/{tag}"))
    commit = release_commit.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"GitHub did not return a commit SHA for {tag}.")
    diff, current_version = recipe_diff(get_public_url(RECIPE_RAW_URL), version, commit)
    summary = Path(os.environ["GITHUB_STEP_SUMMARY"])
    if not diff:
        summary.write_text(f"The [Yggdrasil recipe]({RECIPE_URL}) already targets v{current_version}.\n")
        return

    body = f"""<!-- libslope-yggdrasil: {tag} -->
[libslope {tag}]({SOURCE_URL}/releases/tag/{tag}) is available.
The [Yggdrasil recipe]({RECIPE_URL}) currently targets v{current_version}.

- [ ] Review the release notes and CxxWrap dependencies, then submit the Yggdrasil PR.
- [ ] Once General lists the new `slope_jll`, test [SLOPE.jl](https://github.com/jolars/SLOPE.jl)
  with it and update `[compat]` if the package requires the new binary.

```diff
{diff}```
"""
    summary.write_text(f"## {ISSUE_TITLE}\n\n{body}")
    if os.environ["UPDATE_ISSUE"] == "true":
        url = update_tracking_issue(os.environ["GITHUB_REPOSITORY"], version, body)
        with summary.open("a") as output:
            output.write(f"\n[Tracking issue]({url})\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
