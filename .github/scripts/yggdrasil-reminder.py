import difflib
import json
import os
from pathlib import Path
import re
import subprocess


SOURCE_REPO = "jolars/libslope"
SOURCE_URL = f"https://github.com/{SOURCE_REPO}"
RECIPE_PATH = "S/slope/build_tarballs.jl"
RECIPE_URL = f"https://github.com/JuliaPackaging/Yggdrasil/blob/master/{RECIPE_PATH}"
RECIPE_RAW_URL = (
    f"https://raw.githubusercontent.com/JuliaPackaging/Yggdrasil/master/{RECIPE_PATH}"
)
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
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


def recipe_diff(recipe, version, commit):
    versions = list(VERSION_LINE.finditer(recipe))
    pins = list(SOURCE_PIN.finditer(recipe))
    if len(versions) != 1 or len(pins) != 1:
        raise ValueError("Could not identify the version and libslope pin in the Yggdrasil recipe.")

    current_version = versions[0].group(2)
    if current_version == version and pins[0].group(2) != commit:
        raise ValueError(f"Yggdrasil already uses v{version} with a different commit.")
    if tuple(map(int, current_version.split("."))) >= tuple(map(int, version.split("."))):
        return "", current_version

    updated = VERSION_LINE.sub(rf'\g<1>{version}"', recipe)
    updated = SOURCE_PIN.sub(rf'\g<1>{commit}"', updated)
    diff = difflib.unified_diff(
        recipe.splitlines(keepends=True), updated.splitlines(keepends=True),
        fromfile=f"a/{RECIPE_PATH}", tofile=f"b/{RECIPE_PATH}", n=1,
    )
    return "".join(diff), current_version


def main():
    tag = os.environ["RELEASE_TAG"]
    if not re.fullmatch(rf"v{VERSION}", tag):
        raise ValueError("Enter a stable libslope tag such as v7.0.0.")

    commit_url = f"https://api.github.com/repos/{SOURCE_REPO}/commits/tags/{tag}"
    release_commit = json.loads(get_public_url(commit_url))
    commit = release_commit.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"GitHub did not return a commit SHA for {tag}.")
    diff, current_version = recipe_diff(get_public_url(RECIPE_RAW_URL), tag[1:], commit)
    summary = Path(os.environ["GITHUB_STEP_SUMMARY"])
    if not diff:
        summary.write_text(f"The [Yggdrasil recipe]({RECIPE_URL}) already targets v{current_version}.\n")
        return

    title = f"Update slope_jll for libslope {tag}"
    body = f"""[libslope {tag}]({SOURCE_URL}/releases/tag/{tag}) is available.
The [Yggdrasil recipe]({RECIPE_URL}) currently targets v{current_version}.

- [ ] Review the release notes and CxxWrap dependencies, then submit the Yggdrasil PR.
- [ ] Once General lists the new `slope_jll`, test [SLOPE.jl](https://github.com/jolars/SLOPE.jl)
  with it and update `[compat]` if the package requires the new binary.

```diff
{diff}```
"""
    summary.write_text(f"## {title}\n\n{body}")
    if os.environ["CREATE_ISSUE"] != "true":
        return

    repository = os.environ["GITHUB_REPOSITORY"]
    issues = subprocess.check_output(
        [
            "gh", "api", "--paginate", f"repos/{repository}/issues?state=all&per_page=100",
            "--jq", '.[] | select(.pull_request == null) | [.title, .html_url] | @tsv',
        ],
        text=True,
    )
    for issue in issues.splitlines():
        issue_title, url = issue.split("\t", 1)
        if issue_title == title:
            with summary.open("a") as output:
                output.write(f"\n[Existing reminder]({url})\n")
            return

    url = subprocess.check_output(
        [
            "gh", "api", "--method", "POST", f"repos/{repository}/issues",
            "-f", "assignees[]=jolars", "-f", f"title={title}", "-f", f"body={body}",
            "--jq", ".html_url",
        ],
        text=True,
    ).strip()
    with summary.open("a") as output:
        output.write(f"\n[Reminder issue]({url})\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
