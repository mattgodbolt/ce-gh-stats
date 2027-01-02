import datetime
import json
import os
import subprocess
import typing
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import click
from github import Auth, Github


@dataclass
class Context:
    access_token: str
    _github: Github | None = None

    @property
    def github(self) -> Github:
        if self._github is None:
            self._github = Github(auth=Auth.Token(self.access_token) if self.access_token else None)
        return self._github


@click.group()
@click.pass_context
@click.option(
    "--access-token", default=os.getenv("GITHUB_TOKEN"), help="token to use (defaults to env var GITHUB_TOKEN)"
)
def cli(ctx, access_token: str):
    ctx.obj = Context(access_token=access_token)


def language_bytes(languages: dict) -> dict[str, int]:
    """Keep only the language -> byte count entries (PyGithub >= 2.10 also slips in a "url" key)."""
    return {name: size for name, size in languages.items() if isinstance(size, int)}


@cli.command()
@click.option("--organization", default="compiler-explorer")
@click.option("--project", default="compiler-explorer")
@click.argument("output", type=click.File(mode="a", encoding="utf8"))
@click.pass_obj
def stats(ctx: Context, output: typing.TextIO, organization: str, project: str) -> None:
    """Append JSON information to OUTPUT."""
    org = ctx.github.get_organization(organization)
    repo = org.get_repo(project)
    open_labels = defaultdict(int)
    closed_labels = defaultdict(int)
    # GitHub's issues API returns pull requests too, so label counts cover both
    with click.progressbar(repo.get_issues(state="all"), label="Reading issues") as issue_list:
        for issue in issue_list:
            to_update = open_labels if issue.state == "open" else closed_labels
            for label in issue.labels:
                to_update[label.name] += 1
    head_revision = repo.get_branch(repo.default_branch).commit.sha
    result = {
        "as_of": datetime.datetime.now().isoformat(),
        "head_revision": head_revision,
        "languages": language_bytes(repo.get_languages()),
        "issues": {"open": open_labels, "closed": closed_labels},
        # Note: GitHub's open_issues_count includes open pull requests
        "open_issues_count": repo.open_issues_count,
        # Counted separately rather than in the loop above, as that occasionally stops short
        "open_pull_requests_count": repo.get_pulls(state="open").totalCount,
        "watchers_count": repo.watchers_count,
        "stargazers_count": repo.stargazers_count,
        "forks_count": repo.forks_count,
    }
    json.dump(result, output)
    output.write("\n")


# Only real source code is counted: the repo also holds millions of lines of data (test fixture JSON and asm,
# compiler .properties files) that would swamp everything else.
LOC_LANGUAGES = {
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".py": "Python",
    ".pug": "Pug",
    ".scss": "SCSS",
    ".css": "CSS",
    ".sh": "Shell",
}
# Third-party and machine-generated code has lived in these directories over the years
LOC_EXCLUDED_DIRS = {"ext", "generated", "node_modules", "vendor", "dist"}
LOC_TEST_DIRS = {"test", "cypress"}


def loc_category(path: str) -> tuple[str, str] | None:
    """Map a repo path to (language, "source" | "test"), or None if it shouldn't count as code."""
    parts = PurePosixPath(path)
    language = LOC_LANGUAGES.get(parts.suffix)
    if language is None or LOC_EXCLUDED_DIRS.intersection(parts.parts[:-1]) or ".min." in parts.name:
        return None
    # Before the asm docs were moved under generated/ they were written straight into lib/ and static/
    if parts.name.startswith("asm-docs") and parts.suffix == ".js":
        return None
    return language, "test" if parts.parts[0] in LOC_TEST_DIRS else "source"


def count_non_blank_lines(data: bytes) -> int:
    return sum(1 for line in data.splitlines() if line.strip())


def _git(repo_dir: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo_dir), *args], input=stdin, capture_output=True, check=True).stdout


def update_clone(repo_dir: Path, url: str) -> None:
    """Make repo_dir a bare clone of url with its default branch up to date."""
    if not (repo_dir / "HEAD").exists():
        click.echo(f"Cloning {url} into {repo_dir}")
        subprocess.run(["git", "clone", "--bare", "--quiet", url, str(repo_dir)], check=True)
        return
    branch = _git(repo_dir, "symbolic-ref", "--short", "HEAD").decode().strip()
    _git(repo_dir, "fetch", "--quiet", "origin", f"+{branch}:{branch}")


def weekly_revisions(repo_dir: Path) -> dict[str, tuple[str, datetime.datetime]]:
    """Map ISO week ("2024-W07") to the last commit landed that week, omitting the current week.

    Not --first-parent: merging main into a branch and then fast-forwarding main to it ("foxtrot merges") has
    left months of CE's history off today's first-parent chain. The newest commit by committer date is instead
    taken as the state of each week, as rebased and squashed PRs get their committer date when they land.
    """
    log = _git(repo_dir, "log", "--format=%H %cI", "HEAD").decode()
    this_year, this_week, _ = datetime.datetime.now(datetime.UTC).isocalendar()
    weeks: dict[str, tuple[str, datetime.datetime]] = {}
    for line in log.splitlines():
        sha, committed = line.split()
        when = datetime.datetime.fromisoformat(committed).astimezone(datetime.UTC)
        year, week, _ = when.isocalendar()
        key = f"{year}-W{week:02}"
        if (year, week) != (this_year, this_week) and (key not in weeks or when > weeks[key][1]):
            weeks[key] = (sha, when)
    return dict(sorted(weeks.items()))


def count_blobs(repo_dir: Path, blobs: set[str]) -> dict[str, int]:
    """Count non-blank lines in each of the given blobs, in one git call."""
    if not blobs:
        return {}
    ordered = sorted(blobs)
    output = _git(repo_dir, "cat-file", "--batch", stdin="".join(f"{blob}\n" for blob in ordered).encode())
    counts = {}
    pos = 0
    for blob in ordered:
        header_end = output.index(b"\n", pos)
        _, _, size = output[pos:header_end].split()
        start = header_end + 1
        end = start + int(size)
        counts[blob] = count_non_blank_lines(output[start:end])
        pos = end + 1  # each object is followed by a newline
    return counts


def count_revision(repo_dir: Path, sha: str, blob_lines: dict[str, int]) -> dict[str, dict[str, int]]:
    """Non-blank lines per language and area at a revision; blob_lines caches counts of unchanged files."""
    files = []
    for entry in _git(repo_dir, "ls-tree", "-r", "-z", sha).decode().split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        # Skip submodules ("commit") and symlinks, which would otherwise be counted as one-line files
        if kind != "blob" or mode == "120000":
            continue
        if (category := loc_category(path)) is not None:
            files.append((*category, blob))
    blob_lines.update(count_blobs(repo_dir, {blob for _, _, blob in files if blob not in blob_lines}))
    lines: dict[str, dict[str, int]] = defaultdict(lambda: {"source": 0, "test": 0})
    for language, area, blob in files:
        lines[language][area] += blob_lines[blob]
    return dict(lines)


@cli.command()
@click.option("--organization", default="compiler-explorer")
@click.option("--project", default="compiler-explorer")
@click.option(
    "--repo-dir",
    type=click.Path(path_type=Path),
    default=Path(".cache/compiler-explorer.git"),
    show_default=True,
    help="where to keep a bare clone of the repo",
)
@click.argument("output", type=click.Path(path_type=Path))
def loc(output: Path, organization: str, project: str, repo_dir: Path) -> None:
    """Append weekly lines-of-code counts to OUTPUT, from the repo's history.

    Weeks already in OUTPUT are skipped, so the first run backfills the whole history and later runs only add
    weeks that have finished since.
    """
    update_clone(repo_dir, f"https://github.com/{organization}/{project}.git")
    done = {record["week"] for record in load_stats(str(output))} if output.exists() else set()
    todo = [(week, rev) for week, rev in weekly_revisions(repo_dir).items() if week not in done]
    if not todo:
        click.echo("Lines of code already up to date")
        return
    blob_lines: dict[str, int] = {}
    with output.open("a", encoding="utf8") as f, click.progressbar(todo, label="Counting lines") as weeks:
        for week, (sha, when) in weeks:
            record = {
                "as_of": when.isoformat(),
                "week": week,
                "revision": sha,
                "lines": count_revision(repo_dir, sha, blob_lines),
            }
            json.dump(record, f)
            f.write("\n")
            f.flush()  # a long backfill can then be interrupted and resumed


# -- Colour constants --
CE_GREEN = "#67c52a"
CE_DARK = "#282828"
CE_LIGHT_GREY = "#aaaaaa"
CE_ORANGE = "#e8a317"
CE_BLUE = "#3b8eed"
CE_RED = "#e84040"
CE_PURPLE = "#b467e8"


def load_stats(path: str) -> list[dict]:
    """Read NDJSON stats file, returning records that have at least an as_of field."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "as_of" in record:
                records.append(record)
    return records


def complete_label_records(records: list[dict], window: int = 10, threshold: float = 0.9) -> list[dict]:
    """Drop snapshots whose issue scan evidently stopped early.

    Paging through every issue occasionally ends prematurely, leaving a snapshot with far fewer labelled
    issues than its neighbours. Such records are fine for the top-level counts but not for label graphs.
    """
    import statistics

    totals = [
        sum(r["issues"].get("open", {}).values()) + sum(r["issues"].get("closed", {}).values()) if "issues" in r else 0
        for r in records
    ]
    complete = []
    for i, (record, total) in enumerate(zip(records, totals)):
        if "issues" not in record:
            continue
        neighbourhood = statistics.median(totals[max(0, i - window) : i + window + 1])
        if total >= threshold * neighbourhood:
            complete.append(record)
    return complete


def ce_style(fig, ax) -> None:
    """Apply the Compiler Explorer dark theme to a figure and axes."""
    fig.set_facecolor(CE_DARK)
    ax.set_facecolor(CE_DARK)
    ax.tick_params(colors=CE_LIGHT_GREY)
    ax.grid(True, color=CE_LIGHT_GREY, alpha=0.2)
    for spine in ax.spines.values():
        spine.set_color(CE_LIGHT_GREY)
        spine.set_alpha(0.3)


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=150, facecolor=CE_DARK)
    import matplotlib.pyplot as plt

    plt.close(fig)
    click.echo(f"Saved {out / name}")


def open_issues_excluding_prs(record: dict) -> int | None:
    """Open issue count without pull requests, or None if the record predates PR tracking."""
    if "open_issues_count" not in record or "open_pull_requests_count" not in record:
        return None
    return record["open_issues_count"] - record["open_pull_requests_count"]


def _time_series(records: list[dict], value_fn) -> tuple[list[datetime.datetime], list]:
    """Extract (dates, values) for every record where value_fn returns non-None."""
    dates, values = [], []
    for r in records:
        value = value_fn(r)
        if value is None:
            continue
        dates.append(datetime.datetime.fromisoformat(r["as_of"]))
        values.append(value)
    return dates, values


def _plot_single_series(dates, values, colour: str, title: str, ylabel: str, out: Path, name: str) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5))
    ce_style(fig, ax)
    ax.plot(dates, values, linewidth=1.5, color=colour)
    ax.set_title(f"Compiler Explorer — {title}", color="white", fontsize=14)
    ax.set_xlabel("Date", color=CE_LIGHT_GREY)
    ax.set_ylabel(ylabel, color=CE_LIGHT_GREY)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, out, name)


def plot_open_issues(records: list[dict], out: Path) -> None:
    dates, counts = _time_series(records, open_issues_excluding_prs)
    _plot_single_series(dates, counts, CE_GREEN, "Open Issues Over Time", "Open Issues", out, "open-issues.png")


def plot_open_pull_requests(records: list[dict], out: Path) -> None:
    dates, counts = _time_series(records, lambda r: r.get("open_pull_requests_count"))
    _plot_single_series(
        dates, counts, CE_BLUE, "Open Pull Requests Over Time", "Open Pull Requests", out, "open-pull-requests.png"
    )


def plot_stars_and_forks(records: list[dict], out: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    dates, stars, forks = [], [], []
    for r in records:
        if "stargazers_count" not in r:
            continue
        dates.append(datetime.datetime.fromisoformat(r["as_of"]))
        stars.append(r["stargazers_count"])
        forks.append(r["forks_count"])

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ce_style(fig, ax1)
    ax1.plot(dates, stars, linewidth=1.5, color=CE_GREEN, label="Stars")
    ax1.set_ylabel("Stars", color=CE_GREEN)
    ax1.tick_params(axis="y", labelcolor=CE_GREEN)

    ax2 = ax1.twinx()
    ax2.plot(dates, forks, linewidth=1.5, color=CE_ORANGE, label="Forks")
    ax2.set_ylabel("Forks", color=CE_ORANGE)
    ax2.tick_params(axis="y", labelcolor=CE_ORANGE)
    ax2.tick_params(axis="x", colors=CE_LIGHT_GREY)
    for spine in ax2.spines.values():
        spine.set_color(CE_LIGHT_GREY)
        spine.set_alpha(0.3)

    ax1.set_title("Compiler Explorer — Stars & Forks", color="white", fontsize=14)
    ax1.set_xlabel("Date", color=CE_LIGHT_GREY)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator())

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper left",
        facecolor=CE_DARK,
        edgecolor=CE_LIGHT_GREY,
        labelcolor="white",
    )

    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, out, "stars-and-forks.png")


def plot_languages(records: list[dict], out: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Subsample to every 3rd record (~1/day) for a cleaner stacked area
    sampled = [r for i, r in enumerate(records) if i % 3 == 0 and "languages" in r]

    dates = []
    ts_pct, js_pct, py_pct, other_pct = [], [], [], []
    for r in sampled:
        langs = language_bytes(r["languages"])
        total = sum(langs.values())
        if total == 0:
            continue
        dates.append(datetime.datetime.fromisoformat(r["as_of"]))
        ts_pct.append(langs.get("TypeScript", 0) / total * 100)
        js_pct.append(langs.get("JavaScript", 0) / total * 100)
        py_pct.append(langs.get("Python", 0) / total * 100)
        other_pct.append(100 - ts_pct[-1] - js_pct[-1] - py_pct[-1])

    fig, ax = plt.subplots(figsize=(12, 5))
    ce_style(fig, ax)
    ax.stackplot(
        dates,
        ts_pct,
        js_pct,
        py_pct,
        other_pct,
        labels=["TypeScript", "JavaScript", "Python", "Other"],
        colors=[CE_GREEN, CE_ORANGE, CE_BLUE, "#666666"],
        alpha=0.85,
    )
    ax.set_ylim(0, 100)
    ax.set_title("Compiler Explorer — Language Composition", color="white", fontsize=14)
    ax.set_xlabel("Date", color=CE_LIGHT_GREY)
    ax.set_ylabel("% of codebase (by bytes)", color=CE_LIGHT_GREY)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.legend(loc="center right", facecolor=CE_DARK, edgecolor=CE_LIGHT_GREY, labelcolor="white")
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, out, "languages.png")


def plot_issue_categories(records: list[dict], out: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    labels_to_track = {
        "bug": CE_RED,
        "request": CE_GREEN,
        "enhancement": CE_BLUE,
        "new-compilers": CE_ORANGE,
        "new-libs": CE_PURPLE,
    }

    dates = []
    series = {label: [] for label in labels_to_track}
    for r in complete_label_records(records):
        open_issues = r["issues"].get("open", {})
        dates.append(datetime.datetime.fromisoformat(r["as_of"]))
        for label in labels_to_track:
            series[label].append(open_issues.get(label, 0))

    fig, ax = plt.subplots(figsize=(12, 5))
    ce_style(fig, ax)
    for label, colour in labels_to_track.items():
        ax.plot(dates, series[label], linewidth=1.5, color=colour, label=label)
    ax.set_title("Compiler Explorer — Open Issues by Category", color="white", fontsize=14)
    ax.set_xlabel("Date", color=CE_LIGHT_GREY)
    ax.set_ylabel("Open Issues", color=CE_LIGHT_GREY)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.legend(loc="upper left", facecolor=CE_DARK, edgecolor=CE_LIGHT_GREY, labelcolor="white")
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, out, "issue-categories.png")


# Beyond this a trend is too flat to say anything, and the date may not even be representable
MAX_EXTRAPOLATION_YEARS = 200


def trend_crossing(coeffs, target: float, last_day: float) -> float | None:
    """Day on which the linear trend hits target, or None if it's flat enough to be absurdly far from last_day."""
    slope, intercept = coeffs
    if slope == 0:
        return None
    day = float((target - intercept) / slope)
    return day if abs(day - last_day) <= MAX_EXTRAPOLATION_YEARS * 365.25 else None


def plot_extrapolations(records: list[dict], out: Path) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np

    def to_days(dt_list):
        """Convert datetimes to float days since epoch for polyfit."""
        epoch = datetime.datetime(2020, 1, 1)
        return np.array([(d - epoch).total_seconds() / 86400 for d in dt_list])

    def from_days(day_val):
        epoch = datetime.datetime(2020, 1, 1)
        return epoch + datetime.timedelta(days=float(day_val))

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.set_facecolor(CE_DARK)
    fig.suptitle("Compiler Explorer — Fun Extrapolations", color="white", fontsize=16, y=0.98)

    for ax in axes.flat:
        ax.set_facecolor(CE_DARK)
        ax.tick_params(colors=CE_LIGHT_GREY, labelsize=8)
        ax.grid(True, color=CE_LIGHT_GREY, alpha=0.2)
        for spine in ax.spines.values():
            spine.set_color(CE_LIGHT_GREY)
            spine.set_alpha(0.3)

    # -- Panel 1: 20k Stars --
    ax = axes[0, 0]
    dates, vals = [], []
    for r in records:
        if "stargazers_count" in r:
            dates.append(datetime.datetime.fromisoformat(r["as_of"]))
            vals.append(r["stargazers_count"])
    x = to_days(dates)
    coeffs = np.polyfit(x, vals, 1)
    target = 20000
    target_day = trend_crossing(coeffs, target, x[-1])
    if coeffs[0] < 0 and vals[-1] < target:
        target_day = None  # heading away from the target
    # An all-time trend can reach the target before the real numbers do if growth has slowed
    overdue = target_day is not None and target_day < x[-1] and vals[-1] < target

    trend_x = np.linspace(x[0], max(x[-1], target_day or x[-1]) + 90, 200)
    trend_y = np.polyval(coeffs, trend_x)
    trend_dates = [from_days(d) for d in trend_x]

    ax.plot(dates, vals, linewidth=1.5, color=CE_GREEN)
    ax.plot(trend_dates, trend_y, "--", linewidth=1, color=CE_LIGHT_GREY, alpha=0.7)
    ax.axhline(y=target, color=CE_ORANGE, linestyle=":", linewidth=1, alpha=0.6)
    ax.set_title("20,000 Stars", color="white", fontsize=11)
    ax.set_ylabel("Stars", color=CE_LIGHT_GREY, fontsize=9)
    ax.annotate(
        f"{'Overdue since ' if overdue else ''}~{from_days(target_day).strftime('%b %Y')}"
        if target_day is not None
        else "Not at this rate",
        xy=(from_days(x[-1] if target_day is None else target_day), target),
        color=CE_ORANGE,
        fontsize=9,
        ha="center",
        va="bottom",
    )

    # -- Panel 2: 1,000 Open Issues --
    ax = axes[0, 1]
    dates, vals = _time_series(records, open_issues_excluding_prs)
    x = to_days(dates)
    coeffs = np.polyfit(x, vals, 1)
    target = 1000
    target_day = trend_crossing(coeffs, target, x[-1])
    if coeffs[0] < 0 and vals[-1] < target:
        target_day = None  # heading away from the target
    # An all-time trend can reach the target before the real numbers do if growth has slowed
    overdue = target_day is not None and target_day < x[-1] and vals[-1] < target

    trend_x = np.linspace(x[0], max(x[-1], target_day or x[-1]) + 90, 200)
    trend_y = np.polyval(coeffs, trend_x)
    trend_dates = [from_days(d) for d in trend_x]

    ax.plot(dates, vals, linewidth=1.5, color=CE_GREEN)
    ax.plot(trend_dates, trend_y, "--", linewidth=1, color=CE_LIGHT_GREY, alpha=0.7)
    ax.axhline(y=target, color=CE_ORANGE, linestyle=":", linewidth=1, alpha=0.6)
    ax.set_title("1,000 Open Issues", color="white", fontsize=11)
    ax.set_ylabel("Open Issues", color=CE_LIGHT_GREY, fontsize=9)
    ax.annotate(
        f"{'Overdue since' if overdue else 'At this rate...'} ~{from_days(target_day).strftime('%b %Y')}"
        if target_day is not None
        else "At this rate... never!",
        xy=(from_days(x[-1] if target_day is None else target_day), target),
        color=CE_ORANGE,
        fontsize=9,
        ha="center",
        va="bottom",
    )

    # -- Panel 3: TypeScript 100% --
    ax = axes[1, 0]
    dates, vals = [], []
    for r in records:
        if "languages" not in r:
            continue
        langs = language_bytes(r["languages"])
        total = sum(langs.values())
        if total == 0:
            continue
        dt = datetime.datetime.fromisoformat(r["as_of"])
        # Only use post-mid-2023 data where TS migration is complete
        if dt < datetime.datetime(2023, 6, 1):
            continue
        dates.append(dt)
        vals.append(langs.get("TypeScript", 0) / total * 100)
    x = to_days(dates)
    coeffs = np.polyfit(x, vals, 1)
    slope_per_year = coeffs[0] * 365.25

    ax.plot(dates, vals, linewidth=1.5, color=CE_GREEN)

    # Cap the trend line to ~3 years out so the chart stays readable
    cap_end = to_days([dates[-1] + datetime.timedelta(days=3 * 365)])[0]
    trend_x = np.linspace(x[0], cap_end, 200)
    trend_y = np.polyval(coeffs, trend_x)
    trend_dates = [from_days(d) for d in trend_x]
    ax.plot(trend_dates, trend_y, "--", linewidth=1, color=CE_LIGHT_GREY, alpha=0.7)
    ax.axhline(y=100, color=CE_ORANGE, linestyle=":", linewidth=1, alpha=0.6)

    target_day = trend_crossing(coeffs, 100, x[-1])
    if coeffs[0] > 0.0001 and target_day is not None:
        msg = f"100% TypeScript: ~{from_days(target_day).strftime('%b %Y')} (at {slope_per_year:+.2f}%/yr)"
    elif coeffs[0] < -0.0001:
        msg = f"TypeScript: peaked. ({slope_per_year:+.1f}%/year)"
    else:
        msg = f"TypeScript: holding steady (~{vals[-1]:.0f}%)"

    ax.set_title("TypeScript 100%", color="white", fontsize=11)
    ax.set_ylabel("TypeScript %", color=CE_LIGHT_GREY, fontsize=9)
    ax.annotate(msg, xy=(0.5, 0.05), xycoords="axes fraction", color=CE_ORANGE, fontsize=8, ha="center")

    # -- Panel 4: Bug-free --
    ax = axes[1, 1]
    dates, vals = [], []
    for r in complete_label_records(records):
        bugs = r["issues"].get("open", {}).get("bug", 0)
        dates.append(datetime.datetime.fromisoformat(r["as_of"]))
        vals.append(bugs)
    x = to_days(dates)
    coeffs = np.polyfit(x, vals, 1)
    # Rising bugs extrapolate back to when there were none; falling ones forward to when there will be none
    zero_day = trend_crossing(coeffs, 0, x[-1])
    if zero_day is None:
        msg = f"Trend too flat to call: {vals[-1]} bugs open,\ndown from a peak of {max(vals)}."
        trend_start, trend_end = x[0], x[-1]
    elif zero_day < x[-1]:
        msg = f"Last bug-free: ~{from_days(zero_day).strftime('%Y')}. It's been\ndownhill ever since."
        trend_start, trend_end = zero_day - 90, x[-1]
    else:
        msg = f"At this rate, bug-free by ~{from_days(zero_day).strftime('%Y')}!"
        trend_start, trend_end = x[0], zero_day + 90

    trend_x = np.linspace(trend_start, trend_end, 200)
    trend_y = np.polyval(coeffs, trend_x)
    trend_dates = [from_days(d) for d in trend_x]

    ax.plot(dates, vals, linewidth=1.5, color=CE_RED)
    ax.plot(trend_dates, trend_y, "--", linewidth=1, color=CE_LIGHT_GREY, alpha=0.7)
    ax.axhline(y=0, color=CE_ORANGE, linestyle=":", linewidth=1, alpha=0.6)
    ax.set_title("Bug-Free CE", color="white", fontsize=11)
    ax.set_ylabel("Open Bugs", color=CE_LIGHT_GREY, fontsize=9)
    ax.annotate(
        msg,
        xy=(0.5, 0.05),
        xycoords="axes fraction",
        color=CE_ORANGE,
        fontsize=8,
        ha="center",
    )

    # Trend lines can stretch decades, so space year ticks to suit each panel's range
    for ax in axes.flat:
        start, end = ax.get_xlim()
        span_years = (end - start) / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(base=max(1, round(span_years / 8))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out, "extrapolations.png")


def _loc_axes(title: str, ylabel: str):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots(figsize=(12, 5))
    ce_style(fig, ax)
    ax.set_title(f"Compiler Explorer — {title}", color="white", fontsize=14)
    ax.set_xlabel("Date", color=CE_LIGHT_GREY)
    ax.set_ylabel(ylabel, color=CE_LIGHT_GREY)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    return fig, ax


def plot_lines_of_code(loc_records: list[dict], out: Path) -> None:
    """Stacked lines of code by language, tests included."""
    groups = {
        "TypeScript": ["TypeScript"],
        "JavaScript": ["JavaScript"],
        "Python": ["Python"],
        "CSS / SCSS": ["CSS", "SCSS"],
        "Pug": ["Pug"],
        "Shell": ["Shell"],
    }
    dates = [datetime.datetime.fromisoformat(r["as_of"]) for r in loc_records]
    series = {
        name: [sum(sum(r["lines"].get(language, {}).values()) for language in languages) for r in loc_records]
        for name, languages in groups.items()
    }

    fig, ax = _loc_axes("Lines of Code", "Non-blank lines")
    ax.stackplot(
        dates,
        *series.values(),
        labels=list(series),
        colors=[CE_GREEN, CE_ORANGE, CE_BLUE, CE_PURPLE, CE_RED, "#666666"],
        alpha=0.85,
    )
    ax.legend(loc="upper left", facecolor=CE_DARK, edgecolor=CE_LIGHT_GREY, labelcolor="white")
    fig.tight_layout()
    _save(fig, out, "lines-of-code.png")


def plot_lines_of_code_tests(loc_records: list[dict], out: Path) -> None:
    """Application code against test code."""
    dates = [datetime.datetime.fromisoformat(r["as_of"]) for r in loc_records]
    source = [sum(counts["source"] for counts in r["lines"].values()) for r in loc_records]
    test = [sum(counts["test"] for counts in r["lines"].values()) for r in loc_records]

    fig, ax = _loc_axes("Application vs Test Code", "Non-blank lines")
    ax.plot(dates, source, linewidth=1.5, color=CE_GREEN, label="Application")
    ax.plot(dates, test, linewidth=1.5, color=CE_ORANGE, label="Tests")
    ax.legend(loc="upper left", facecolor=CE_DARK, edgecolor=CE_LIGHT_GREY, labelcolor="white")
    fig.tight_layout()
    _save(fig, out, "lines-of-code-tests.png")


@cli.command()
@click.argument("input_file", type=click.Path(exists=True))
@click.argument("output_dir", type=click.Path())
@click.option(
    "--loc-file",
    type=click.Path(exists=True),
    help="lines-of-code stats from the loc command, to graph as well",
)
def graph(input_file: str, output_dir: str, loc_file: str | None) -> None:
    """Generate graphs from collected stats."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8")

    records = load_stats(input_file)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_open_issues(records, out)
    plot_open_pull_requests(records, out)
    plot_stars_and_forks(records, out)
    plot_languages(records, out)
    plot_issue_categories(records, out)
    plot_extrapolations(records, out)
    if loc_file:
        loc_records = load_stats(loc_file)
        plot_lines_of_code(loc_records, out)
        plot_lines_of_code_tests(loc_records, out)


if __name__ == "__main__":
    cli()
