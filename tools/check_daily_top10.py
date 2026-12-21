"""19:35 fallback. Only a genuinely missing same-day publication may start work."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime
from urllib.request import urlopen
from zoneinfo import ZoneInfo

BJ = ZoneInfo("Asia/Shanghai")
SOURCE = "njedu2023-prog/a-share-top3-data"
SHA = re.compile("[0-9a-f]{40}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def closing_day(now, schedule, is_open):
    day = now.strftime("%Y%m%d")
    if now.isoweekday() > 5 or not is_open(day):
        return None
    if schedule != f"35 11 * * {now.isoweekday()}" or (now.hour, now.minute) < (19, 35):
        # A green unrelated success after 15:00 would block the orchestrator.
        require(now.hour < 15, "Expired schedule in another session, no publication allowed")
        return None
    return day


def source_check(directory, day):
    raw = (directory / "_meta.json").read_bytes()
    data = json.loads(raw)
    require(data["resolved_trade_date"] == day, "Wrong warehouse day")
    generated = datetime.strptime(data["generated_at_bj"], "%Y-%m-%d %H:%M:%S")
    require(generated.strftime("%Y%m%d") == day and generated.hour >= 15, "Not a close snapshot")
    minute = data["minute"]
    require(minute.get("ok") and not minute.get("skip_reason")
            and (not minute["symbols_requested"] or minute["symbols_success"] > 0),
            "Skipped or empty minute data")
    return raw


def successful_run(run_id, attempt):
    path = f"repos/njedu2023-prog/a-top10/actions/runs/{run_id}/attempts/{attempt}"
    return json.loads(subprocess.check_output(["gh", "api", path], timeout=35))


def frozen_source(sha, relative):
    # Compare the immutable source used then, never the mutable current branch.
    with urlopen(f"https://raw.githubusercontent.com/{SOURCE}/{sha}/{relative}/_meta.json",
                 timeout=30) as response:
        return response.read()


def same_day_published(root: Path, day: str):
    out = root / "outputs"
    dated = out / f"decisio/pred_decisio_{day}.csv"
    latest = out / "decisio/pred_decisio_latest.csv"
    stamp = out / "learning/_last_run.txt"
    if not dated.exists():
        if latest.exists():
            with latest.open(encoding="utf-8-sig", newline="") as f:
                require(all(row["trade_date"] < day for row in csv.DictReader(f)),
                        "Current or newer candidates exist without their dated archive")
        require(not stamp.exists() or f"trade_date={day}" not in stamp.read_text(),
                "Current run stamp without dated candidates")
        return False

    require(dated.read_bytes() == latest.read_bytes(), "Candidate files differ")
    receipt = dict(pair.split("=", 1) for pair in stamp.read_text().split())
    run_id = receipt["run_id"]
    require(receipt["trade_date"] == day and run_id.isdigit() and SHA.fullmatch(receipt["commit_sha"]),
            "Invalid publication receipt")
    with dated.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(rows and len({r["ts_code"] for r in rows}) == len(rows), "Empty or duplicate candidates")
    attempt = rows[0]["run_attempt"]
    require(attempt.isdigit(), "Missing attempt")
    for rank, row in enumerate(rows, 1):
        require(None not in row and None not in row.values() and row["trade_date"] == day and
                row["ts_code"] and row["rank"] == str(rank) and row["run_id"] == run_id and
                row["run_attempt"] == attempt and row["commit_sha"] == receipt["commit_sha"],
                "Mixed candidate identity")
    run = successful_run(run_id, attempt)
    require(str(run["id"]) == run_id and str(run["run_attempt"]) == attempt
            and run["path"] == ".github/workflows/run_top10.yml" and run["head_branch"] == "main"
            and run["status"] == "completed" and run["conclusion"] == "success",
            "The originating Top10 run did not succeed")
    sync = json.loads((out / "warehouse_sync_meta.json").read_bytes())
    rel = f"data/raw/{day[:4]}/{day}"
    require(sync["trade_date"] == day and sync["source_repo"] == SOURCE and
            sync["source_branch"] == "main" and sync["synced_dir"] == rel and
            SHA.fullmatch(sync["source_sha"]), "Wrong source binding")
    times = [run["created_at"], sync["synced_at_utc"], rows[0]["generated_at_utc"], receipt["utc"]]
    stamps = [datetime.fromisoformat(s).astimezone(BJ) for s in times]
    require(stamps == sorted(stamps) and stamps[0].hour >= 15
            and all(t.strftime("%Y%m%d") == day for t in stamps),
            "Publication not in the same session")
    stored = root / "_warehouse/a-share-top3-data" / rel
    require(source_check(stored, day) == frozen_source(sync["source_sha"], rel),
            "Source revision does not match the archived warehouse")
    return True


def main():
    if len(sys.argv) == 3:
        source_check(Path(sys.argv[1]), sys.argv[2])
        return
    from a_top10.config import is_a_share_trading_day
    day = closing_day(datetime.now(BJ), os.environ["SCHEDULE"], is_a_share_trading_day)
    if not day:
        print("Closed market or expired slot. No writes.")
    elif same_day_published(Path.cwd(), day):
        print(f"Reusing successful {day} candidates and their original warehouse version.")
    else:
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"trade_date={day}", file=output)


if __name__ == "__main__":
    main()
