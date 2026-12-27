"""python -m localecanada update | weekly [--practice FOLDER] | submit [--check]"""
import argparse
from datetime import datetime

from . import challenges, data, hub_pr, ontario, weekly


def main():
    parser = argparse.ArgumentParser(prog="localecanada")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("update", help="download the latest data")
    w = commands.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the newest data there is, saving to this folder")
    s = commands.add_parser("submit", help="send this week's saved forecast to the hub as a pull request (needs CANADA_PR_TOKEN)")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    a = parser.parse_args()
    every = challenges.load()
    beds = every["ontario-beds"]
    if a.command == "update":
        for challenge in every.values():
            data.update(challenge)
            t = data.load(challenge)
            print(f"{challenge['name']}: {len(t)} numbers, {t.date.min().date()} to {t.date.max().date()}")
    if a.command == "weekly":
        ontario.update()
        raise SystemExit(weekly.run(beds, folder=a.practice, practice=bool(a.practice)))
    if a.command == "submit":
        gh = hub_pr.from_env()
        if gh is None:
            print("CANADA_PR_TOKEN is not set: forecasts can be made but not sent")
            now = datetime.now(weekly.TORONTO)
            waiting = weekly.closed(beds, now) is None and hub_pr.saved(beds, now).exists()
            raise SystemExit(int(waiting and not a.check))   # a failure only if a forecast is ready
        raise SystemExit(hub_pr.check_access(beds, gh) if a.check else hub_pr.submit(beds, gh, datetime.now(weekly.TORONTO)))


if __name__ == "__main__":
    main()
