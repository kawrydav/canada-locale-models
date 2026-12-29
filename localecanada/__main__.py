"""python -m localecanada update | weekly [--practice FOLDER] | submit [--check]"""
import argparse
import traceback
from datetime import datetime
from pathlib import Path

from . import challenges, data, hub_pr, record, weekly


def each(every, job):
    """Run the job for every challenge; trouble with one does not stop the other. 1 if someone should look."""
    code = 0
    for challenge in every.values():
        print(f"--- {challenge['name']}")
        try:
            code = max(code, job(challenge) or 0)
        except Exception:
            traceback.print_exc()
            code = 1
    return code


def main():
    parser = argparse.ArgumentParser(prog="localecanada")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("update", help="download the latest target data")
    w = commands.add_parser("weekly", help="unattended job: update, check, and save this week's forecasts if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the newest data there is, saving to this folder")
    s = commands.add_parser("submit", help="send this week's saved forecasts to the hubs as pull requests (needs CANADA_PR_TOKEN)")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the forks")
    a = parser.parse_args()
    now, gh = datetime.now(weekly.TORONTO), hub_pr.from_env()

    def update(challenge):
        data.update(challenge)
        t = data.load(challenge)
        print(f"{len(t)} numbers, {t.date.min().date()} to {t.date.max().date()}")

    def make(challenge):
        weekly.INPUTS[challenge["name"]].update()
        folder = Path(a.practice) if a.practice else weekly.ROOT / "forecasts"
        with record.keep(folder / challenge["name"], folder / "records" / challenge["name"], weekly.ROOT / "data", challenge):
            return weekly.run(challenge, folder=folder, practice=bool(a.practice))

    def submit(challenge):
        if gh is None:
            print("CANADA_PR_TOKEN is not set: forecasts can be made but not sent")
            waiting = weekly.closed(challenge, now) is None and hub_pr.saved(challenge, now).exists()
            return int(waiting and not a.check)   # a failure only if a forecast is ready
        return hub_pr.check_access(challenge, gh) if a.check else hub_pr.submit(challenge, gh, now)

    raise SystemExit(each(challenges.load(), {"update": update, "weekly": make, "submit": submit}[a.command]))


if __name__ == "__main__":
    main()
