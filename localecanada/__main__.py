"""python -m localecanada update: download the latest target data of both challenges."""
import argparse

from . import challenges, data


def main():
    parser = argparse.ArgumentParser(prog="localecanada")
    parser.add_argument("command", choices=["update"])
    parser.parse_args()
    for challenge in challenges.load().values():
        data.update(challenge)
        t = data.load(challenge)
        print(f"{challenge['name']}: {len(t)} numbers, {t.date.min().date()} to {t.date.max().date()}")


if __name__ == "__main__":
    main()
