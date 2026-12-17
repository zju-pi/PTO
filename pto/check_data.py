"""Validate two user-supplied text files before a training run."""

import argparse
import hashlib

from .flux import prompts


def check(train, test):
    if set(train).intersection(test):
        raise ValueError("Found identical training and evaluation prompts")
    for name, lines in [("train", train), ("test", test)]:
        if len(lines) != len(set(lines)):
            raise ValueError(f"Duplicate prompt in {name}")
        print(name, len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train")
    p.add_argument("test")
    args = p.parse_args()
    check(prompts(args.train), prompts(args.test))


if __name__ == "__main__":
    main()
