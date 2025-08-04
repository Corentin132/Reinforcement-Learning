from typing import TYPE_CHECKING

import argparse
import importlib
import sys

if TYPE_CHECKING:

    class Arguments:
        environment: str


def main():
    parser = argparse.ArgumentParser(description="Gymnasium Playground")
    parser.add_argument(
        "environment",
        type=str,
        help="The environment to use",
        choices=[
            "frozen_lake",
            "cartpole",
            "pendulum",
            "taxi",
        ],
    )
    args: "Arguments" = parser.parse_args()

    print("Loading environment %s" % args.environment)
    try:
        module = importlib.import_module("%s.main" % args.environment)
        if not hasattr(module, "main"):
            print(
                "Environment {0} exists but does not have a main function.".format(
                    args.environment
                ),
                file=sys.stderr,
            )
            return

        module.main()
    except ImportError:
        print(
            "Environment {0} not found. Ensure the file '{0}/main.py' exists in the source folder.".format(
                args.environment
            ),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
