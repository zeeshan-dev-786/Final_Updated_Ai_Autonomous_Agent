"""Single-command entry point to reproduce all OEL tables, figures, and experiments."""

from experiments.run_all import run_all_experiments


def main() -> None:
    run_all_experiments()


if __name__ == "__main__":
    main()
