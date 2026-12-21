"""26 · evaluate.py - local evaluation entry point."""

from hr_assistant.logging_config import configure_logging


def main():
    configure_logging()
    print("External evaluation is disabled. Run the local pytest suite instead.")


if __name__ == "__main__":
    main()
