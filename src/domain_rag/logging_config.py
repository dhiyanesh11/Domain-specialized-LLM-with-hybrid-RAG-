"""Project-wide structured console logging."""

import logging


def configure_logging(config: dict) -> None:
    level_name = str(config["project"]["log_level"]).upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise TypeError(f"Unknown log level: {level_name}")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
