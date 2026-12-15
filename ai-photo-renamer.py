#!/usr/bin/env -S uv run --script
"""Analyze and rename images with AI using Ollama."""

import argparse
import base64
import dataclasses
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import ollama
import yaml
from PIL import Image
from PIL.ExifTags import TAGS

log = logging.getLogger("main")


class ConfigFileNotFoundError(ValueError):
    """Raised when a config file cannot be found."""

    def __init__(self, config_path: str) -> None:
        """Initialize the exception."""
        super().__init__(f"{config_path} was not found")


class InvalidConfigFileError(ValueError):
    """Exception raised when a configuration file is invalid."""

    def __init__(self, config_path: str) -> None:
        """Initialize the exception."""
        super().__init__(f"{config_path} could not be parsed")


class PersonNotFoundError(Exception):
    """Raised when a person's image cannot be found."""

    def __init__(self, name: str, people_dir: str) -> None:
        """Initialize the exception."""
        super().__init__(f"Image for '{name}' not found in {people_dir}")


# Ollama chat messages are plain dictionaries: {"role": ..., "content": ..., ...}
ChatMessage = dict[str, object]


def encode_image(image_path: Path) -> str:
    """Base64-encode an image file so it can be sent to the Ollama API."""
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


@dataclass
class LLMConfig:
    """Container class for LLM configuration settings."""

    client: ollama.Client
    max_words: int
    messages: list[ChatMessage]
    model: str
    options: dict[str, object]


def configure_logging(*, verbose: bool) -> None:
    """Configure logging."""
    log_format = "%(levelname)s: %(message)s"
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format=log_format)
    else:
        logging.basicConfig(level=logging.INFO, format=log_format)

    muted_loggers = [
        "PIL.TiffImagePlugin",
        "asyncio",
        "httpcore.connection",
        "httpcore.http11",
        "httpx",
        "ollama",
    ]
    for logger in muted_loggers:
        logging.getLogger(logger).setLevel(logging.WARNING)


def get_directories(root: str) -> list[Path]:
    """Get the root directory plus any subdirectories that have a configuration file.

    This is used when recursing through subdirectories: only directories that contain
    an `analyze.yml` file will be processed, while the root directory is always
    processed (since it is the directory that was explicitly requested).
    """
    directories: list[Path] = []
    for dirpath, _, files in os.walk(root):
        if dirpath == root:
            continue
        if Path(dirpath).is_dir():
            if "analyze.yml" in files:
                log.info("Found analyze.yml in %s", dirpath)
                directories.append(Path(dirpath).absolute())
            else:
                log.warning("No analyze.yml file found in %s, skipping", dirpath)
    return sorted(directories)


def describe_images(
    directory: Path,
    script_path: Path,
    description: str | None,
    llm_config: LLMConfig,
) -> tuple[int, int, int]:
    """Describe all images found in the given directory (and subdirectories)."""
    image_extensions = {".jpg", ".jpeg", ".png"}
    # Images that haven't been renamed will just have a date as their filename, in the
    # form YYYY-MM-DD HH-MM-SS.
    renamed_pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}.\d{2}.\d{2} - .*$")
    success_images = 0
    failed_images = 0
    skipped_images = 0

    with script_path.open("w") as f:
        f.write("#!/bin/sh\n")
    script_path.chmod(0o755)
    log.info("Generated script: %s", script_path)

    for root, _, files in os.walk(directory):
        for file in sorted(files):
            file_path = Path(file)
            if file_path.suffix.lower() not in image_extensions:
                log.debug("Skipping non-image file %s", file_path)
                skipped_images += 1
                continue
            if renamed_pattern.match(file_path.stem):
                log.debug("Skipping file %s, since it was already described", file)
                skipped_images += 1
                continue

            chat = llm_config.messages.copy()
            filepath = root / file_path
            log.info("Analyzing %s...", file)
            timestamp = get_image_timestamp(str(filepath))

            log.debug("Preparing image...")
            chat.append(
                {
                    "role": "user",
                    "content": image_prompt(llm_config.max_words, description),
                    "images": [encode_image(filepath)],
                },
            )

            try:
                log.debug("Describing image...")
                start_time = time.monotonic()
                response = llm_config.client.chat(
                    model=llm_config.model,
                    messages=chat,  # type: ignore[arg-type]
                    options=llm_config.options,  # type: ignore[arg-type]
                )
                elapsed = time.monotonic() - start_time
                image_description = str(response["message"]["content"]).strip()
                log.info("Description: %s (%.0f seconds)", image_description, elapsed)
                words = image_description.split()
                if len(words) > llm_config.max_words:
                    log.warning(
                        "Description has %d>%d words, truncating",
                        len(words),
                        llm_config.max_words,
                    )
                    image_description = " ".join(words[: llm_config.max_words])
                image_description = sanitize_filename(image_description)

                new_filename = f"{timestamp} - {image_description}{file_path.suffix}"
                new_filepath = root / Path(new_filename)

                with Path(script_path).open("a+") as f:
                    f.write(f'mv -v "{filepath.name}" "{new_filepath.name}"\n')
                success_images += 1

            except httpx.TimeoutException:
                log.warning("Timed out trying to analyze image %s", file)
                failed_images += 1
            except ollama.ResponseError as error:
                log.error("Failed analyzing image: %s", str(error))  # noqa: TRY400
                failed_images += 1

    return success_images, failed_images, skipped_images


def get_file_timestamp(filepath: str) -> str:
    """Get the timestamp for a given file on disk.

    This method is used as a backup in case the image itself has no metadata.
    """
    log.debug("Getting file timestamp")
    stat = Path(filepath).stat()
    timestamp = datetime.fromtimestamp(stat.st_mtime, tz=UTC)
    return timestamp.strftime("%Y-%m-%d %H.%M.%S")


def get_image_timestamp(image_path: str) -> str:
    """Get a timestamp from the image metadata."""
    try:
        log.debug("Getting image timestamp")
        img = Image.open(image_path)
        exifdata = img.getexif()

        for tag_id, value in exifdata.items():
            tag = TAGS.get(tag_id, tag_id)
            if tag in {"DateTimeOriginal", "DateTime"}:
                log.debug("Found timestamp from image metadata")
                dt = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")  # noqa: DTZ007
                return dt.strftime("%Y-%m-%d %H.%M.%S")

        return get_file_timestamp(image_path)
    except Exception:  # noqa: BLE001
        log.warning("Could not get timestamp from image metadata")
        return get_file_timestamp(image_path)


def identify_person(
    people_dir: str,
    name: str,
    llm_config: LLMConfig,
    *,
    is_dog: bool,
) -> None:
    """Tell the LLM to identify a given person based on their image."""
    log.info("Identifying %s: %s", "dog" if is_dog else "person", name)
    image_path = Path(people_dir) / f"{name}.jpg"
    if not image_path.exists():
        image_path = Path(people_dir) / f"{name}.png"
        if not image_path.exists():
            raise PersonNotFoundError(name, people_dir)

    user_message_prefix = f"Here is an image of a person named {name}"
    if is_dog:
        user_message_prefix = f"Here is an image of a dog named {name}."
    user_message = (
        f"{user_message_prefix}. Simply acknowledge that you have identified them and "
        "are ready to recognize them in future image prompts. Keep your response as "
        "brief as possible."
    )

    log.debug("Preparing image...")
    llm_config.messages.append(
        {
            "role": "user",
            "content": user_message,
            "images": [encode_image(image_path)],
        },
    )
    start_time = time.monotonic()
    response = llm_config.client.chat(
        model=llm_config.model,
        messages=llm_config.messages,  # type: ignore[arg-type]
        options=llm_config.options,  # type: ignore[arg-type]
    )
    elapsed = time.monotonic() - start_time
    assistant_message = str(response["message"]["content"])
    llm_config.messages.append({"role": "assistant", "content": assistant_message})
    log.info("LLM says: %s (%0.f seconds)", assistant_message, elapsed)


def image_prompt(max_words: int, description: str | None) -> str:
    """Return the prompt used for individual image identification."""
    prompt = (
        f"Describe this image in at most {max_words} words, using the people you were "
        "told to identify. This is a strict limit: the description must be at most "
        f"{max_words} words long, and must never contain more than {max_words} words. "
        "If you don't see any people you were told to identify, then disregard this "
        "instruction and just describe the general image. In this case you don't need to "
        "mention that you couldn't identify people."
    )
    if description:
        prompt += f" It may also help you to know that this image is from: {description}"

    return prompt


def main(args: argparse.Namespace) -> None:
    """Run the application's main loop."""
    configure_logging(verbose=args.verbose)

    client = ollama.Client(host=args.ollama_host, timeout=float(args.timeout))
    options: dict[str, object] = {"num_ctx": args.context_length}
    log.info("Connecting to server and loading model %s", args.model)

    messages: list[ChatMessage] = [{"role": "system", "content": args.prompt}]

    # Determine which directories to process and where to write the output shell scripts.
    # When ``--recurse`` is used, an individual ``rename.sh`` (or the name provided in
    # args.output) is created inside each directory that contains an ``analyze.yml`` file.
    # When the flag is not set, a single script is written in the root ``image_dir`` as
    # before.
    image_dirs: list[Path] = []
    output_name = args.output or "rename.sh"

    if args.recurse:
        log.info("Recursing through subdirectories of %s", args.image_dir)
        image_dirs = get_directories(args.image_dir)
    else:
        image_dirs.append(args.image_dir)

    log.info("Will process photos in directories: %s", image_dirs)

    llm_config = LLMConfig(
        client=client,
        max_words=args.max_words,
        messages=messages,
        model=args.model,
        options=options,
    )

    # Run the description process for each directory separately so that
    # each script receives the commands for its own images.
    start_time = time.monotonic()
    total_success, total_failed, total_skipped = 0, 0, 0
    for directory in image_dirs:
        description, llm_config_copy = parse_configuration(
            directory,
            args.people_dir,
            llm_config,
        )
        log.info("Using description: %s", description)

        # Use the corresponding script path as the output file for this directory.
        script_path = directory / output_name
        success, failed, skipped = describe_images(
            directory,
            script_path,
            description,
            llm_config_copy,
        )

        total_success += success
        total_failed += failed
        total_skipped += skipped

    elapsed = int(time.monotonic() - start_time)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")
    log.info(
        "Analyzed %d files (%d failed, %d skipped), %s",
        total_success,
        total_failed,
        total_skipped,
        " ".join(parts),
    )
    elapsed = int(time.monotonic() - start_time)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}s")


def parse_args() -> argparse.Namespace:
    """Parse script arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze and rename images using Ollama",
    )

    parser.add_argument(
        "-c",
        "--context-length",
        default=64000,
        help="Context length (num_ctx) to use for model (default: %(default)s)",
        type=int,
    )
    parser.add_argument(
        "-i",
        "--image-dir",
        help="Path to directory of images to analyze",
        required=True,
    )
    parser.add_argument(
        "--recurse",
        action="store_true",
        help=(
            "Recursively analyze subdirectories, only processing those that contain an "
            "`analyze.yml` file"
        ),
    )
    parser.add_argument(
        "--ollama-host",
        default="http://10.0.0.4:11434",
        help="Host (and optional port) of the Ollama server (default: %(default)s)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="bonsai-2",
        help="Model name to load (default: %(default)s)",
    )
    parser.add_argument(
        "--max-words",
        default=8,
        help="Maximum number of words in image descriptions (default: %(default)s)",
        type=int,
    )
    parser.add_argument(
        "-o",
        "--output",
        default="rename.sh",
        help="Path to output shell script (default: %(default)s)",
    )
    parser.add_argument(
        "-p",
        "--people-dir",
        help="Path to directory that contains people images",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "You are a helpful AI that is good at describing images. For each image that "
            "you analyze, you are to describe it briefly. If you recognize any of the "
            "people you were told to identify, use their names in your description. If "
            "you don't see any people, then just describe the image itself. If you see "
            "other people but you don't recognize them, then don't say anything about "
            "them. Also, do not mention anything about orientation, namely things "
            "being upside-down."
        ),
        help="Default system prompt to use",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        default=300,
        help="Timeout to use when waiting for a response from Ollama",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print verbose output",
    )

    return parser.parse_args()


def parse_configuration(
    image_path: Path,
    people_dir: str,
    llm_config: LLMConfig,
) -> tuple[str | None, LLMConfig]:
    """Parse a configuration file from the image directory."""
    # Copy the base configuration so we can add identified people to the context
    llm_config_copy = dataclasses.replace(llm_config)
    config_path = image_path / "analyze.yml"
    if not config_path.exists():
        log.warning("Configuration file not found at %s, using defaults", config_path)
        return image_path.name, llm_config_copy

    with config_path.open() as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise InvalidConfigFileError(str(config_path))

    for person in data.get("people", []):
        identify_person(people_dir, person, llm_config_copy, is_dog=False)
    for dog in data.get("dogs", []):
        identify_person(people_dir, dog, llm_config_copy, is_dog=True)

    return data.get("description"), llm_config_copy


def sanitize_filename(filename: str) -> str:
    """Remove any evil characters from the description to make a suitable filename."""
    filename = re.sub(r'[<>:"/\\|?*\.]', "", filename.strip())
    filename = re.sub(r"\s+", " ", filename)
    return filename[:200]


if __name__ == "__main__":
    main(parse_args())
