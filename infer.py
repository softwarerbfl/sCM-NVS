"""Synthesize a target camera view with the four-step sCM-NVS student."""

import argparse
from pathlib import Path

import torch

from scm_nvs import SCMNVS
from scm_nvs.camera_utils import N_INPUTS, load_scene


def example_scene():
    """Fetch only the six images and camera archive of FrameCrafter example 1."""
    revision = "ff1e09b066d703bad8ed99731c2cc75c952e14ff"
    url = f"https://raw.githubusercontent.com/szqwu/FrameCrafter/{revision}/examples/example1"
    cache = Path(torch.hub.get_dir()) / "scm-nvs" / revision
    images = [f"inputs/{i}.png" for i in range(N_INPUTS)]
    poses = "scene_data.npz"
    (cache / "inputs").mkdir(exist_ok=True, parents=True)
    for name in [*images, poses]:
        if not (cache / name).is_file():
            torch.hub.download_url_to_file(f"{url}/{name}", str(cache / name), progress=False)
    return [cache / name for name in images], cache / poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="Run FrameCrafter example 1")
    source.add_argument(
        "--images",
        nargs=N_INPUTS,
        type=Path,
        metavar="IMAGE",
        help="Six source images in camera order",
    )
    parser.add_argument(
        "--poses_npz", type=Path, help="Camera archive with six input poses and the target last"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Local scm_nvs.safetensors for offline inference"
    )
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.example and args.poses_npz is not None:
        parser.error("--example already includes camera parameters")
    if args.images and args.poses_npz is None:
        parser.error("--images requires --poses_npz")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not (0 <= args.seed < 2**64):
        parser.error("Use a seed between 0 and 2^64 - 1")

    try:
        images, poses = example_scene() if args.example else (args.images, args.poses_npz)
        frames, rays = load_scene(images, poses)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Could not load the scene: {exc}")

    model = SCMNVS.from_pretrained(args.checkpoint)
    image = model.render(frames, rays, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "target.png"
    image.save(output)
    print(f"Saved {output} ({image.width} x {image.height})")


if __name__ == "__main__":
    main()
