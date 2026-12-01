"""Owner E: pipeline orchestration. Mock demo works without real video/models."""
import argparse
from pathlib import Path
from typing import Callable
from modules.contracts import Box


def process_video(input_path: str, output_path: str, target_box: Box | None = None,
                  mode: str = 'pixel', strength: int = 60,
                  progress: Callable[[int, int], None] | None = None) -> str:
    """TODO E: initialize A/B/C/D, process frames, mux audio, clean up resources.
    target_box=None means mask every detected face. On lost tracking, mask all
    detected faces. Never treat a detection miss as verified privacy protection.
    """
    raise NotImplementedError('E: integrate modules after implementation')


def mock_demo(output: str = 'output/mock_demo.ppm') -> str:
    """Synthetic rectangles only; demonstrates expected output without dependencies."""
    w, h = 320, 180
    pixels = bytearray([35, 42, 55] * w * h)
    for index, (x, y) in enumerate([(35, 80), (135, 35), (235, 80)]):
        for yy in range(y, y + 55):
            for xx in range(x, x + 50):
                color = (215, 170, 140) if index == 1 else ((95, 105, 120) if ((xx-x)//8+(yy-y)//8)%2 else (160, 150, 145))
                pos = (yy*w+xx)*3
                pixels[pos:pos+3] = bytes(color)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f'P6\n{w} {h}\n255\n'.encode() + pixels)
    return str(path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Video-Mosaic starter')
    parser.add_argument('--mock', action='store_true', help='generate synthetic demonstration')
    args = parser.parse_args()
    if args.mock:
        print(mock_demo())
    else:
        parser.print_help()
