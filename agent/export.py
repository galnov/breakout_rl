"""
Save the trained networks for the web page (training does this by itself; run it if you changed a .pt file).

    python -m agent.export

For every models/*.pt file, writes the matching .onnx file. The web page (app.py) plays the .onnx files.
"""
from pathlib import Path

from breakout_env import export_onnx

from .model import load

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    for path in sorted(MODELS.glob("*.pt")):
        model, _ = load(path)
        out = export_onnx(model, path.with_suffix(".onnx"))
        print(f"{path.name} -> {out.name}")


if __name__ == "__main__":
    main()
