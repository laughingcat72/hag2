"""Экспорт одного обученного checkpoint в несколько размеров ONNX для сравнения по val."""

from pathlib import Path
import os
import argparse
from dataset import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[320, 416, 512])
    parser.add_argument("--out", type=Path, help="Сохранить экспорт в отдельную папку")
    parser.add_argument("--prefix", default="detector")
    args = parser.parse_args()
    if not args.prefix or Path(args.prefix).name != args.prefix:
        parser.error("--prefix должен быть именем без пути")
    if args.out:
        # Ultralytics пишет ONNX рядом с checkpoint. Изолируем этот шаг от рабочих весов.
        from shutil import copyfile

        args.out.mkdir(parents=True, exist_ok=True)
        checkpoint = args.out / (args.prefix + ".pt")
        if args.checkpoint.resolve() != checkpoint.resolve():
            copyfile(args.checkpoint, checkpoint)
        args.checkpoint = checkpoint
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO

    for side in args.sizes:
        if side < 64 or side % 32:
            raise ValueError("Разрешение должно быть кратно 32 и не меньше 64")
        path = Path(
            YOLO(str(args.checkpoint)).export(
                format="onnx",
                imgsz=side,
                opset=17,
                simplify=False,
                dynamic=False,
                device="cpu",
            )
        )
        out = path.with_name(f"{args.prefix}_{side}.onnx")
        out.write_bytes(path.read_bytes())
        print(out)
