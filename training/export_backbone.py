"""Export a pretrained MobileNetV3-Small, without its last layer, to ONNX."""
from pathlib import Path

import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def main(output: Path = Path("models/backbone.onnx")):
    network = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    network.classifier = torch.nn.Identity()
    network.eval()
    output.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        network,
        torch.zeros(1, 3, 224, 224),
        str(output),
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
