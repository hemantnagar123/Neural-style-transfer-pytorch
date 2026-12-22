import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from transformer_net import TransformerNet

# set the device to GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(img: Image.Image, size=256):
    """
    loads an image and applies necessary transformations:
    - resize to the given size
    - convert to tensor
    - multiply by 255 to match model's expected input range
    returns a 4D tensor (batch of 1).
    """
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.mul(255))
    ])
    # Convert image to RGB, apply transforms, and move to device
    return tf(img.convert("RGB")).unsqueeze(0).to(device)

def tensor_to_pil(tensor: torch.Tensor):
    """
    converts a tensor back to a PIL Image.
    - removes batch dimension
    - clamps values to [0, 255]
    - scales to [0, 1] for PIL compatibility
    """
    t = tensor.cpu().squeeze(0).clamp(0, 255).div(255)
    return transforms.ToPILImage()(t)

def apply_style(content_tensor: torch.Tensor, model_path: str):
    """
    loads a pre-trained TransformerNet model from the given path,
    applies it to the content tensor, and returns the stylized output tensor.
    """
    model = TransformerNet().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        out = model(content_tensor)
    return out

# the two parts below are only used for training (train_styles.py)

class VGGFeatures(nn.Module):
    """
    runs an image through a pretrained VGG16 network and returns the output of
    four of its layers: relu1_2, relu2_2, relu3_3 and relu4_3.
    the first run downloads the VGG16 weights (about 528 MB).
    """
    LAYERS = (3, 8, 15, 22)  # positions of the four layers in VGG16

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.layers = vgg.features[:self.LAYERS[-1] + 1]
        # VGG only measures the image, so its weights must not change
        for p in self.parameters():
            p.requires_grad = False
        # average color and spread of the images that VGG was trained on
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # images come in as [0, 255], VGG expects normalized [0, 1]
        x = (x / 255 - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.LAYERS:
                out.append(x)
        return out

def gram_matrix(features: torch.Tensor):
    """
    measures which features appear together. this describes the style of an
    image without its layout. takes (batch, channels, height, width) and
    returns (batch, channels, channels).
    """
    b, c, h, w = features.shape
    f = features.reshape(b, c, h * w)
    return f.bmm(f.transpose(1, 2)) / (c * h * w)
