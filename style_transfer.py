import torch
from PIL import Image
from torchvision import transforms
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
