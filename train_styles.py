"""
train_styles.py – Optional Training Script

This script demonstrates how to train the TransformerNet model for neural style transfer,
as described in the paper "Perceptual Losses for Real-Time Style Transfer and Super-Resolution"
by Johnson et al. (2016).

⚠️ Note: The models provided in the `saved_models/` folder are already pretrained.
You do NOT need to run this script unless you wish to train or fine-tune your own styles.

"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from PIL import Image
from transformer_net import TransformerNet
from style_transfer import VGGFeatures, gram_matrix

# --- CONFIG ---
CONTENT_DIR = "data/content"       # directory containing content images
STYLE_DIR   = "data/styles"        # directory containing style images (should have 4 styles)
OUT_DIR     = "models"             # where to save trained models
BATCH_SIZE  = 4                    # number of images per batch
IMAGE_SIZE  = 256                  # size to resize images to (square)
EPOCHS      = 2                    # number of epochs (increase for better results)
LR          = 1e-3                 # learning rate for optimizer
STYLE_WEIGHT= 1e5                  # weight for style loss (relative to content)
# --------------

# make sure output directory exists
os.makedirs(OUT_DIR, exist_ok=True)

# define image transformations for content images
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),    # resize image
    transforms.CenterCrop(IMAGE_SIZE),     # crop to center
    transforms.ToTensor(),                 # convert to tensor
    transforms.Lambda(lambda x: x * 255)   # scale to [0,255]
])

# load content images using ImageFolder (expects at least one subfolder)
content_ds = datasets.ImageFolder(CONTENT_DIR, transform)
content_loader = DataLoader(content_ds, batch_size=BATCH_SIZE, shuffle=True)

# load all style images into a dictionary
style_images = {}
for fname in os.listdir(STYLE_DIR):
    name, ext = os.path.splitext(fname)
    if ext.lower() in (".jpg",".png",".jpeg"):
        img = Image.open(os.path.join(STYLE_DIR, fname)).convert("RGB")
        style_images[name] = transform(img).unsqueeze(0)  # Add batch dimension

# use GPU if available, else fallback to CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg = VGGFeatures().to(device).eval()  # Load VGG for feature extraction

# loop over each style image and train a separate model for each
for style_name, style_img in style_images.items():
    print(f">>> Training style: {style_name}")
    style_img = style_img.to(device)
    model = TransformerNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # training loop for the current style
    for epoch in range(1, EPOCHS+1):
        for batch, _ in content_loader:
            batch = batch.to(device)
            output = model(batch)

            # compute content loss (difference in VGG features)
            ofs = vgg(batch)
            ofs_out = vgg(output)
            c_loss = nn.functional.mse_loss(ofs_out[2], ofs[2])

            # compute style loss (difference in Gram matrices)
            s_loss = 0
            style_feats = vgg(style_img.expand_as(batch))
            for ofo, s_ in zip(ofs_out, style_feats):
                G_out = gram_matrix(ofo)
                G_style = gram_matrix(s_)
                s_loss += nn.functional.mse_loss(G_out, G_style)

            # total loss is content loss + weighted style loss
            loss = c_loss + STYLE_WEIGHT * s_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch}/{EPOCHS} — Loss: {loss.item():.2f}")

    # save the trained model for this style
    out_path = os.path.join(OUT_DIR, f"{style_name}.pth")
    torch.save(model.state_dict(), out_path)
    print(f"Saved → {out_path}\n")
