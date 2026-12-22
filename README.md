# Neural Style Transfer pytorch

A **fast**, **interactive** Streamlit app that applies artistic styles to images in under a second using **pretrained feed‑forward style‑transfer models** (Johnson et al.).

---

## 🚀 Project Overview

This repository showcases:

* **TransformerNet**: A feed‑forward Convolutional Neural Network that stylizes images in one forward pass.
* **Pretrained Weights**: Four artistic styles (`candy`, `mosaic`, `rain_princess`, `udnie`) loaded from `.pth` files.
* **Streamlit UI**: Web interface for users to upload an image, choose a style, and download the stylized output.

---

## 📁 Repository Structure

```
├── app.py                # Streamlit application
├── style_transfer.py     # Inference helper functions
├── transformer_net.py     # Model definition for TransformerNet
├── saved_models/         # Pretrained .pth files for each style
│   ├── candy.pth
│   ├── mosaic.pth
│   ├── rain_princess.pth
│   └── udnie.pth
├── assets/               # Images, GIFs for README and demo
├── requirements.txt      # Python dependencies
└── README.md             # This documentation
```

---

## 🖼️ Example Input & Output

Here’s a quick demonstration of the app:

| Original Image              | Stylized Output ("candy")   |
| --------------              | --------------------------   |
|![](assets/image.png)     |![](assets/candy.png) |

## 🏋️‍♂️ Optional: Training Script

For those interested in **retraining** or **fine‑tuning** the style models, the `train_styles.py` script demonstrates:

* Loading a dataset of content images and style images
* Setting up the **TransformerNet** architecture
* Computing content and style losses using a pretrained VGG network and Gram matrices
* Optimizing the feed‑forward model over multiple epochs

> ⚠️ **Note:** The models in `saved_models/` are already pretrained. Running this script is optional and intended for learning or creating new styles.


## 📥 Installation & Usage

1. **Clone the repo**

   ```bash
   git clone https://github.com/hemantnagar123/Neural-style-transfer-pytorch.git
   cd Neural-style-transfer-pytorch
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app**

   ```bash
   streamlit run app.py
   ```

4. **Interact**

   * Upload any JPG/PNG image
   * Select one of the four styles from the dropdown
   * Click **"Add Style"** to view & download your stylized image.

---

## 🔧 How It Works

1. **Image Preprocessing**:

   * Resize to 256×256 px
   * Convert to a tensor in `[0, 255]` range

2. **Model Inference**:

   * TransformerNet forward pass: one convolutional encoder → residual blocks → decoder
   * Produces a stylized image tensor in `[0, 255]` range

3. **Postprocessing**:

   * Clamp tensor to valid range
   * Convert tensor back to PIL image

---

## 🔬 Architectural Details

### TransformerNet

* **Encoder**:

  * `ConvLayer(3→32, 9×9, stride=1)` + `InstanceNorm` + ReLU
  * `ConvLayer(32→64, 3×3, stride=2)` + `InstanceNorm` + ReLU
  * `ConvLayer(64→128, 3×3, stride=2)` + `InstanceNorm` + ReLU

* **Residual Blocks** *(5 blocks)*:

  $$
    \mathrm{Block}(x) = x + \mathrm{IN}\bigl(\mathrm{Conv2d}\bigl(\mathrm{ReLU}(\mathrm{IN}(\mathrm{Conv2d}(x)))\bigr)\bigr)
  $$

* **Decoder**:

  * Upsample ×2 → `ConvLayer(128→64, ...)` + `InstanceNorm` + ReLU
  * Upsample ×2 → `ConvLayer(64→32, ...)` + `InstanceNorm` + ReLU
  * `ConvLayer(32→3, 9×9, stride=1)` → output image

### Loss Functions *(during training)*

`train_styles.py` compares images with a pretrained **VGG16** network, not pixel by pixel. It uses the features $F_1$ to $F_4$ from four of its layers: `relu1_2`, `relu2_2`, `relu3_3` and `relu4_3`.

In the formulas, $x$ is the photo, $s$ is the style image and $y$ is the output of TransformerNet.

**Content loss:** the output should show the same things as the photo.

```math
L_{content} = \mathrm{MSE}(F_3(y), F_3(x))
```

**Gram matrix:** shows which features appear together. This describes the style without the layout. $C$, $H$ and $W$ are the channels, height and width of the features.

```math
G_l(y)_{ij} = \frac{1}{C H W} \sum_{k} F_l(y)_{ik} F_l(y)_{jk}
```

**Style loss:** the output should have the same style as the style image.

```math
L_{style} = \sum_{l=1}^{4} \mathrm{MSE}(G_l(y), G_l(s))
```

**Total loss:**

```math
L = L_{content} + 10^5 \cdot L_{style}
```

---

## 📚 Resources & References

* **Johnson et al. (2016)**: Perceptual losses for real-time style transfer and super-resolution.
  *Paper*: [https://arxiv.org/abs/1603.08155](https://arxiv.org/abs/1603.08155)
  *PyTorch reference*: [https://github.com/jcjohnson/fast-neural-style](https://github.com/jcjohnson/fast-neural-style)

* **PyTorch Hub**: Fetch pretrained models with `torch.hub.load('pytorch/fast_neural_style', style_name)`

* **Streamlit Docs**: [https://docs.streamlit.io](https://docs.streamlit.io)

---

## 📝 Acknowledgements

* Pretrained weights courtesy of jcjohnson/fast-neural-style repository.
* Model architecture adapted from the original Johnson et al. paper.

---

