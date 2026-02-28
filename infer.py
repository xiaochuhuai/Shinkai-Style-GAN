import os
import sys
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# ================== 参数 ==================
MODEL_PATH = "shinkai_gan.pth"  # GAN训练后的模型
IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================== Generator结构（必须和训练一致） ==================
class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c),
            nn.ReLU(True),
            nn.Conv2d(c, c, 3, 1, 1),
            nn.InstanceNorm2d(c)
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, 1, 3),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(128, 256, 3, 2, 1),
            nn.InstanceNorm2d(256),
            nn.ReLU(True),
        )
        self.res = nn.Sequential(*[ResBlock(256) for _ in range(6)])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, 2, 1, 1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, 1),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 3, 7, 1, 3),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.res(x)
        x = self.decoder(x)
        return x


# ================== 推理函数 ==================
def run_inference(input_path, output_path=None):

    if not os.path.exists(input_path):
        print("输入图片不存在")
        return

    if output_path is None:
        output_path = os.path.splitext(input_path)[0] + "_shinkai.jpg"

    # 加载模型
    model = Generator().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    img = Image.open(input_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)

    # 反归一化
    output = output.squeeze(0).cpu()
    output = output * 0.5 + 0.5
    output = output.clamp(0, 1)

    result = transforms.ToPILImage()(output)
    result.save(output_path)

    print("转换完成:", output_path)


# ================== 命令行入口 ==================
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("用法: python infer.py 输入图片路径 [输出路径]")
        print("示例: python infer.py test.jpg result.jpg")
        sys.exit()

    input_image = sys.argv[1]
    output_image = sys.argv[2] if len(sys.argv) > 2 else None

    run_inference(input_image, output_image)