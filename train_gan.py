import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image

# ================== 配置 ==================
DATASET_PATH = r"D:\PYTHONde\bs\sjj\dataset_v1\dataset\Shinkai"
SAVE_PATH = r"D:\PYTHONde\bs\style_transfer_output"

EPOCHS = 100
BATCH_SIZE = 4
IMG_SIZE = 256
LR = 2e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================== 数据集 ==================
class ShinkaiDataset(Dataset):
    def __init__(self, root):
        self.smooth_dir = os.path.join(root, "smooth")
        self.style_dir = os.path.join(root, "style")

        self.files = sorted(os.listdir(self.smooth_dir))

        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        smooth = Image.open(os.path.join(self.smooth_dir, name)).convert("RGB")
        style = Image.open(os.path.join(self.style_dir, name)).convert("RGB")

        return self.transform(smooth), self.transform(style)

# ================== Generator ==================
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
            nn.Conv2d(3,64,7,1,3),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64,128,3,2,1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(128,256,3,2,1),
            nn.InstanceNorm2d(256),
            nn.ReLU(True)
        )
        self.res = nn.Sequential(*[ResBlock(256) for _ in range(6)])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256,128,3,2,1,1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128,64,3,2,1,1),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64,3,7,1,3),
            nn.Tanh()
        )
    def forward(self,x):
        x=self.encoder(x)
        x=self.res(x)
        x=self.decoder(x)
        return x

# ================== Discriminator ==================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(6,64,4,2,1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64,128,4,2,1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128,256,4,2,1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256,1,4,1,1)
        )
    def forward(self,x,y):
        return self.model(torch.cat([x,y],1))

# ================== 训练 ==================
def train():

    dataset = ShinkaiDataset(DATASET_PATH)
    loader = DataLoader(dataset, BATCH_SIZE, shuffle=True)

    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)

    opt_G = optim.Adam(G.parameters(), LR, betas=(0.5,0.999))
    opt_D = optim.Adam(D.parameters(), LR, betas=(0.5,0.999))

    adv_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    vgg = models.vgg19(pretrained=True).features[:16].to(DEVICE).eval()
    for p in vgg.parameters():
        p.requires_grad=False

    mse_loss = nn.MSELoss()

    for epoch in range(EPOCHS):
        for i,(smooth,style) in enumerate(loader):

            smooth,style = smooth.to(DEVICE), style.to(DEVICE)

            # ================= Train D =================
            fake = G(smooth).detach()

            real_pred = D(smooth,style)
            fake_pred = D(smooth,fake)

            real_loss = adv_loss(real_pred, torch.ones_like(real_pred))
            fake_loss = adv_loss(fake_pred, torch.zeros_like(fake_pred))

            d_loss = (real_loss+fake_loss)/2

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # ================= Train G =================
            fake = G(smooth)
            fake_pred = D(smooth,fake)

            gan_loss = adv_loss(fake_pred, torch.ones_like(fake_pred))
            pixel_loss = l1_loss(fake,style)

            feat_fake = vgg(fake)
            feat_style = vgg(style)
            perceptual_loss = mse_loss(feat_fake, feat_style)

            g_loss = gan_loss + 10*pixel_loss + perceptual_loss

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

        print(f"Epoch {epoch+1}/{EPOCHS} | G:{g_loss.item():.4f} | D:{d_loss.item():.4f}")

    os.makedirs(SAVE_PATH, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(SAVE_PATH,"shinkai_gan.pth"))
    print("GAN模型已保存！")

if __name__=="__main__":
    train()