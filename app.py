import os
import threading
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import sys
import os


# ================== 配置 ==================
if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
else:
    base_path = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(base_path, "shinkai_style.pth")

IMG_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================== 网络结构 ==================
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.InstanceNorm2d(channels)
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
        self.resblocks = nn.Sequential(*[ResBlock(256) for _ in range(6)])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 3, 2, 1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(True),
            nn.Conv2d(64, 3, 7, 1, 3),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.resblocks(x)
        x = self.decoder(x)
        return x


# ================== 主程序 ==================
class ShinkaiApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Shinkai Style Studio")
        self.root.geometry("900x500")

        self.model = Generator().to(DEVICE)
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        self.model.eval()

        self.create_ui()

    def create_ui(self):
        self.btn = ttk.Button(self.root, text="选择图片", command=self.load_image)
        self.btn.pack(pady=10)

        self.progress = ttk.Progressbar(self.root, mode='indeterminate')
        self.progress.pack(fill="x", padx=20)

        self.frame = tk.Frame(self.root)
        self.frame.pack()

        self.original_label = tk.Label(self.frame)
        self.original_label.grid(row=0, column=0, padx=20)

        self.result_label = tk.Label(self.frame)
        self.result_label.grid(row=0, column=1, padx=20)

    def load_image(self):
        file_path = filedialog.askopenfilename()
        if not file_path:
            return
        self.process_image(file_path)

    def process_image(self, path):
        threading.Thread(target=self.run_model, args=(path,)).start()

    def run_model(self, path):
        self.progress.start()

        transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

        img = Image.open(path).convert("RGB")
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = self.model(input_tensor)

        output = output.squeeze(0).cpu()
        output = output * 0.5 + 0.5
        output = output.clamp(0, 1)

        result = transforms.ToPILImage()(output)

        result_path = os.path.splitext(path)[0] + "_shinkai.jpg"
        result.save(result_path)

        self.show_images(img, result)
        self.progress.stop()

        messagebox.showinfo("完成", f"已保存：{result_path}")

    def show_images(self, original, result):
        original = original.resize((300, 300))
        result = result.resize((300, 300))

        self.tk_original = ImageTk.PhotoImage(original)
        self.tk_result = ImageTk.PhotoImage(result)

        self.original_label.config(image=self.tk_original)
        self.result_label.config(image=self.tk_result)


if __name__ == "__main__":
    root = tk.Tk()
    app = ShinkaiApp(root)
    root.mainloop()