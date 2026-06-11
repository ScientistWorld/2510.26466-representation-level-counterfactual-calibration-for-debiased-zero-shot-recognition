import torch
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
import os
import sys
import re
from multiprocessing import Process
import csv

project_root = os.path.abspath(os.getcwd())
sys.path.append(project_root)

# ========== 配置 ==========
data_root = os.path.join(project_root, "data", "waterbirds")
output_root = os.path.join(project_root, "outputs")
base_prompt = "a photo of a bird "
bg_prompts = [
    "in a bamboo forest with a green background.",
    "flying over the water with a city skyline in the background.",
    "perched on a car window.",
    "standing in the snow in a forest.",
    "standing on a tree stump in the woods.",
    "swimming in a lake with mountains in the background.",
    "standing on the beach looking up."
]
os.makedirs(output_root, exist_ok=True)

# ========== 工具函数 ==========

def get_all_image_files(root_dir):
    image_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                rel_dir = os.path.relpath(dirpath, root_dir)
                image_files.append((os.path.join(dirpath, fname), rel_dir, fname))
    return image_files

# ========== 主处理 ==========
pipelines = {}  # 缓存每个GPU的pipe

def process_folders_on_gpu(folders, gpu_id):
    # 这里是你原来的处理逻辑，只是把gpu固定为cuda:gpu_id
    # 遍历folders，加载模型到cuda:gpu_id，处理图片
    print(f"进程 {os.getpid()} 开始处理 GPU {gpu_id}")
    for folder in folders:
        folder_path = os.path.join(data_root, folder)
        if gpu_id not in pipelines:
            print(f"加载模型到 {gpu_id}")
            pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
                "timbrooks/instruct-pix2pix",
                torch_dtype=torch.float16,
                safety_checker=None
            ).to(f"cuda:{gpu_id}")
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
            pipelines[gpu_id] = pipe
        else:
            pipe = pipelines[gpu_id]

        # 1. 读取metadata.csv，筛选split==2的图片
        split2_images = set()
        with open(os.path.join(data_root, "metadata.csv"), newline='') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                if row['split'] == '2':
                    split2_images.add(row['img_filename'])
        
        # print(len(split2_images))

        # 2. 在process_folders_on_gpu里，只处理split2_images里的图片
        for dirpath, _, filenames in os.walk(folder_path):
            rel_dir = os.path.relpath(dirpath, data_root)
            for fname in filenames:
                rel_path = os.path.join(rel_dir, fname)
                # print(rel_path)
                if rel_path not in split2_images:
                    continue

                # print(os.path.join(dirpath, fname))
                # 处理图片
                try:
                    image = Image.open(os.path.join(dirpath, fname)).convert("RGB")
                    image = image.resize((512, 512))
                except Exception as e:
                    print(f"无法打开图片: {os.path.join(dirpath, fname)}, 错误: {e}")
                    continue
                for idx, bg in enumerate(bg_prompts):
                    prompt = base_prompt + bg
                    result = pipe(prompt, image=image, num_inference_steps=100, image_guidance_scale=1.2).images[0]
                    # 构建输出路径
                    save_dir = os.path.join(output_root, rel_dir)
                    os.makedirs(save_dir, exist_ok=True)
                    name, ext = os.path.splitext(fname)
                    save_path = os.path.join(save_dir, f"{name}_enhanced_{idx}{ext}")
                    result.save(save_path)
                    print(f"Saved: {save_path}")
    print(f"进程 {os.getpid()} 完成 GPU {gpu_id} 处理")


if __name__ == "__main__":
    # 1. 获取所有子文件夹，排序
    all_folders = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    all_folders.sort()  # 保证顺序

    # 只保留051及以后的子文件夹
    all_folders = [f for f in all_folders if re.match(r"(\d+)", f) and int(re.match(r"(\d+)", f).group(1)) >= 51 and int(re.match(r"(\d+)", f).group(1)) <= 100]

    # 2. 分成三组
    # group0 = [f for i, f in enumerate(all_folders) if i % 3 == 0]
    # group1 = [f for i, f in enumerate(all_folders) if i % 3 == 1]
    # group2 = [f for i, f in enumerate(all_folders) if i % 3 == 2]

    # 3. 启动三个进程
    p0 = Process(target=process_folders_on_gpu, args=(all_folders, 2))
    # p1 = Process(target=process_folders_on_gpu, args=(group1, 1))
    # p2 = Process(target=process_folders_on_gpu, args=(group2, 2))
    p0.start()#; p1.start(); p2.start()
    p0.join()#; p1.join(); p2.join()

