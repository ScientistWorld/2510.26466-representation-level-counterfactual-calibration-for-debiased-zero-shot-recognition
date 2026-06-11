import torch
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
import os
from torch.profiler import profile, record_function, ProfilerActivity

# ========== 配置 ==========
image_path = "bird.jpg"
base_prompt = "a photo of a bird "
bg_prompts = [
    # "in a bamboo forest with a green background.",
    "flying over the water with a city skyline in the background.",
    # "perched on a car window.",
    # "standing in the snow in a forest.",
    # "standing on a tree stump in the woods.",
    # "swimming in a lake with mountains in the background.",
    # "standing on the beach looking up."
]
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# ========== 加载模型 ==========
pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
    "timbrooks/instruct-pix2pix",
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")

pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

# ========== 加载图像 ==========
image = Image.open(image_path).convert("RGB")
image = image.resize((512, 512))

prompt = base_prompt + bg_prompts[0]  # 只分析第一个 prompt

# ========== 执行 Profiler ==========
# with profile(
#         activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
#         with_flops=True,
#         record_shapes=True
# ) as prof:
#     result = pipe(prompt, image=image, num_inference_steps=100, image_guidance_scale=1.2).images[0]

# print(prof.key_averages().table(sort_by="flops", row_limit=10))

#
with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True
) as prof:
    # ========== 批量生成 ==========
    for idx, bg in enumerate(bg_prompts):
        prompt = base_prompt + bg

        result = pipe(prompt, image=image, num_inference_steps=100, image_guidance_scale=1.2).images[0]

        # 显示并保存结果
        # result.show()
        # save_path = os.path.join(output_dir, f"enhanced_image_{idx}.jpg")
        # result.save(save_path)
        # print(f"Saved: {save_path}")

# print(prof.key_averages().table(sort_by="flops", row_limit=10))
total_flops = 0

for evt in prof.key_averages():
    if hasattr(evt, "flops"):
        total_flops += evt.flops
        # 只统计模型相关的操作（可以根据需要调整过滤条件）

print(f"Profile期间总FLOPS: {total_flops / 1e9} GFLOPs")