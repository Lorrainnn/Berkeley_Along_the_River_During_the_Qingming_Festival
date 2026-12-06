"""Baseline MultiDiffusion denoising; imports do not load an ML framework."""

from .windows import window_starts


def multidiffusion(
    pipe,
    control_img,
    prompts,
    *,
    segment_width=1024,
    steps=30,
    guidance=7.0,
    cn_scale=0.7,
    stride=32,
    seed=280,
    style="",
    negative="",
    device="cuda",
    precision="float16",
):
    import numpy as np
    import torch
    from tqdm.auto import tqdm

    SEG_W, STYLE, NEG = segment_width, style, negative
    dtype = getattr(torch, precision)
    if control_img.shape[0] % 8 or control_img.shape[1] % 8:
        raise ValueError("Control dimensions must be divisible by eight.")
    if len(prompts) != control_img.shape[1] // SEG_W:
        raise ValueError("Supply one prompt per segment in left-to-right image order.")

    def embed(prompt):
        pe, npe, pp, npp = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=NEG,
            negative_prompt_2=NEG,
        )
        return (torch.cat([npe, pe]), torch.cat([npp, pp]))

    Hc, Wc = control_img.shape[:2]
    h, w, win = (Hc // 8, Wc // 8, SEG_W // 8)
    gen = torch.Generator(device).manual_seed(seed)
    latents = torch.randn((1, 4, h, w), generator=gen, device=device, dtype=dtype)
    pipe.scheduler.set_timesteps(steps, device=device)
    latents = latents * pipe.scheduler.init_noise_sigma
    embs = [embed(STYLE + p) for p in prompts]
    cond = torch.from_numpy(control_img).to(device, dtype).div(255).permute(2, 0, 1)[None]
    tids = torch.tensor([[Hc, SEG_W, 0, 0, Hc, SEG_W]] * 2, device=device, dtype=dtype)
    starts = window_starts(w, win, stride)
    u = torch.linspace(0, 1, win, device=device)
    taper = torch.minimum(u, 1 - u).mul(4).clamp(0.05, 1).view(1, 1, 1, win)
    for t in tqdm(pipe.scheduler.timesteps):
        val = torch.zeros(latents.shape, device=device)
        cnt = torch.zeros_like(val)
        for x0 in starts:
            seg = min(len(embs) - 1, int((x0 + win / 2) * 8 // SEG_W))
            pe, pp = embs[seg]
            li = pipe.scheduler.scale_model_input(torch.cat([latents[..., x0 : x0 + win]] * 2), t)
            ci = torch.cat([cond[..., x0 * 8 : (x0 + win) * 8]] * 2)
            ack = {"text_embeds": pp, "time_ids": tids}
            down, mid = pipe.controlnet(
                li,
                t,
                encoder_hidden_states=pe,
                controlnet_cond=ci,
                conditioning_scale=cn_scale,
                added_cond_kwargs=ack,
                return_dict=False,
            )
            eps = pipe.unet(
                li,
                t,
                encoder_hidden_states=pe,
                down_block_additional_residuals=down,
                mid_block_additional_residual=mid,
                added_cond_kwargs=ack,
                return_dict=False,
            )[0]
            eu, ec = eps.chunk(2)
            val[..., x0 : x0 + win] += (eu + guidance * (ec - eu)).float() * taper
            cnt[..., x0 : x0 + win] += taper
        latents = pipe.scheduler.step((val / cnt).to(dtype), t, latents).prev_sample
    img = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    return (img[0].float().permute(1, 2, 0).add(1).div(2).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
