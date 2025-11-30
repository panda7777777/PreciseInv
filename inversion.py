import os
import time
import logging
import warnings
import argparse
from tqdm import tqdm
from typing import List

import torch
import torch.nn.functional as F
from diffusers.utils import load_image
from diffusers import DDIMInverseScheduler

from utils import (
    load_model, model_type_to_imgsize, get_model_items, get_text_embeddings, one_step_inference, ModelTypes,
    is_image_file, validate_image_directory, load_images_from_directory, MyFlowMatchEulerDiscreteScheduler,
    pils_to_tensors, get_latent, SchedulerTypes, MyDDPMScheduler, set_flux_timesteps
)

warnings.filterwarnings("ignore")
logging.getLogger("diffusers").setLevel(logging.ERROR)


def main(run_args):
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Running on {device}\n")

    # Get parameters
    batch_size = run_args.batch_size
    model_name = run_args.model_name
    scheduler_name = run_args.scheduler_name
    prompt = run_args.prompt
    num_inference_steps = run_args.num_inference_steps
    guidance_scale = run_args.guidance_scale
    eta = run_args.eta
    save_dir = run_args.save_dir
    random_init = run_args.random_init
    lr = run_args.learning_rate
    max_iteration_steps = run_args.max_iteration_steps
    print(f"Diffusion Version: {model_name}\n")

    # Load model
    model_type = ModelTypes[model_name]
    img_size = model_type_to_imgsize(model_type)
    scheduler_type = SchedulerTypes[scheduler_name]

    pipe = load_model(model_type, scheduler_type).to(device)
    if model_type == ModelTypes.FLUX:
        set_flux_timesteps(pipe.scheduler, num_inference_steps, device=device)
    else:
        pipe.scheduler.set_timesteps(num_inference_steps)
    print(f"\nDiffusion Schedule:\n{pipe.scheduler.timesteps}")

    print("\nInverting ...")
    img_path = run_args.input_images
    # invert and reconstruct single image
    if os.path.isfile(img_path) and is_image_file(img_path):
        input_img = load_image(img_path).resize((img_size, img_size))
        start_time = time.time()
        invert_outputs = invert(
            model_type, pipe, input_img, prompt, negative_prompt='', guidance_scale=guidance_scale, eta=eta,
            lr=lr, random_init=random_init, max_steps=max_iteration_steps,
        )
        if isinstance(invert_outputs, tuple):
            inv_latents = invert_outputs[0]
            variance_noise_embeds = invert_outputs[1]
        else:
            inv_latents = invert_outputs
            variance_noise_embeds = None
        print(f"Inference Time: {time.time() - start_time:.2f} s\n")
        print("\nReconstructing ...")
        rec_img = reconstruct(
            pipe=pipe,
            inv_latents=inv_latents,
            num_inference_steps=num_inference_steps,
            prompt=prompt,
            guidance_scale=guidance_scale,
            variance_noise_embeds=variance_noise_embeds
        )[0]

        # save results
        os.makedirs(save_dir, exist_ok=True)
        img_stem = os.path.splitext(os.path.basename(img_path))[0]
        sub_folder_name = (
            f"Image_{img_stem}_Inversion_{model_name}_{scheduler_name}_"
            f"Step_{num_inference_steps}_Eta_{eta}"
        )
        save_path = os.path.join(save_dir, sub_folder_name)
        os.makedirs(save_path, exist_ok=True)
        input_img.save(os.path.join(save_path, "input_img.jpg"))
        rec_img.save(os.path.join(save_path, "rec_img.jpg"))

    # batch processing a set of images
    elif os.path.isdir(img_path):
        # load images
        img_folder_path = img_path
        img_folder_name = os.path.basename(img_folder_path)
        validate_image_directory(img_folder_path)
        input_imgs, file_names = load_images_from_directory(img_folder_path, img_size)

        # invert
        batch_inputs = [input_imgs[i:i + batch_size] for i in range(0, len(input_imgs), batch_size)]
        inv_outputs = []
        for input_img in tqdm(batch_inputs):
            inv_output = invert(
                model_type, pipe, input_img, prompt, negative_prompt='', guidance_scale=guidance_scale, eta=eta,
                lr=lr, random_init=random_init, show_training_info=False, max_steps=max_iteration_steps,
            )
            inv_outputs.append(inv_output)

        # reconstruct
        print("\nReconstructing ...")
        rec_imgs = []
        for inv_output in inv_outputs:
            if isinstance(inv_output, tuple):
                inv_latent = inv_output[0]
                variance_noise_embeds = inv_output[1]
            else:
                inv_latent = inv_output
                variance_noise_embeds = None
            batch_rec_img = reconstruct(
                pipe=pipe,
                inv_latents=inv_latent,
                num_inference_steps=num_inference_steps,
                prompt=prompt,
                guidance_scale=guidance_scale,
                variance_noise_embeds=variance_noise_embeds
            )
            for rec_img in batch_rec_img:
                rec_imgs.append(rec_img)

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir,
            f"Dataset_{img_folder_name.replace('_',  '-')}_Inversion_{model_name}"
            f"_{scheduler_name}_Steps_{num_inference_steps}_Eta_{eta}"
        )
        os.makedirs(save_path, exist_ok=True)
        for i in range(len(input_imgs)):
            org_save_path = os.path.join(save_path, 'org_images')
            rec_save_path = os.path.join(save_path, 'rec_images')
            os.makedirs(org_save_path, exist_ok=True)
            os.makedirs(rec_save_path, exist_ok=True)

            file_name = file_names[i]
            input_img = input_imgs[i]
            rec_img = rec_imgs[i]

            input_img.save(os.path.join(org_save_path, f"org_{file_name}.jpg"))
            rec_img.save(os.path.join(rec_save_path, f"rec_{file_name}.jpg"))
    else:
        raise ValueError(f"Invalid input path: '{img_path}'. Must be an image file or a directory.")


def invert(
        model_type, pipe, input_imgs, prompt="", negative_prompt="", guidance_scale=0., eta=None, end_timestep=None,
        lr=0.1, random_init=False, show_training_info=None, max_steps=None,
):
    device = pipe.device
    do_classifier_free_guidance = guidance_scale > 0

    # prepare model
    vae, model, scheduler = get_model_items(pipe)
    num_inference_steps = scheduler.num_inference_steps
    dtype = model.dtype
    assert dtype in [torch.float16, torch.bfloat16]

    # prepare latents
    img_tensor = pils_to_tensors(input_imgs)
    batch_size = img_tensor.size(0)
    latents = get_latent(model_type, pipe, img_tensor, device)
    if model_type == ModelTypes.FLUX:
        with torch.no_grad():
            latents, latent_image_ids = pipe.my_prepare_latents(
                batch_size,
                num_channels_latents = model.config.in_channels // 4,
                height=1024,
                width=1024,
                dtype=dtype,
                device=device,
                latents=latents,
                generator=None
            )
    else:
        latent_image_ids = None

    # prepare text embeddings
    (
        prompt_embeds,
        pooled_prompt_embeds,
        added_cond_kwargs,
        text_ids
    ) = get_text_embeddings(
        model_type, pipe, prompt, negative_prompt=negative_prompt,
        batch_size=batch_size, do_classifier_free_guidance=do_classifier_free_guidance
    )

    # prepare timesteps
    if not random_init and model_type not in [ModelTypes.SD3, ModelTypes.FLUX]:
        reverse_scheduler = DDIMInverseScheduler.from_config(scheduler.config)
        reverse_scheduler.set_timesteps(num_inference_steps)
        timesteps = reverse_scheduler.timesteps
    else:
        timesteps = reversed(scheduler.timesteps)
        reverse_scheduler = None

    # prepare training items
    loss_fn = torch.nn.MSELoss()
    scalers = [torch.amp.GradScaler() for _ in range(batch_size)]
    if max_steps is None:
        max_steps = 500  # 500
    if eta is None:
        if num_inference_steps <= 2:
            eta = 1e-2
        else:
            eta = 1e-5
    end_t = torch.as_tensor(end_timestep) if end_timestep is not None else None
    if end_t is not None and end_t not in timesteps:
        raise ValueError(f"End step must be in {timesteps}. Received: {end_timestep}.")
    history = {}
    noise_embeds = []
    variance_noise_embeds = None
    if isinstance(scheduler, MyDDPMScheduler):
        variance_noise_embeds = []
    if show_training_info is None:
        show_training_info = batch_size == 1

    # looping
    for i in range(num_inference_steps):
        steps = 0
        min_eval_loss = torch.full((batch_size,), float('inf'), device=device)
        converged = torch.full((batch_size,), False, device=device)
        non_improving_steps = torch.full((batch_size,), 0, device=device)
        t = timesteps[i]

        with torch.no_grad():

            # x_0 --> x_t-1 (ground truth)
            if i > 0:
                t_prev = timesteps[i - 1]
                noise_embeds[i - 1] = noise_embeds[i - 1].detach().half()
                noise_prev = noise_embeds[i - 1]
                if not isinstance(scheduler, MyFlowMatchEulerDiscreteScheduler):
                    noisy_img_t_prev = scheduler.add_noise(original_samples=latents, noise=noise_prev, timesteps=t_prev)
                else:
                    noisy_img_t_prev = scheduler.scale_noise(
                        sample=latents,
                        timestep=t_prev.expand(latents.size(0)),
                        noise=noise_prev
                    )
            else:
                noisy_img_t_prev = latents

            # init noise embeddings
            if not random_init and reverse_scheduler is not None:  # use one-step ddim inversion
                noise_pred = one_step_inference(
                    model=model,
                    scheduler=scheduler,
                    latents=noisy_img_t_prev,
                    prompt_embeds=prompt_embeds,
                    timestep=t,
                    added_cond_kwargs=added_cond_kwargs,
                    guidance_scale=guidance_scale,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    text_ids=text_ids,
                    latent_image_ids=latent_image_ids
                )
                init_noise_embed = noise_pred.detach().float()
            else:  # random init
                init_noise_embed = torch.randn_like(latents, dtype=torch.float32, device=device)  # [1, 16, 128, 128]

        noise_embed = [torch.nn.Parameter(init_noise_embed[j], requires_grad=True) for j in range(batch_size)]

        variance_noise_embed = None
        if variance_noise_embeds is not None:
            variance_noise_embed = [
                torch.nn.Parameter(init_noise_embed[j].clone(), requires_grad=True) for j in range(batch_size)
            ]

        optimizers = [
            torch.optim.AdamW(
                params=[noise_embed[j]] if variance_noise_embed is None else [noise_embed[j], variance_noise_embed[j]],
                lr=lr
            ) for j in range(batch_size)
        ]

        with torch.no_grad():
            best_noise_embed = torch.stack(noise_embed, dim=0).clone().detach()
            best_variance_noise_embed = torch.stack(
                variance_noise_embed, dim=0
            ).clone().detach() if variance_noise_embed is not None else None
            noise_embeds.append(best_noise_embed)
            if variance_noise_embeds is not None:
                variance_noise_embeds.append(best_variance_noise_embed)

        history_name = f'timestep{t.long().item()}'
        history[history_name] = {
            'train_loss': [],
            'eval_loss': [],
        }

        while not converged.all():
            steps = steps + 1

            # Before training begins, we conduct evaluation for initializing the value of `min_eval_loss`.
            if steps == 1:
                eval_loss = evaluate(
                    model=model,
                    scheduler=scheduler,
                    latents=latents,
                    noise_embeds=noise_embed,
                    timestep=t,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    added_cond_kwargs=added_cond_kwargs,
                    noisy_img_t_prev=noisy_img_t_prev,
                    guidance_scale=guidance_scale,
                    variance_noise_embeds=variance_noise_embed,
                    text_ids=text_ids,
                    latent_image_ids=latent_image_ids
                )

                min_eval_loss, converged, best_noise_embed, non_improving_steps, best_variance_noise_embed = update(
                    eval_loss=eval_loss,
                    min_eval_loss=min_eval_loss,
                    batch_size=batch_size,
                    converged=converged,
                    eta=eta,
                    best_noise_embed=best_noise_embed,
                    noise_embed=noise_embed,
                    non_improving_steps=non_improving_steps,
                    best_variance_noise_embed=best_variance_noise_embed,
                    variance_noise_embed=variance_noise_embed,
                )

                if converged.all():
                    if show_training_info:
                        print(f"Timestep [{i + 1}/{num_inference_steps}] Converged.")
                    break

            # forward
            with torch.amp.autocast('cuda', dtype=dtype):  # Use autocast for mixed precision
                batch_noise_embed = torch.stack(noise_embed, dim=0)
                if variance_noise_embed is not None:
                    batch_variance_noise_embed = torch.stack(variance_noise_embed, dim=0)
                else:
                    batch_variance_noise_embed = None
                # x_0 --> x_t
                if not model_type in [ModelTypes.SD3, ModelTypes.FLUX]:
                    noisy_img_t = scheduler.add_noise(original_samples=latents, noise=batch_noise_embed, timesteps=t)
                else:
                    noisy_img_t = scheduler.scale_noise(sample=latents, timestep=t.expand(latents.size(0)), noise=batch_noise_embed)
                # predict noise residual
                noise_pred = one_step_inference(
                    model=model,
                    scheduler=scheduler,
                    latents=noisy_img_t,
                    prompt_embeds=prompt_embeds,
                    timestep=t,
                    added_cond_kwargs=added_cond_kwargs,
                    guidance_scale=guidance_scale,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    text_ids=text_ids,
                    latent_image_ids=latent_image_ids
                )
                if isinstance(scheduler, MyDDPMScheduler):
                    noisy_img_t_prev_pred = scheduler.step(
                        model_output=noise_pred,
                        timestep=t,
                        sample=noisy_img_t,
                        return_dict=False,
                        variance_noise=batch_variance_noise_embed
                    )[0]
                else:
                    noisy_img_t_prev_pred = scheduler.step(
                        model_output=noise_pred,
                        timestep=t,
                        sample=noisy_img_t,
                        return_dict=False
                    )[0]

                # compute train loss & eval loss
                losses = [loss_fn(noisy_img_t_prev_pred[j], noisy_img_t_prev[j]) for j in range(batch_size)]
                eval_loss = torch.as_tensor([loss.item() for loss in losses], device=device)

                # evaluation
                min_eval_loss, converged, best_noise_embed, non_improving_steps, best_variance_noise_embed = update(
                    eval_loss=eval_loss,
                    min_eval_loss=min_eval_loss,
                    batch_size=batch_size,
                    converged=converged,
                    eta=eta,
                    best_noise_embed=best_noise_embed,
                    noise_embed=noise_embed,
                    non_improving_steps=non_improving_steps,
                    best_variance_noise_embed=best_variance_noise_embed,
                    variance_noise_embed=variance_noise_embed,
                )
                if converged.all() or non_improving_steps[~converged].max() > 25 or steps > max_steps:  # 25
                    break

            # backpropagation
            for j in range(batch_size):
                scalers[j].scale(losses[j]).backward(retain_graph=True)
                scalers[j].step(optimizers[j])
                scalers[j].update()

            # record training history
            loss = torch.as_tensor(losses).mean().item()
            eval_loss = eval_loss.max().item()
            history[history_name]['train_loss'].append(loss)
            history[history_name]['eval_loss'].append(eval_loss)

            if show_training_info:
                print(
                    f"Timestep [{i + 1}/{num_inference_steps}] | Step {steps} | Loss: {loss:.10f} | "
                    f"Eval. Loss: {eval_loss:.10f} | Min. Eval. Loss: {min_eval_loss.max().item():.10f}"
                )

        noise_embeds[i] = best_noise_embed
        if variance_noise_embed is not None:
            variance_noise_embeds[i] = best_variance_noise_embed
        if show_training_info:
            print()

        if end_t is not None and t == end_t:
            break

    # x_0 --> x_T
    last_noise_embed = noise_embeds[-1]
    if end_t is None:
        last_timestep = timesteps[-1]
    else:
        last_timestep = torch.as_tensor(end_t, device=device)
    if not model_type == ModelTypes.SD3:
        inv_latents = scheduler.add_noise(original_samples=latents, noise=last_noise_embed, timesteps=last_timestep)
    else:
        inv_latents = scheduler.scale_noise(sample=latents, timestep=last_timestep.expand(latents.size(0)), noise=last_noise_embed)
    if variance_noise_embeds is None:
        return inv_latents
    else:
        return inv_latents, variance_noise_embeds


def reconstruct(pipe, inv_latents, num_inference_steps, prompt="", guidance_scale=0., variance_noise_embeds=None):
    device = pipe.device
    dtype = pipe.dtype
    inv_latents = inv_latents.to(device).to(dtype)

    batch_size = inv_latents.size(0)

    if isinstance(prompt, str):
        num_images_per_prompt = batch_size
    elif isinstance(prompt, list):
        num_images_per_prompt = 1
    else:
        raise ValueError(f'Prompt must be a string or list of strings, but got {type(prompt)}.')

    if variance_noise_embeds is None:
        rec_img = pipe(
            prompt=prompt,
            latents=inv_latents,
            num_inference_steps=num_inference_steps,
            num_images_per_prompt=num_images_per_prompt,
            guidance_scale=guidance_scale
        ).images[:batch_size + 1]
    else:
        rec_img = pipe(
            prompt=prompt,
            latents=inv_latents,
            num_inference_steps=num_inference_steps,
            num_images_per_prompt=num_images_per_prompt,
            guidance_scale=guidance_scale,
            variance_noise_embeds=variance_noise_embeds
        ).images[:batch_size + 1]
    return rec_img


def update(
        eval_loss: torch.Tensor,
        min_eval_loss: torch.Tensor,
        batch_size: int,
        converged: torch.Tensor,
        eta: float,
        best_noise_embed: torch.Tensor,
        noise_embed: List[torch.nn.Parameter],
        non_improving_steps: torch.Tensor,
        best_variance_noise_embed=None,
        variance_noise_embed=None,
):
    improved = eval_loss <= min_eval_loss
    min_eval_loss[improved] = eval_loss[improved]

    for j in range(batch_size):
        converged[j] = min_eval_loss[j] < eta

    for j in torch.where(improved)[0]:
        best_noise_embed[j] = noise_embed[j].clone().detach()
        non_improving_steps[j] = 0
        if best_variance_noise_embed is not None:
            best_variance_noise_embed[j] = variance_noise_embed[j].clone().detach()

    for j in torch.where(~improved)[0]:
        non_improving_steps[j] += 1

    return min_eval_loss, converged, best_noise_embed, non_improving_steps, best_variance_noise_embed


@torch.no_grad()
def evaluate(
        model, scheduler, latents, noise_embeds, timestep, prompt_embeds, pooled_prompt_embeds, added_cond_kwargs, noisy_img_t_prev,
        guidance_scale, variance_noise_embeds=None, text_ids=None, latent_image_ids=None,
):
    dtype = model.dtype

    if isinstance(noise_embeds, list):
        batch_noise_embed = torch.stack(noise_embeds, dim=0)
    else:
        batch_noise_embed = noise_embeds

    if isinstance(variance_noise_embeds, list):
        batch_variance_noise_embed = torch.stack(variance_noise_embeds, dim=0)
    else:
        batch_variance_noise_embed = variance_noise_embeds

    if not isinstance(scheduler, MyFlowMatchEulerDiscreteScheduler):
        eval_noisy_img_t = scheduler.add_noise(
            original_samples=latents,
            noise=batch_noise_embed,
            timesteps=timestep
        ).to(dtype)
    else:
        timestep = timestep.expand(latents.size(0))
        eval_noisy_img_t = scheduler.scale_noise(
            sample=latents,
            timestep=timestep,
            noise=batch_noise_embed
        ).to(dtype)
    noise_pred = one_step_inference(
        model=model,
        scheduler=scheduler,
        latents=eval_noisy_img_t,
        prompt_embeds=prompt_embeds,
        timestep=timestep,
        added_cond_kwargs=added_cond_kwargs,
        guidance_scale=guidance_scale,
        pooled_prompt_embeds=pooled_prompt_embeds,
        text_ids=text_ids,
        latent_image_ids=latent_image_ids
    )
    if isinstance(scheduler, MyDDPMScheduler):
        eval_noisy_img_t_prev_pred = scheduler.step(
            model_output=noise_pred,
            timestep=timestep,
            sample=eval_noisy_img_t,
            return_dict=False,
            variance_noise=batch_variance_noise_embed,
        )[0]
    else:
        eval_noisy_img_t_prev_pred = scheduler.step(
            model_output=noise_pred,
            timestep=timestep,
            sample=eval_noisy_img_t,
            return_dict=False,
        )[0]
    eval_loss = F.mse_loss(eval_noisy_img_t_prev_pred, noisy_img_t_prev, reduction='none')
    eval_loss = eval_loss.view(eval_loss.size(0), -1).mean(dim=1)  # shape: [B]
    eval_loss = eval_loss.float()

    return eval_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_images", type=str, required=True,
        help="Path to the input image(s). If batch_size is set to 1, this must be a single image file path. "
             "If batch_size > 1, this must be a directory containing multiple image files."
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Number of images to process simultaneously. A value of 1 indicates single-image processing; "
             "values greater than 1 enable batched inversion. (default: 1)"
    )
    parser.add_argument(
        "--model_name", type=str, choices=[e.name for e in ModelTypes], default="SD14",
        help="Name of the diffusion model to use. "
             "Options include: SD14, SD15, SD21, SDXL, LCM_SD15, LCM_SDXL. (default: SD14)"
    )
    parser.add_argument(
        "--scheduler_name", type=str, choices=[e.name for e in SchedulerTypes], default="DDIM",
        help="Name of the diffusion scheduler to use. Options include: DDIM, DDPM, Euler. (default: DDIM)"
    )
    parser.add_argument(
        "--prompt", type=str, default="",
        help="Optional text prompt for the text-to-image diffusion model. "
             "An empty prompt is recommended for inversion tasks. (default: empty string)"
    )
    parser.add_argument(
        "--num_inference_steps", type=int, default=2,
        help="Number of inference steps used in the diffusion process. (default: 2)"
    )
    parser.add_argument(
        "--random_init", action="store_true",
        help="Use random initialization (overrides DDIM initialization)."
    )
    parser.add_argument(
        '--guidance_scale', type=float, default=0.,
        help="Guidance scale for classifier-free guidance during the diffusion process. "
             "A value of 0 disables guidance and is recommended for inversion tasks. (default: 0.0)"
    )
    parser.add_argument(
        '--eta', type=float, default=0.01,
        help="Threshold for the inversion MSE at each timestep t. (default: 0.01)"
             "The optimization proceeds to the next step only when the current MSE falls below eta. "
    )
    parser.add_argument(
        '--learning_rate', type=float, default=0.1,
        help="Learning rate for diffusion inversion optimizing process. (default: 0.1)"
    )
    parser.add_argument(
        "--save_dir", type=str, default="outputs",
        help="Directory where the output results will be saved. "
             "Will be created if it does not exist. (default: outputs)"
    )
    parser.add_argument(
        "--max_iteration_steps", type=int, default=1000,
        help="Maximum number of iterations during optimization. (default: 1000)"
    )
    args = parser.parse_args()

    torch.manual_seed(0)

    main(args)
