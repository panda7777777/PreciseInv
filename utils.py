import os
import numpy as np
from enum import Enum
from PIL.Image import Image
from typing import Union, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from diffusers.utils import load_image
from diffusers import (
    StableDiffusionPipeline, StableDiffusionXLPipeline, StableDiffusion3Pipeline, DDIMScheduler,
    LCMScheduler, SD3Transformer2DModel, FlowMatchEulerDiscreteScheduler, DDPMScheduler, FluxPipeline,
    FluxTransformer2DModel
)
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput
from diffusers.schedulers.scheduling_ddpm import DDPMSchedulerOutput, randn_tensor


class ModelTypes(Enum):
    SD14 = 1
    SD15 = 2
    SD21 = 3
    SDXL = 4

    LCM_SD15 = 5
    LCM_SDXL = 6
    SDXL_Turbo = 7

    SD3 = 8
    FLUX = 9

class SchedulerTypes(Enum):
    DDIM = 1
    DDPM = 2
    Euler = 3


class MyDDIMScheduler(DDIMScheduler):
    def get_noise(self, original_samples, noisy_samples, timesteps):
        self.alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device)
        return compute_noise_from_samples(original_samples, noisy_samples, timesteps, self.alphas_cumprod)


class MyLCMScheduler(LCMScheduler):
    def get_noise(self, original_samples, noisy_samples, timesteps):
        self.alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device)
        return compute_noise_from_samples(original_samples, noisy_samples, timesteps, self.alphas_cumprod)


class MyDDPMScheduler(DDPMScheduler):
    def get_noise(self, original_samples, noisy_samples, timesteps):
        self.alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device)
        return compute_noise_from_samples(original_samples, noisy_samples, timesteps, self.alphas_cumprod)
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
        return_dict: bool = True,
        variance_noise: torch.Tensor = None,
    ) -> Union[DDPMSchedulerOutput, Tuple]:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~schedulers.scheduling_ddpm.DDPMSchedulerOutput`] or `tuple`.
            variance_noise (`torch.Tensor`, *optional*, defaults to `None`):
                The variance noise added to the diffusion process.

        Returns:
            [`~schedulers.scheduling_ddpm.DDPMSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_ddpm.DDPMSchedulerOutput`] is returned, otherwise a
                tuple is returned where the first element is the sample tensor.

        """
        t = timestep

        prev_t = self.previous_timestep(t)

        if model_output.shape[1] == sample.shape[1] * 2 and self.variance_type in ["learned", "learned_range"]:
            model_output, predicted_variance = torch.split(model_output, sample.shape[1], dim=1)
        else:
            predicted_variance = None

        # 1. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # 2. compute predicted original sample from predicted noise also called
        # "predicted x_0" of formula (15) from https://arxiv.org/pdf/2006.11239.pdf
        if self.config.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
        elif self.config.prediction_type == "sample":
            pred_original_sample = model_output
        elif self.config.prediction_type == "v_prediction":
            pred_original_sample = (alpha_prod_t**0.5) * sample - (beta_prod_t**0.5) * model_output
        else:
            raise ValueError(
                f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample` or"
                " `v_prediction`  for the DDPMScheduler."
            )

        # 3. Clip or threshold "predicted x_0"
        if self.config.thresholding:
            pred_original_sample = self._threshold_sample(pred_original_sample)
        elif self.config.clip_sample:
            pred_original_sample = pred_original_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        # 4. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5) * current_beta_t) / beta_prod_t
        current_sample_coeff = current_alpha_t ** (0.5) * beta_prod_t_prev / beta_prod_t

        # 5. Compute predicted previous sample µ_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample

        # 6. Add noise
        variance = 0
        if t > 0:
            device = model_output.device
            if variance_noise is None:
                variance_noise = randn_tensor(
                    model_output.shape, generator=generator, device=device, dtype=model_output.dtype
                )
            else:
                variance_noise = variance_noise.to(model_output.dtype)
            if self.variance_type == "fixed_small_log":
                variance = self._get_variance(t, predicted_variance=predicted_variance) * variance_noise
            elif self.variance_type == "learned_range":
                variance = self._get_variance(t, predicted_variance=predicted_variance)
                variance = torch.exp(0.5 * variance) * variance_noise
            else:
                variance = (self._get_variance(t, predicted_variance=predicted_variance) ** 0.5) * variance_noise

        pred_prev_sample = pred_prev_sample + variance

        if not return_dict:
            return (
                pred_prev_sample,
                pred_original_sample,
            )

        return DDPMSchedulerOutput(prev_sample=pred_prev_sample, pred_original_sample=pred_original_sample)


class MyFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):
    def step(
            self,
            model_output: torch.FloatTensor,
            timestep: Union[float, torch.FloatTensor],
            sample: torch.FloatTensor,
            s_churn: float = 0.0,
            s_tmin: float = 0.0,
            s_tmax: float = float("inf"),
            s_noise: float = 1.0,
            generator: Optional[torch.Generator] = None,
            return_dict: bool = True,
    ) -> Union[FlowMatchEulerDiscreteSchedulerOutput, Tuple]:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.FloatTensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.FloatTensor`):
                A current instance of a sample created by the diffusion process.
            s_churn (`float`):
            s_tmin  (`float`):
            s_tmax  (`float`):
            s_noise (`float`, defaults to 1.0):
                Scaling factor for noise added to the sample.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`):
                Whether or not to return a [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] or
                tuple.

        Returns:
            [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] is
                returned, otherwise a tuple is returned where the first element is the sample tensor.
        """

        if (
                isinstance(timestep, int)
                or isinstance(timestep, torch.IntTensor)
                or isinstance(timestep, torch.LongTensor)
        ):
            raise ValueError(
                (
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                    " `EulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                    " one of the `scheduler.timesteps` as a timestep."
                ),
            )

        self._init_step_index(timestep)

        # Upcast to avoid precision issues when computing prev_sample
        sample = sample.to(torch.float32)

        sigma = self.sigmas[self.step_index]
        sigma_next = self.sigmas[self.step_index + 1]

        prev_sample = sample + (sigma_next - sigma) * model_output

        # Cast sample back to model compatible dtype
        prev_sample = prev_sample.to(model_output.dtype)

        # upon completion increase step index by one
        self._step_index += 1

        if not return_dict:
            return (prev_sample,)

        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


def load_model(model_type, scheduler_type=SchedulerTypes.DDIM):
    model_paths = model_type_to_path(model_type)
    if isinstance(model_paths, tuple):
        model_path = model_paths[0]
        adapter_path = model_paths[1]
    else:
        model_path = model_paths
        adapter_path = None

    if model_type in [ModelTypes.SD3, ModelTypes.FLUX]:
        dtype = torch.bfloat16
    else:
        dtype = torch.float16

    # load pipeline
    pipe = model_type_to_class(model_type).from_pretrained(model_path, torch_dtype=dtype)

    # load scheduler
    if model_type in [ModelTypes.SD3, ModelTypes.FLUX]:
        scheduler_type = SchedulerTypes.Euler

    if scheduler_type == SchedulerTypes.DDIM:
        pipe.scheduler = MyDDIMScheduler.from_config(pipe.scheduler.config)
    elif scheduler_type == SchedulerTypes.DDPM:
        pipe.scheduler = MyDDPMScheduler.from_config(pipe.scheduler.config)
    elif scheduler_type == SchedulerTypes.Euler:
        pipe.scheduler = MyFlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    else:
        raise NotImplementedError(f"Unknown scheduler type {scheduler_type}")

    # load lora weights
    if adapter_path is not None:
        pipe.load_lora_weights(adapter_path)
        pipe.fuse_lora()

    # close safety checker
    pipe.safety_checker = None
    pipe.requires_safety_checker = False

    return pipe


def model_type_to_path(model_type):
    if model_type == ModelTypes.SD14:
        return 'CompVis/stable-diffusion-v1-4'
    elif model_type == ModelTypes.SD15:
        return 'stable-diffusion-v1-5/stable-diffusion-v1-5'
    elif model_type == ModelTypes.SD21:
        return 'Manojb/stable-diffusion-2-1-base'
    elif model_type == ModelTypes.SDXL:
        return 'stabilityai/stable-diffusion-xl-base-1.0'
    elif model_type == ModelTypes.LCM_SD15:
        return 'Lykon/dreamshaper-7', 'latent-consistency/lcm-lora-sdv1-5'
    elif model_type == ModelTypes.LCM_SDXL:
        return ('stabilityai/stable-diffusion-xl-base-1.0',
                'latent-consistency/lcm-lora-sdxl')
    elif model_type == ModelTypes.SD3:
        return 'stabilityai/stable-diffusion-3.5-medium'
    elif model_type == ModelTypes.FLUX:
        return 'black-forest-labs/FLUX.1-dev'
    elif model_type == ModelTypes.SDXL_Turbo:
        return 'stabilityai/sdxl-turbo'
    else:
        raise NotImplementedError


from pipelines import MyStableDiffusionXLPipeline, MyStableDiffusionPipeline, MyFluxPipeline

def model_type_to_class(model_type):
    if model_type == ModelTypes.SD14:
        return MyStableDiffusionPipeline
    elif model_type == ModelTypes.SD15:
        return StableDiffusionPipeline
    elif model_type == ModelTypes.SD21:
        return StableDiffusionPipeline
    elif model_type == ModelTypes.SDXL:
        return MyStableDiffusionXLPipeline
    elif model_type == ModelTypes.LCM_SD15:
        return MyStableDiffusionPipeline
    elif model_type == ModelTypes.LCM_SDXL:
        return MyStableDiffusionXLPipeline
    elif model_type == ModelTypes.SD3:
        return StableDiffusion3Pipeline
    elif model_type == ModelTypes.FLUX:
        return MyFluxPipeline
    elif model_type == ModelTypes.SDXL_Turbo:
        return MyStableDiffusionXLPipeline
    else:
        raise NotImplementedError


def model_type_to_imgsize(model_type):
    if model_type == ModelTypes.SD14:
        return 512
    elif model_type == ModelTypes.SD15:
        return 512
    elif model_type == ModelTypes.SD21:
        return 768
    elif model_type == ModelTypes.SDXL:
        return 1024
    elif model_type == ModelTypes.LCM_SD15:
        return 512
    elif model_type == ModelTypes.LCM_SDXL:
        return 1024
    elif model_type == ModelTypes.SD3:
        return 1024
    elif model_type == ModelTypes.FLUX:
        return 1024
    elif model_type == ModelTypes.SDXL_Turbo:
        return 1024
    else:
        raise NotImplementedError


def get_model_items(pipe):
    if isinstance(pipe, StableDiffusionPipeline):
        vae = pipe.vae
        model = pipe.unet
        scheduler = pipe.scheduler
    elif isinstance(pipe, StableDiffusionXLPipeline):
        vae = pipe.vae
        model = pipe.unet
        scheduler = pipe.scheduler
    elif isinstance(pipe, StableDiffusion3Pipeline) or isinstance(pipe, FluxPipeline):
        vae = pipe.vae
        model = pipe.transformer
        scheduler = pipe.scheduler
    else:
        raise NotImplementedError

    froze_model(vae)
    froze_model(model)

    return vae, model, scheduler


def froze_model(model):
    for param in model.parameters():
        param.requires_grad = False
    model.eval()


@torch.no_grad()
def get_text_embeddings(model_type, pipe, prompt, negative_prompt='', batch_size=1, do_classifier_free_guidance=False):
    device = pipe.device

    if isinstance(prompt, str):
        num_images_per_prompt = batch_size
    elif isinstance(prompt, list):
        num_images_per_prompt = 1
    else:
        raise ValueError(f'Prompt must be a string or list of strings, but got {type(prompt)}.')

    if model_type in [ModelTypes.SD14, ModelTypes.SD15, ModelTypes.SD21, ModelTypes.LCM_SD15]:
        prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
            prompt,
            device=device,
            negative_prompt=negative_prompt,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance
        )
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])
        added_cond_kwargs = {}
        pooled_prompt_embeds = None
        text_ids = None

    elif model_type in [ModelTypes.SDXL, ModelTypes.LCM_SDXL, ModelTypes.SDXL_Turbo]:
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt=prompt,
            device=device,
            negative_prompt=negative_prompt,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )
        # Prepare added time ids & embeddings
        add_text_embeds = pooled_prompt_embeds
        text_encoder_projection_dim = pipe.text_encoder_2.config.projection_dim
        height = pipe.default_sample_size * pipe.vae_scale_factor
        width = pipe.default_sample_size * pipe.vae_scale_factor
        original_size = (height, width)
        target_size = (height, width)
        crops_coords_top_left = (0, 0)
        add_time_ids = pipe.get_add_time_ids(
            original_size,
            crops_coords_top_left,
            target_size,
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )
        negative_add_time_ids = add_time_ids
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
            add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)
        prompt_embeds = prompt_embeds.to(device)
        add_text_embeds = add_text_embeds.to(device)
        add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)
        added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        text_ids = None
    elif model_type == ModelTypes.SD3:
        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            prompt_3=prompt,
            negative_prompt=negative_prompt,
            negative_prompt_2=negative_prompt,
            negative_prompt_3=negative_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
        )
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            pooled_prompt_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
        added_cond_kwargs = {}
        text_ids = None
    elif model_type == ModelTypes.FLUX:
        (
            prompt_embeds,
            pooled_prompt_embeds,
            text_ids,
        ) = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=512,
        )
        if do_classifier_free_guidance:
            raise NotImplementedError
            # (
            #     negative_prompt_embeds,
            #     negative_pooled_prompt_embeds,
            #     negative_text_ids,
            # ) = pipe.encode_prompt(
            #     prompt=negative_prompt,
            #     prompt_2=negative_prompt,
            #     device=device,
            #     num_images_per_prompt=num_images_per_prompt,
            #     max_sequence_length=512,
            # )
        added_cond_kwargs = {}
    else:
        raise NotImplementedError
    return prompt_embeds, pooled_prompt_embeds, added_cond_kwargs, text_ids


@torch.no_grad()
def get_latent(model_type, pipe, img_tensor, device):
    if model_type in [ModelTypes.SDXL, ModelTypes.LCM_SDXL, ModelTypes.SDXL_Turbo]:
        pipe.vae = pipe.vae.float()
    img_tensor = img_tensor.to(pipe.vae.dtype).to(device)
    latents = pipe.vae.encode(img_tensor).latent_dist.sample() * pipe.vae.config.scaling_factor
    if model_type in [ModelTypes.SD3, ModelTypes.FLUX]:
        pipe.vae = pipe.vae.to(torch.bfloat16)
        latents = latents.to(torch.bfloat16)
    else:
        pipe.vae = pipe.vae.half()
        latents = latents.half()
    return latents


@torch.no_grad()
def get_noise_embeddings(latent, num_inference_steps, init_noise_embeds=None):
    noise_embeds = []
    for i in range(num_inference_steps):
        if init_noise_embeds is None:
            noise_embeds.append(torch.nn.Parameter(torch.randn_like(latent, dtype=torch.float32)))
        else:
            noise_embeds.append(torch.nn.Parameter(init_noise_embeds[i]).float())
    return noise_embeds

from diffusers.pipelines.flux.pipeline_flux import retrieve_timesteps, calculate_shift

@torch.no_grad()
def set_flux_timesteps(scheduler, num_inference_steps, image_seq_len=1, device="cuda:0", sigmas=None):
    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", 256),
        scheduler.config.get("max_image_seq_len", 4096),
        scheduler.config.get("base_shift", 0.5),
        scheduler.config.get("max_shift", 1.15),
    )
    timesteps, num_inference_steps = retrieve_timesteps(
        scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    return timesteps, num_inference_steps


def one_step_inference(
        model, scheduler, latents, prompt_embeds, timestep, added_cond_kwargs, guidance_scale=0.,
        pooled_prompt_embeds=None, text_ids=None, latent_image_ids=None,
):
    device = model.device
    do_classifier_free_guidance = guidance_scale > 0
    t = timestep

    if not isinstance(model, FluxTransformer2DModel):
        # expand the latents if we are doing classifier free guidance
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
    else:
        latent_model_input = latents

    if not isinstance(model, SD3Transformer2DModel) and not isinstance(model, FluxTransformer2DModel):
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

    if isinstance(model, SD3Transformer2DModel):
        t = t.expand(latent_model_input.shape[0])
        noise_pred = model(
            hidden_states=latent_model_input,
            timestep=t.to(device),
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            return_dict=False,
        )[0]

    elif isinstance(model, FluxTransformer2DModel):
        do_true_cfg = guidance_scale > 1
        if do_true_cfg:
            raise NotImplementedError

        # handle guidance
        if model.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        else:
            guidance = None

        t = t.expand(latents.shape[0]).to(latents.dtype)
        noise_pred = model(
            hidden_states=latents,  # [1, 16, 128, 128] 应该为 [1, 4096, 64]
            timestep=t / 1000,  # [1]
            guidance=guidance,  # [1]
            pooled_projections=pooled_prompt_embeds,  # [1, 768]
            encoder_hidden_states=prompt_embeds,  # [1, 512, 4096]
            txt_ids=text_ids,  # [512, 3]
            img_ids=latent_image_ids,  # 应该为 [4096, 3] 然而实际为 None
            # joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0]

    else:
        noise_pred = model(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs
        ).sample

    if isinstance(model, FluxTransformer2DModel):
        pass
    else:
        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    return noise_pred


def is_image_file(filename):
    return filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))


def validate_image_directory(img_path):
    if not os.path.isdir(img_path):
        raise ValueError(f"Expected a directory at '{img_path}', but it is not a directory.")

    image_files = [f for f in os.listdir(img_path) if is_image_file(f)]
    if not image_files:
        raise ValueError(
            f"No image files found in directory '{img_path}'. Supported formats: PNG, JPG, JPEG, BMP, TIFF."
        )


def load_images_from_directory(img_folder_path, img_size):
    image_files = [f for f in os.listdir(img_folder_path) if is_image_file(f)]
    if not image_files:
        raise ValueError(f"No valid image files found in '{img_folder_path}'.")

    file_names = []
    images = []
    for filename in sorted(image_files):
        full_path = os.path.join(img_folder_path, filename)
        img = load_image(full_path).resize((img_size, img_size))
        images.append(img)
        file_names.append(filename.split('.')[0])

    return images, file_names


def pils_to_tensors(input_imgs: Union[list, Image]) -> torch.Tensor:
    if isinstance(input_imgs, Image):
        img_tensors = (T.ToTensor()(input_imgs) * 2 - 1).unsqueeze(0)
    elif isinstance(input_imgs, list):
        img_tensors = []
        for img in input_imgs:
            img_tensors.append(T.ToTensor()(img) * 2 - 1)
        img_tensors = torch.stack(img_tensors, dim=0)
    else:
        raise ValueError(f"Expected a list or torch.Tensor, but got {type(input_imgs)}")
    return img_tensors


def compute_noise_from_samples(
        original_samples: torch.Tensor,
        noisy_samples: torch.Tensor,
        timesteps: torch.IntTensor,
        alphas_cumprod: torch.Tensor,
) -> torch.Tensor:
    # Ensure device and dtype consistency
    alphas_cumprod = alphas_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)
    timesteps = timesteps.to(original_samples.device)

    sqrt_alpha_prod = alphas_cumprod[timesteps].sqrt().flatten()
    while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
        sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

    sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]).sqrt().flatten()
    while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

    return (noisy_samples - sqrt_alpha_prod * original_samples) / sqrt_one_minus_alpha_prod
