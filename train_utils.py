from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
import lightning as L


def rf_alpha_sigma(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # rectified flow style alpha=1-t, sigma=t in [0,1]
    return (1.0 - t), t

def sample_logit_normal_t(batch: int, m: float, s: float, device) -> torch.Tensor:
    # t = sigmoid(N(m,s)) in (0,1)
    z = torch.randn(batch, device=device) * s + m
    return torch.sigmoid(z).clamp(1e-5, 1 - 1e-5)

def sample_discrete_t(batch: int, values: List[float], probs: List[float], device) -> torch.Tensor:
    p = torch.tensor(probs, device=device, dtype=torch.float)
    idx = torch.multinomial(p, num_samples=batch, replacement=True)
    v = torch.tensor(values, device=device, dtype=torch.float)[idx]
    return v



def linear_beta_schedule(timesteps: int, start=1e-4, end=0.02):
    return torch.linspace(start, end, timesteps)

@dataclass
class DiffusionParams:
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor


def make_diffusion_params(T: int):
    betas = linear_beta_schedule(T)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return DiffusionParams(betas=betas, alphas=alphas, alphas_cumprod=alphas_cumprod)


def q_sample(x0: torch.Tensor, t: torch.Tensor, params: DiffusionParams, noise=None):
    """
    Add noise to x0 at timesteps t.
    x_t = sqrt(alpha_cumprod[t]) * x0 + sqrt(1 - alpha_cumprod[t]) * noise
    """
    if noise is None:
        noise = torch.randn_like(x0)
    sqrt_acp = params.alphas_cumprod[t].sqrt().view(-1, 1, 1, 1)
    sqrt_1macp = (1 - params.alphas_cumprod[t]).sqrt().view(-1, 1, 1, 1)
    return sqrt_acp * x0 + sqrt_1macp * noise, noise


class EMA:
    def __init__(self, model: nn.Module, decay: float=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)


    def copy_to(self, model: nn.Module):
        model.load_state_dict({k: self.shadow[k].clone() for k in self.shadow})



class LADDDistillationModule(L.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.automatic_optimization = False  # easier for GAN training
        self.save_hyperparameters()

        self.student: nn.Module = ...
        self.teacher: nn.Module = ...

        self.teacher.eval()
        self.teacher.requires_grad_(False)
        
        # Discriminator Heads
        self.disc_heads = nn.ModuleList([
            []
        ])
        
        self.vae = None
        if self.vae is not None:
            self.vae.eval()

    def configure_optimizers(self):
        opt_g = torch.optim.AdamW(self.student.parameters(), lr=self.config["student_learning_rate"])
        opt_d = torch.optim.AdamW(self.disc_heads.parameters(), lr=self.config["disc_learning_rate"])
        return [opt_g, opt_d]

    def sample_timesteps(self, batch_size, device):
        # i think this should be different for LADD teacher
        return torch.rand((batch_size,), device=device)

    def sample_discriminator_timesteps(self, batch_size, device):
        # LADD uses Logit-Normal distribution for renoising
        # Norm(0, I) passed through sigmoid is decent approximation for uniform preference
        # but paper suggests tuning mean/std to focus on specific frequencies

        # TODO: schedule loc, scale!
        loc, scale = 0.0, 1.0
        norm_samples = torch.randn(batch_size, device=device) * scale + loc
        sigmoid_samples = torch.sigmoid(norm_samples)
        return sigmoid_samples

    def add_noise(self, x_start, t, noise=None):
        """
        Handles noise addition. 
        If flow matching: x_t = (1-t)x_0 + t*x_1 (where x_1 is noise).
        If DDPM: standard sqrt(alpha_bar) logic.
        """

        if noise is None:
            noise = torch.randn_like(x_start)
            
        if self.config["prediction_type"] == "flow_matching":
            # x_t = t * noise + (1 - t) * data
            t_expand = t.view(-1, 1, 1, 1)
            return (1 - t_expand) * x_start + t_expand * noise, noise
            
        else:
            t_expand = t.view(-1, 1, 1, 1)
            alpha = 1 - t_expand # TODO: fix according EDM or other model
            return x_start * torch.sqrt(alpha) + noise * torch.sqrt(1 - alpha), noise

    def forward_teacher_discriminator(self, latents, t_renoise, condition):
        """
        Passes latents through Teacher, extracts features, runs Disc heads.
        """
        with torch.no_grad():
            _, features = self.teacher(latents, t_renoise, condition, return_features=True)

        selected_features = features[-len(self.disc_heads):]

        assert len(selected_features) == len(self.disc_heads), "Number of features must be equal to number of heads"

        logits = []
        for feat, head in zip(selected_features, self.disc_heads):
            logits.append(head(feat))
            
        return torch.cat(logits, dim=1) # [B, Num_Heads]

    def training_step(self, batch, batch_idx):
        opt_g, opt_d = self.optimizers()
        
        # In LADD, real_latents are data generated by the teacher offline
        clean_latents = batch["latents"]
        condition = batch["condition"]
    
        batch_size = clean_latents.shape[0]

        t_student = torch.rand((batch_size,), device=self.device)
        noise_student = torch.randn_like(clean_latents)

        z_t_student, _ = self.add_noise(clean_latents, t_student, noise_student)

        fake_latents = self.student(z_t_student, t_student, condition)

        # Sample "Discriminator Timesteps" (Renoise level)
        t_renoise = self.sample_discriminator_timesteps(batch_size, self.device)
        
        # renoise both real and fake
        eps_real = torch.randn_like(clean_latents)
        eps_fake = torch.randn_like(fake_latents)
        
        real_renoised, _ = self.add_noise(clean_latents, t_renoise, eps_real)
        fake_renoised, _ = self.add_noise(fake_latents, t_renoise, eps_fake)
        
        ##### Discriminator Optimization

        # Enable grads for disc heads
        self.toggle_optimizer(opt_d)
        
        real_logits = self.forward_teacher_discriminator(real_renoised, t_renoise, condition)
        fake_logits = self.forward_teacher_discriminator(fake_renoised.detach(), t_renoise, condition)
        
        # Hinge Loss
        loss_d_real = F.softplus(-real_logits).mean()
        loss_d_fake = F.softplus(fake_logits).mean()
        loss_d = loss_d_real + loss_d_fake
        
        self.manual_backward(loss_d)
        opt_d.step()
        opt_d.zero_grad()
        
        self.log("train/loss_d", loss_d, on_step=True, on_epoch=True, sync_dist=True)
        self.untoggle_optimizer(opt_d)
        
        ##### Student Optimization 
        
        self.toggle_optimizer(opt_g)
        
        # re-compute fake logits with grad flow
        fake_logits_g = self.forward_teacher_discriminator(fake_renoised, t_renoise, condition)

        loss_adv = F.softplus(-fake_logits_g).mean()

        loss_distill = F.mse_loss(fake_latents, clean_latents)
        
        loss_g = (loss_adv * self.config.get("adv_loss_weight", 1.0)) + \
                 (loss_distill * self.config.get("distill_loss_weight", 1.0))

        self.manual_backward(loss_g)
        opt_g.step()
        opt_g.zero_grad()
        
        self.log("train/loss_g", loss_g, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/loss_adv", loss_adv, on_step=True, sync_dist=True)
        self.log("train/loss_distill", loss_distill, on_step=True, sync_dist=True)
        
        self.untoggle_optimizer(opt_g)