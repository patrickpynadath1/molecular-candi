"""Module for modeling discrete diffusion
  (absorbing state or uniform) and AR
  (a special case of absorbing state).
"""
import itertools
from linecache import cache
import math
import typing
from dataclasses import dataclass

import hydra.utils
import lightning as L
import numpy as np
import omegaconf
import torch
import torch.nn.functional as F
import torchmetrics
import transformers
from torch import Tensor
from tqdm.auto import tqdm
from torch.distributions import Normal
import classifier
import dataloader
import models
import noise_schedule
import pdb
LOG2 = math.log(2)

class LogLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-3  # To be consistent with SEDD: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/noise_lib.py#L56

    def forward(self, t):
        t = (1 - self.eps) * t
        alpha_t = 1 - t
        dalpha_t = -(1 - self.eps)
        return dalpha_t, alpha_t
    

def _sample_categorical(categorical_probs):
    gumbel_norm = (1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log()).to(
        categorical_probs.dtype
    )
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


def _unsqueeze(x, reference):
    return x.view(*x.shape, *((1,) * (len(reference.shape) - len(x.shape))))


@dataclass
class Loss:
    loss: torch.FloatTensor
    nlls: torch.FloatTensor
    token_mask: torch.FloatTensor
    recon_loss: typing.Optional[torch.FloatTensor] = None
    diffusion_loss: typing.Optional[torch.FloatTensor] = None


class NLL(torchmetrics.aggregation.MeanMetric):
    pass


class BPD(NLL):
    def compute(self) -> Tensor:
        """Computes the bits per dimension.

        Returns:
          bpd
        """
        return self.mean_value / self.weight / LOG2


class Perplexity(NLL):
    def compute(self) -> Tensor:
        """Computes the Perplexity.

        Returns:
         Perplexity
        """
        return torch.exp(self.mean_value / self.weight)


class ContDiffusion(L.LightningModule):
    def __init__(self, config, tokenizer: transformers.PreTrainedTokenizer):
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size + 1  # for mask token

        self.antithetic_sampling = config.training.antithetic_sampling
        self.importance_sampling = config.training.importance_sampling
        self.change_of_variables = config.training.change_of_variables
        self.noise = LogLinear()

        if self.config.is_vision:
            self.mask_index = getattr(tokenizer, "mask_token_id", -1)
        else:
            if (
                not hasattr(self.tokenizer, "mask_token")
                or tokenizer.mask_token is None
            ):
                self.mask_index = self.vocab_size
                self.vocab_size += 1
            else:
                self.mask_index = tokenizer.mask_token_id

        # Note: creating limiting distribution with
        #  broadcast-able batch and sequence dimensions.
        self.parameterization = config.parameterization
        self.diffusion = config.diffusion
        self.T = config.T
        self.subs_masking = config.subs_masking
        self.time_conditioning = config.time_conditioning

        if self.config.backbone == "dit":
            self.backbone = models.dit_cont.ContDIT(self.config, vocab_size=self.vocab_size, use_mixed_mask=self.config.algo.use_mixed_mask, mixed_coeff=self.config.algo.mixed_coeff)
        elif self.config.backbone == "unet":
            self.backbone = models.unet.UNet(self.config, vocab_size=self.vocab_size)
        elif self.config.backbone == "hf_dit":
            self.backbone = transformers.AutoModelForMaskedLM.from_pretrained(
                config.model.pretrained_model_name_or_path, trust_remote_code=True
            )
        else:
            raise NotImplementedError(
                f"Backbone {self.config.backbone} not implemented."
            )

        self.lr = self.config.optim.lr
        self.sampling_eps = config.training.sampling_eps

        self.softplus = torch.nn.Softplus()
        self.neg_infinity = -1_000_000.0

        if config.training.ema > 0:
            self.ema = models.ema.ExponentialMovingAverage(
                itertools.chain(self.backbone.parameters(), self.noise.parameters()),
                decay=config.training.ema,
            )
        else:
            self.ema = None

        # metrics are automatically reset at end of epoch
        metrics = torchmetrics.MetricCollection(
            {
                "nll": NLL(),
                "bpd": BPD(),
                "ppl": Perplexity(),
            }
        )
        metrics.set_dtype(torch.float64)
        self.train_metrics = metrics.clone(prefix="train/")
        self.valid_metrics = metrics.clone(prefix="val/")
        self.test_metrics = metrics.clone(prefix="test/")

        self.fast_forward_epochs = None
        self.fast_forward_batches = None
        self._validate_configuration()

    
        ####################### CANDI OPTIONS HERE 
        # building error tables
        self.scaling_factor = config.algo.scaling_factor
        self.t_min = config.algo.t_min
        self.t_max = config.algo.t_max
        self.use_actual_elbo = config.algo.use_actual_elbo
        self.use_cfg = config.algo.use_cfg

        self.inference_start_t = config.algo.inference_start_t
        self.inference_end_t = config.algo.inference_end_t
        self.confidence_threshold = config.algo.confidence_threshold

        self.clean_reveal_ratio = config.algo.clean_reveal_ratio
        self.pure_continuous = config.algo.pure_continuous
        self.use_embedding_cache = config.algo.use_embedding_cache
        self.guidance_weight = config.algo.guidance_weight
        # self.continuous_noise, self.discrete_noise = build_sigma_error_table(
        #     vocab_size, 
        #     sigma_range=(.01, 2), 
        #     num=1000, 
        #     # device=self.device, 
        #     scaling_factor=self.scaling_factor
        # )

        self.continuous_noise =torch.linspace(.2, 4.0, 1000)
        self.discrete_noise = expected_rank(d=self.vocab_size-1, a=torch.tensor(1).to(self.device), sigma=self.continuous_noise)

        self.use_percentile_scheduling = config.algo.use_percentile_scheduling

        self.continuous_noise = torch.tensor(self.continuous_noise)
        self.discrete_noise = torch.tensor(self.discrete_noise)
        self.weighted_loss = config.algo.weighted_loss

        # can either be soft (expectation) or hard (sampled from prob dist) 
        self.grad_calc=config.algo.grad_calc
        self.discretize_start_time = config.algo.discretize_start_time

        self.step_size = config.algo.step_size
        self.top_k = config.algo.top_k
        self.only_corrupt_rate = config.algo.only_corrupt_rate

        self.min_percentile = config.algo.min_percentile
        self.max_percentile = config.algo.max_percentile

        self.sigma_min = config.algo.sigma_min
        self.sigma_max = config.algo.sigma_max
        self.temp = config.algo.temp
        
    def get_continuous_from_discrete_noise(self, discrete_noise):
        target_percentile = discrete_noise * (self.max_percentile - self.min_percentile) + self.min_percentile
        return sigma_from_time_vectorized(target_percentile, self.continuous_noise, self.discrete_noise)
    
    def _process_model_output(self, xt, model_output, reveal_mask): 
        # pdb.set_trace()
        # if it is batch x seq, it must already be tokens
        if xt.ndim == 2: 
            xt_tokens = xt
        else: 
            xt_tokens = xt.argmax(dim=-1)
        model_output = model_output / self.temp
        model_output = model_output - torch.logsumexp(
            model_output, dim=-1, keepdim=True
        )
        reveal_mask = reveal_mask.bool()

        model_output[reveal_mask] = self.neg_infinity
        model_output[reveal_mask, xt_tokens[reveal_mask]] = 0
        return model_output


    def _validate_configuration(self):
        assert not (self.change_of_variables and self.importance_sampling)
        if self.diffusion != "absorbing_state":
            assert self.parameterization not in {"ar", "subs"}
        if self.T > 0:
            assert self.parameterization in {"d3pm", "subs"}
        if self.subs_masking:
            assert self.parameterization == "d3pm"

    def on_load_checkpoint(self, checkpoint):
        if self.ema:
            self.ema.load_state_dict(checkpoint["ema"])
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py#L41
        self.fast_forward_epochs = checkpoint["loops"]["fit_loop"]["epoch_progress"][
            "current"
        ]["completed"]
        self.fast_forward_batches = checkpoint["loops"]["fit_loop"][
            "epoch_loop.batch_progress"
        ]["current"]["completed"]

    def on_save_checkpoint(self, checkpoint):
        # Do not save this buffer
        checkpoint["state_dict"].pop("limiting_distribution", None)
        if self.ema:
            checkpoint["ema"] = self.ema.state_dict()
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/tasks/seq.py
        # ['epoch_loop.batch_progress']['total']['completed'] is
        #  1 iteration behind, so we're using the optimizer's
        #  progress.
        checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["total"][
            "completed"
        ] = (
            checkpoint["loops"]["fit_loop"][
                "epoch_loop.automatic_optimization.optim_progress"
            ]["optimizer"]["step"]["total"]["completed"]
            * self.trainer.accumulate_grad_batches
        )
        checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"][
            "completed"
        ] = (
            checkpoint["loops"]["fit_loop"][
                "epoch_loop.automatic_optimization.optim_progress"
            ]["optimizer"]["step"]["current"]["completed"]
            * self.trainer.accumulate_grad_batches
        )
        # _batches_that_stepped tracks the number of global
        # steps, not the number of local steps, so we don't
        # multiply with self.trainer.accumulate_grad_batches
        # here.
        checkpoint["loops"]["fit_loop"]["epoch_loop.state_dict"][
            "_batches_that_stepped"
        ] = checkpoint["loops"]["fit_loop"][
            "epoch_loop.automatic_optimization.optim_progress"
        ][
            "optimizer"
        ][
            "step"
        ][
            "total"
        ][
            "completed"
        ]
        if "sampler" not in checkpoint.keys():
            checkpoint["sampler"] = {}
        if hasattr(self.trainer.train_dataloader.sampler, "state_dict"):
            sampler_state_dict = self.trainer.train_dataloader.sampler.state_dict()
            checkpoint["sampler"]["random_state"] = sampler_state_dict.get(
                "random_state", None
            )
        else:
            checkpoint["sampler"]["random_state"] = None

    def on_train_start(self):
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)
        # Adapted from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py
        distributed = (
            self.trainer._accelerator_connector.use_distributed_sampler
            and self.trainer._accelerator_connector.is_distributed
        )
        if distributed:
            sampler_cls = dataloader.FaultTolerantDistributedSampler
        else:
            sampler_cls = dataloader.RandomFaultTolerantSampler
        updated_dls = []
        for dl in self.trainer.fit_loop._combined_loader.flattened:
            if hasattr(dl.sampler, "shuffle"):
                dl_sampler = sampler_cls(dl.dataset, shuffle=dl.sampler.shuffle)
            else:
                dl_sampler = sampler_cls(dl.dataset)
            if (
                distributed
                and self.fast_forward_epochs is not None
                and self.fast_forward_batches is not None
            ):
                dl_sampler.load_state_dict(
                    {
                        "epoch": self.fast_forward_epochs,
                        "counter": (
                            self.fast_forward_batches * self.config.loader.batch_size
                        ),
                    }
                )
            updated_dls.append(
                torch.utils.data.DataLoader(
                    dl.dataset,
                    batch_size=self.config.loader.batch_size,
                    num_workers=self.config.loader.num_workers,
                    pin_memory=self.config.loader.pin_memory,
                    sampler=dl_sampler,
                    shuffle=False,
                    persistent_workers=self.config.loader.persistent_workers,
                )
            )
        self.trainer.fit_loop._combined_loader.flattened = updated_dls

    def configure_optimizers(self):
        # TODO(yair): Lightning currently giving this warning when using `fp16`:
        #  "Detected call of `lr_scheduler.step()` before `optimizer.step()`. "
        #  Not clear if this is a problem or not.
        #  See: https://github.com/Lightning-AI/pytorch-lightning/issues/5558
        optimizer = torch.optim.AdamW(
            itertools.chain(self.backbone.parameters(), self.noise.parameters()),
            lr=self.config.optim.lr,
            betas=(self.config.optim.beta1, self.config.optim.beta2),
            eps=self.config.optim.eps,
            weight_decay=self.config.optim.weight_decay,
        )

        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer
        )
        scheduler_dict = {
            "scheduler": scheduler,
            "interval": "step",
            "monitor": "val/loss",
            "name": "trainer/lr",
        }
        return [optimizer], [scheduler_dict]

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema:
            self.ema.update(
                itertools.chain(self.backbone.parameters(), self.noise.parameters())
            )

    def _subs_parameterization(self, logits, xt):
        # "Zero Masking Prob":
        # log prob at the mask index = - infinity
        logits[..., self.mask_index] += self.neg_infinity

        # "Copy over":
        # Apply updates directly in the logits matrix.
        # For the logits of the unmasked tokens, set all values
        # to -infinity except for the indices corresponding to
        # the unmasked tokens.
        unmasked_indices = xt != self.mask_index
        logits[unmasked_indices] = self.neg_infinity
        logits[unmasked_indices, xt[unmasked_indices]] = 0

        # Normalize the logits such that x.exp() is
        # a probability distribution over vocab_size.
        return logits.log_softmax(dim=-1)
    
    def _cont_diff_subs_parameterization(self, logits, xt, reveal_mask):
        if self.is_sampling and self.use_embedding_cache: 
          xt_tokens = xt 
        else: 
          xt_tokens = xt.argmax(dim=-1)
        model_output = model_output / self.temp 
        model_output = model_output - torch.logsumexp(model_output, dim=-1, keepdim=True)
        reveal_mask = reveal_mask.bool()
        model_output[reveal_mask] = self.neg_infinity
        model_output[reveal_mask, xt_tokens[reveal_mask]] = 0
        return model_output
    

    def discrete_noising(self, x, alpha_t):
        """Computes the noisy sample xt.

        Args:
          x: int torch.Tensor with shape (batch_size,
              diffusion_model_input_length), input.
          move_chance: float torch.Tensor with shape
            (batch_size, 1).
        """
        move_indices = torch.rand(*x.shape, device=x.device) < 1 - alpha_t
        uniform_tensor = torch.randint(0, self.vocab_size, x.shape, device=x.device)
        xt = torch.where(move_indices, uniform_tensor, x)
        # if self.ignore_bos:
        #     xt[:, 0] = x[:, 0]
        return xt

    def _process_sigma(self, sigma):
        if sigma is None:
            assert self.parameterization == "ar"
            return sigma
        if sigma.ndim > 1:
            sigma = sigma.squeeze(-1)
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        assert sigma.ndim == 1, sigma.shape
        return sigma

    def _process_model_output(self, xt, model_output, reveal_mask): 
        # pdb.set_trace()
        if xt.ndim == 2: 
            xt_tokens = xt
        else: 
            xt_tokens = xt.argmax(dim=-1)
        model_output = model_output / self.temp
        model_output = model_output - torch.logsumexp(
            model_output, dim=-1, keepdim=True
        )
        reveal_mask = reveal_mask.bool()

        model_output[reveal_mask] = self.neg_infinity
        model_output[reveal_mask, xt_tokens[reveal_mask]] = 0
        return model_output
    

    def forward(self, **kwargs): 
        with torch.cuda.amp.autocast(dtype=torch.float32):
            model_output = self.backbone(**kwargs)
        return self._process_model_output(model_output=model_output, xt=kwargs['xt'], reveal_mask=kwargs['reveal_mask'])

    # TODO:
    def _compute_posterior(self, x, xt, alpha_s, alpha_t):
        """Computes the posterior / approximate posterior.

        Args:
          x: Either clean input `x0` (one-hot),
            or model's predicted `x_theta` of shape (B, L, V).
          xt: The noisy latent (as indices) of shape (B, L).
          alpha_s: Noise level at s of shape (B, [L | 1], 1).
          alpha_t: Noise level at t of shape (B, [L | 1], 1).

        Returns:
          Posterior / approximate posterior of shape (B, L, V).
        """
        raise NotImplementedError(f"Implement for Hybrid")

    def _sample_t(self, n):
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
        t = (1 - self.sampling_eps) * _eps_t + self.sampling_eps
        if self.importance_sampling:
            return self.noise.importance_sampling_transformation(t)
        return t

    # gets noisy sample xt
    def q_xt(self, x, alpha_t):

        disc_xt = self.discrete_noising(x, alpha_t)
        reveal_mask = (disc_xt == x).float()

        discrete_noise = (1 - alpha_t).squeeze()
        continuous_noise = self.get_continuous_from_discrete_noise(discrete_noise).to(x.device)

        # accounting for the mask token
        onehot = F.one_hot(x, num_classes=self.vocab_size-1).float()
        xt_cont = onehot + continuous_noise[:, None, None].to(x.device) * torch.randn_like(onehot, device=x.device)

        if self.pure_continuous: 
            xt = xt_cont
            reveal_mask = torch.zeros_like(reveal_mask)

            return {
                'xt': xt, 
                'reveal_mask': reveal_mask, 
                'discrete_noise': discrete_noise, 
                'continuous_noise': continuous_noise
            }
        else: 
            xt = onehot * reveal_mask.unsqueeze(-1) + (1 - reveal_mask).unsqueeze(-1) * xt_cont
            return {
                'xt': xt, 
                'reveal_mask': reveal_mask, 
                'discrete_noise': discrete_noise, 
                'continuous_noise': continuous_noise
            }
        

    def nll(self, x0, output_tokens, current_accumulation_step=None, train_mode=False, cond=None):
        del output_tokens
        t = self._sample_t(x0.shape[0])
        assert t.shape[0] == x0.shape[0]
        dalpha_t, alpha_t = self.noise(t)
        alpha_t = alpha_t.unsqueeze(-1)
        assert alpha_t.ndim == 2

        noisy_output = self.q_xt(x0, alpha_t)
        log_x_theta = self.forward(**noisy_output, cond=cond)
        return self.nll_per_token(
            log_x_theta=log_x_theta,
            alpha_t=alpha_t,
            dalpha_t=dalpha_t,
            x0_tokens=x0,
            low_var=train_mode,
            **noisy_output,
        )

    def nll_per_token(self, 
                     log_x_theta, 
                     x0_tokens,
                     alpha_t, 
                     dalpha_t, 
                     reveal_mask,
                     **kwargs): 
        

        log_p_theta = torch.gather(
            input=log_x_theta, dim=-1, index=x0_tokens[:, :, None]
        ).squeeze(-1)
        sigmas = self.get_continuous_from_discrete_noise(1 - alpha_t).squeeze()

        if self.pure_continuous:
            nll = -1 * log_p_theta
        else: 
            nll =log_p_theta * dalpha_t / (1 - alpha_t)
        return nll

    def _maybe_sub_sample(self, x0, attention_mask):
        seqlen = x0.shape[1]
        if seqlen > self.config.model.length:
            assert seqlen == 2 * self.config.model.length
            # cropping is necessary for the text8-crop dataset;
            # try the same starting point for now
            start = np.random.choice(self.config.model.length)
            end = start + self.config.model.length
            input_tokens = x0[:, start:end]
            output_tokens = x0[:, start + 1 : end + 1]
            new_attention_mask = attention_mask[:, start:end]

            # Helps with validation PPL, since the val
            # examples will all start and end with BOS/EOS
            input_tokens[:, 0] = self.tokenizer.bos_token_id
            output_tokens[:, -1] = self.tokenizer.eos_token_id
        elif self.parameterization == "ar":
            input_tokens = x0[:, :-1]
            output_tokens = x0[:, 1:]
            new_attention_mask = attention_mask[:, 1:]
        else:
            input_tokens = x0
            output_tokens = None
            new_attention_mask = attention_mask
        return input_tokens, output_tokens, new_attention_mask

    # TODO:
    def _loss(self, x0, attention_mask, cond=None):
        (input_tokens, output_tokens, attention_mask) = self._maybe_sub_sample(
            x0, attention_mask
        )
        if (
            cond is not None
            and self.training
            and self.config.training.guidance is not None
            and self.config.training.guidance.cond_dropout > 0
        ):
            # Randomly mask out conditioning for classifier-free
            # guidance training.
            p = torch.bernoulli(
                torch.ones_like(cond) * self.config.training.guidance.cond_dropout
            ).to(torch.bool)
            # Use num_classes index as conditioning mask_token_id
            cond[p] = self.config.data.num_classes
        
        loss = self.nll(x0=input_tokens, output_tokens=output_tokens, cond=cond, train_mode=self.training)

        nlls = loss * attention_mask
        count = attention_mask.sum()

        if self.config.training.compute_loss_on_pad_tokens and self.training:
            token_nll = loss.mean()
        else:
            batch_nll = nlls.sum()
            token_nll = batch_nll / count

        return Loss(loss=token_nll, nlls=nlls, token_mask=attention_mask)

    def _compute_loss(self, batch, prefix):
        if "attention_mask" in batch:
            attention_mask = batch["attention_mask"]
        else:
            attention_mask = None
        cond = None
        if self.config.training.guidance is not None or (  # Training for / using CFG
            hasattr(self.config, "guidance")
            and self.config.guidance is not None
            and self.config.guidance.method == "cfg"
        ):
            if self.config.data.label_col in batch:
                cond = batch[self.config.data.label_col]
            elif f"{self.config.data.label_col}_threshold" in batch:
                cond = batch[f"{self.config.data.label_col}_threshold"]
            else:
                raise RuntimeError(
                    f"Conditioning {self.config.data.label_col}" f" not found in batch."
                )
        losses = self._loss(batch["input_ids"], attention_mask, cond=cond)

        if prefix == "train":
            self.train_metrics.update(losses.nlls, losses.token_mask)
            metrics = self.train_metrics
        elif prefix == "val":
            self.valid_metrics.update(losses.nlls, losses.token_mask)
            metrics = self.valid_metrics
        elif prefix == "test":
            self.test_metrics.update(losses.nlls, losses.token_mask)
            metrics = self.test_metrics
        else:
            raise ValueError(f"Invalid prefix: {prefix}")

        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True)
        return losses

    def training_step(self, batch, batch_idx):
        losses = self._compute_loss(batch, prefix="train")
        self.log(
            name="trainer/loss",
            value=losses.loss.item(),
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            prog_bar=True,
        )
        if losses.recon_loss is not None:
            self.log(
                name="trainer/recon_loss",
                value=losses.recon_loss.item(),
                on_step=True,
                on_epoch=False,
                sync_dist=True,
                prog_bar=False,
            )
            self.log(
                name="trainer/diffusion_loss",
                value=losses.diffusion_loss.item(),
                on_step=True,
                on_epoch=False,
                sync_dist=True,
                prog_bar=False,
            )
        self.log(
            name="lr",
            value=self.trainer.optimizers[0].param_groups[0]["lr"],
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            prog_bar=True,
            logger=False,
        )
        return losses.loss

    def validation_step(self, batch, batch_idx):
        losses = self._compute_loss(batch, prefix="val")
        return losses.loss

    def load_ema_params(self):
        if self.ema:
            self.ema.store(
                itertools.chain(self.backbone.parameters(), self.noise.parameters())
            )
            self.ema.copy_to(
                itertools.chain(self.backbone.parameters(), self.noise.parameters())
            )

    def _restore_non_ema_params(self):
        if self.ema:
            self.ema.restore(
                itertools.chain(self.backbone.parameters(), self.noise.parameters())
            )

    def on_validation_epoch_start(self):
        self.load_ema_params()
        assert self.valid_metrics.nll.mean_value == 0
        assert self.valid_metrics.nll.weight == 0

    def on_validation_epoch_end(self):
        self._restore_non_ema_params()
        if (
            not self.trainer.sanity_checking
            and self.config.eval.generate_samples
            and self.trainer.global_rank == 0
        ):
            self.config.sampling.batch_size = 1
            if self.config.is_vision:
                samples = []
                if self.config.training.guidance is not None:
                    # Generate one image per class (up to 10 images)

                    guidance = {"method": "cfg", "condition": 0, "gamma": 1.0}
                    omegaconf.OmegaConf.update(
                        self.config, key="guidance", value=guidance, force_add=True
                    )
                    for i in range(max(self.config.data.num_classes, 10)):
                        self.config.guidance.condition = i
                        samples.append(self.sample())
                else:
                    # Generate ten images
                    for i in range(10):
                        samples.append(self.sample())
                image_samples = self.tokenizer.batch_decode(
                    torch.concat(samples, dim=0)
                )
                if hasattr(self.trainer.logger, "log_image"):
                    self.trainer.logger.log_image(
                        key=f"samples@global_step{self.global_step}",
                        caption=[str(i) for i in range(len(samples))],
                        images=[s for s in image_samples.float()],
                    )
            else:
                if self.config.training.guidance is not None:
                    guidance = {"method": "cfg", "condition": 0, "gamma": 1.0}
                    omegaconf.OmegaConf.update(
                        self.config, key="guidance", value=guidance, force_add=True
                    )
                    for i in range(self.config.data.num_classes):
                        self.config.guidance.condition = i
                        samples = self.sample()
                        decoded_samples = self.tokenizer.batch_decode(samples)
                        if hasattr(self.trainer.logger, "log_table"):
                            # Log some generated samples
                            self.trainer.logger.log_table(
                                key=f"samples@global_step{self.global_step}_class-{i}",
                                columns=["Generated Samples"],
                                data=[decoded_samples],
                            )
                else:
                    self.config.sampling.batch_size = 2
                    samples = self.sample()
                    decoded_samples = self.tokenizer.batch_decode(samples)
                    if hasattr(self.trainer.logger, "log_table"):
                        # Log some generated samples
                        self.trainer.logger.log_table(
                            key=f"samples@global_step{self.global_step}",
                            columns=["Generated Samples"],
                            data=[[s] for s in decoded_samples],
                        )
    
    def prior_sample(self, *batch_dims): 

        sigma = self.get_continuous_from_discrete_noise(torch.tensor(.999).to(self.device))
        noise = torch.randn(
            *batch_dims, self.vocab_size-1, dtype=torch.float32, device=self.device
        )  * sigma
        return noise

    def sample(self, eps=1e-5):  # Note: differs from self.config.training.sampling_eps
        """Generate samples from (ema) model.

        Supports both AR and diffusion sampling.
        Supports:
          - standard decoding,
          - classifier-free guidance,
          - classifier-based guidance
            - CBG / FUDGE,
            - NOS / PPLM.
        """
        # WARNING: Lightning auto-casting is not working in this method.
        if not self.config.eval.disable_ema:
            self.load_ema_params()
        if getattr(self.config, "guidance", None) is not None:
            if self.config.guidance.method == "cfg":
                cond = (
                    torch.ones(self.config.sampling.batch_size, device=self.device)
                    * self.config.guidance.condition
                ).to(torch.long)
            else:
                cond = None
            if (
                self.parameterization == "ar"
                and self.config.guidance.method in {"fudge", "pplm"}
            ) or self.config.guidance.method in {"cbg", "nos"}:
                classifier_model = classifier.Classifier.load_from_checkpoint(
                    self.config.guidance.classifier_checkpoint_path,
                    tokenizer=self.tokenizer,
                    config=self.config,
                    logger=False,
                ).to(self.device)
                classifier_model.eval()
            else:
                classifier_model = None
        else:
            classifier_model, cond = None, None

        if self.parameterization == "ar":
            samples = self._ar_sample(classifier_model=classifier_model, cond=cond)
        else:  # Diffusion sampling
            samples = self._diffusion_sample(
                classifier_model=classifier_model, cond=cond, eps=eps
            )
        if not self.config.eval.disable_ema:
            self._restore_non_ema_params()
        return samples

    # TODO
    @torch.no_grad()
    def _diffusion_sample(
        self,
        classifier_model: typing.Optional[classifier.Classifier] = None,
        cond: typing.Optional[torch.tensor] = None,
        eps: float = 1e-5,  # Note: differs from self.config.training.sampling_eps
    ):
        

        """Generate samples from the model."""
        # pdb.set_trace()

        num_samples = self.config.sampling.batch_size
        length = self.config.model.length
        num_steps = self.config.sampling.steps

        x = self.prior_sample(num_samples, self.config.model.length)
        self.num_tokens =  self.config.model.length

        clean_mask = torch.zeros((num_samples, self.num_tokens), device=x.device)

        timesteps = torch.linspace(.999, eps, num_steps + 1, device=self.device)
        if self.use_percentile_scheduling:
            continuous_noise = self.get_continuous_from_discrete_noise(timesteps)
        else: 
            continuous_noise = inference_sigmas(num_steps+1, self.sigma_min, self.sigma_max)
        dt = (1 - eps) / (num_steps)

        self.max_sigma = continuous_noise.max().item()
        self.prev_px0 = None

        for i in range(num_steps): 
            t = timesteps[i]
            s = timesteps[i+1]

            sigma_s = continuous_noise[i]
            sigma_t = continuous_noise[i+1]

            if classifier_model is not None: 
                logprob_grad = self._cbg_denoise(
                    conditioning_class=self.config.guidance.condition,
                    classifier_model=classifier_model,
                    xt=x,
                    time_conditioning=t.unsqueeze(-1),
                    use_argmax_onehot=True
                )
            else: 
                logprob_grad = None

            x_cont, p_x0 = self._continuous_step(x, t, sigma_s=sigma_s, sigma_t=sigma_t, clean_mask=clean_mask, time_s=s, logprob_grad=logprob_grad)
            x, clean_mask = self._discrete_step(x_cont, 
                                                p_x0, t, dt, prev_clean_mask=clean_mask)
            
        final_tokens = x.argmax(dim=-1)
        return final_tokens

    def _cbg_denoise(
      self,
      conditioning_class: int,
      classifier_model: classifier.Classifier,
      xt: torch.tensor,
      time_conditioning: torch.tensor,
      use_argmax_onehot: bool=True,
  ) -> typing.Tuple[torch.tensor, torch.tensor, typing.Dict[str, torch.tensor]]:
        
        # the classifier is not trained on soft inputs -- so this step ensures we dont get ood behavioclassifier_weight * r
        if use_argmax_onehot:
            xt_tokens = xt.argmax(dim=-1)
            xt = torch.nn.functional.one_hot(xt_tokens, num_classes=xt.shape[-1]).float().to(xt.device)

        # Classifier model
        with torch.enable_grad():
            xt.requires_grad_(True)
            classifier_log_prob_xt = classifier_model.get_log_probs(
                xt, time_conditioning)
            classifier_log_prob_xt[..., conditioning_class].sum().backward()
            grad_log_prob_xt = xt.grad

        return grad_log_prob_xt

    def _continuous_step(
        self,
        x: torch.Tensor,
        time_t: torch.Tensor,
        time_s: torch.Tensor,
        sigma_s: torch.Tensor,
        sigma_t: torch.Tensor,
        clean_mask: torch.Tensor=None,
        logprob_grad=None,
        classifier_weight=1.0,
    ) -> torch.Tensor:

        dt_cont_vec = torch.ones(x.shape[0], device=x.device) * (sigma_s - sigma_t).item()
        time_t_vec = torch.ones(x.shape[0], device=x.device) * time_t.item()
        sigma_t_vec = torch.ones(x.shape[0], device=x.device) * sigma_t.item()
        if clean_mask is None: 
            clean_mask = torch.zeros(x.shape[:-1], device=x.device)

        cond_denoised = self.forward(xt=x, discrete_noise=time_t_vec, reveal_mask=clean_mask, continuous_noise=sigma_t_vec).double()
        denoised = cond_denoised.exp()
        d = (x - denoised) / (sigma_t_vec[:, None, None] ** 2)

        if logprob_grad is not None:
            weight = self.guidance_weight
            d = d - weight * logprob_grad * d.norm(dim=-1, keepdim=True).clamp(min=1e-5) / logprob_grad.norm(dim=-1, keepdim=True).clamp(min=1e-5)
        x_cont = x - dt_cont_vec[:, None, None]  * d
        return x_cont, denoised

    def _discrete_step(self, x_sigma, p_x0, t, dt, prev_clean_mask, noise_removal_step=False): 
        if noise_removal_step: 
            s = 0.0
        else:
            s = t - dt

        # calculate probability of unmaskign per pos
        unmask = torch.rand(prev_clean_mask.shape, device=prev_clean_mask.device) < (t-s)/t
            
        # sample x0    
        _x = sample_categorical(p_x0)

        # compute new clean mask
        new_clean_mask = (prev_clean_mask.bool() | unmask)
        

        # first, retrieve all tokens 
        old_x_tokens=x_sigma.argmax(dim=-1)

        # where unmask = 1, use sampled new tokens. else, copy over old tokens 
        # correspends to carry over logic from subgs
        sampled_real_tokens = torch.where(unmask, _x, old_x_tokens)

        # turn everything to onehots 
        updated_x = torch.nn.functional.one_hot(sampled_real_tokens, num_classes=x_sigma.shape[-1]).float().to(x_sigma.device)

        # combgine everything in continuous space
        updated_x = updated_x * new_clean_mask.float().unsqueeze(-1) + (1 - new_clean_mask.float()).unsqueeze(-1) * x_sigma

        return updated_x, new_clean_mask.float()



def randomly_keep_mask(mask: torch.Tensor, keep_rate: float) -> torch.Tensor:

    if mask.dtype != torch.float:
        mask = mask.float()

    probs = torch.ones_like(mask, device=mask.device) * keep_rate.unsqueeze(-1)
    bernoulli_sample = torch.bernoulli(probs * mask)

    return bernoulli_sample.float() 

def compute_discrete_errors(K, sigma, scaling_factor,**kwargs):
    normal = Normal(0.0, 1.0)
    s = torch.linspace(-4 * sigma, scaling_factor + 6 * sigma, 1001)
    phi = normal.log_prob((s - scaling_factor) / sigma).exp() / sigma
    cdf_power = normal.cdf(s / sigma).pow(K - 1)
    return 1.0 - torch.trapz(cdf_power * phi, s).item()


def build_sigma_error_table(K, sigma_range=(1e-3, 3.0), num=500, device=None, scaling_factor=1.0, **kwargs):
    sigmas = torch.linspace(*sigma_range, steps=num, device=device)
    errors = torch.tensor([compute_discrete_errors(K, s.item(), scaling_factor) for s in sigmas], device=device)
    return sigmas, errors



def sigma_from_time_vectorized(
    t: torch.Tensor, sigmas: torch.Tensor, errors: torch.Tensor
) -> torch.Tensor:
    """
    Vectorized version of sigma_from_time using linear interpolation.

    Args:
        t: tensor of target Bayes error rates (ε ∈ [0, 1])
        sigmas: 1D tensor of σ values
        errors: 1D tensor of corresponding ε(σ)

    Returns:
        Tensor of interpolated σ values
    """
    t = t.clamp(min=0.0, max=1.0)
    t = t.to(sigmas.device)

    # Normalize ε ∈ [0, 1] to indices in [0, len(errors)-1]
    indices = torch.searchsorted(errors, t, right=True).clamp(1, len(errors) - 1)
    i0 = indices - 1
    i1 = indices

    e0 = errors[i0]
    e1 = errors[i1]
    s0 = sigmas[i0]
    s1 = sigmas[i1]

    interp_t = (t - e0) / (e1 - e0 + 1e-8)
    return s0 + interp_t * (s1 - s0)



def sample_categorical(categorical_probs):
    gumbel_norm = 1e-10 - (torch.rand_like(categorical_probs) + 1e-10).log()
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


def expected_rank(d: int, a: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    Vectorized expected rank of the true coordinate in a one-hot vector
    corrupted by Gaussian noise.

    Args:
        d: dimension (number of coordinates)
        a: amplitude(s) of the true coordinate, scalar or tensor
        sigma: noise standard deviation(s), scalar or tensor

    Returns:
        Expected rank(s), same broadcasted shape as a and sigma
    """
    # ensure tensors
    a = torch.as_tensor(a, dtype=torch.float32)
    sigma = torch.as_tensor(sigma, dtype=torch.float32)

    # standard normal CDF in torch
    Phi = torch.distributions.Normal(0.0, 1.0).cdf

    # compute p = P(other beats true coordinate)
    p = Phi(-a / (sigma * torch.sqrt(torch.tensor(2.0, dtype=torch.float32))))

    return (d - 1) * p / d


def training_sigma(t: torch.Tensor, sigma_min: float, sigma_max: float) -> torch.Tensor:
    """
    Map training time t ∈ [0,1] to sigma via log-linear schedule.

    σ(t) = σ_min * (σ_max / σ_min) ** t

    Args:
        t: tensor of shape [...] with values in [0,1]
        sigma_min: minimum noise level
        sigma_max: maximum noise level

    Returns:
        σ(t) with same shape as t
    """
    t = torch.as_tensor(t, dtype=torch.float32)
    log_ratio = torch.log(torch.tensor(sigma_max / sigma_min, dtype=torch.float32).to(t.device))
    return sigma_min * torch.exp(t * log_ratio)


def inference_sigmas(n_steps: int, sigma_min: float, sigma_max: float) -> torch.Tensor:
    """
    Log-linear schedule of sigmas for inference, decreasing from sigma_max to sigma_min.

    σ_k = σ_max * (σ_min / σ_max) ** (k / (n_steps-1))

    Args:
        n_steps: number of inference steps
        sigma_min: minimum noise level
        sigma_max: maximum noise level

    Returns:
        Tensor of shape [n_steps], from σ_max down to σ_min
    """
    ks = torch.linspace(0, 1, n_steps, dtype=torch.float32)
    return sigma_max * (sigma_min / sigma_max) ** ks


import torch
import numpy as np
from scipy.stats import norm

def compute_dsigma_dt(t, r_max, r_min):
    """
    Compute dσ/dt for the one-hot noise schedule.
    
    Given:
    - r(t) = (1 - t)(r_max - r_min) + r_min
    - σ(t) = 1 / (√2 · Φ⁻¹(r(t)))
    
    Returns dσ/dt where Φ⁻¹ is the inverse standard normal CDF.
    
    Args:
        t: Time vector, shape (n,) or scalar
        r_max: Maximum percentile probability (e.g., 0.99)
        r_min: Minimum percentile probability (e.g., 0.51)
    
    Returns:
        dsigma_dt: Derivative dσ/dt, same shape as t
    """
    # Convert to tensor if needed
    if isinstance(t, (int, float)):
        t = torch.tensor([t], dtype=torch.float32)
    elif not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    
    # Compute r(t) = (1 - t)(r_max - r_min) + r_min
    r_t = (1 - t) * (r_max - r_min) + r_min
    
    # Compute dr/dt = -(r_max - r_min)
    dr_dt = -(r_max - r_min)
    
    # Compute Φ⁻¹(r(t)) - inverse standard normal CDF
    # Using scipy for numerical stability
    phi_inv_r = torch.tensor([norm.ppf(r_val.item()) for r_val in r_t], dtype=torch.float32)
    
    # Compute standard normal PDF at Φ⁻¹(r(t))
    # φ(x) = (1/√(2π)) * exp(-x²/2)
    phi_pdf = torch.exp(-0.5 * phi_inv_r**2) / torch.sqrt(torch.tensor(2 * np.pi))
    
    # Compute dσ/dr using chain rule
    # σ(r) = 1 / (√2 · Φ⁻¹(r))
    # dσ/dr = -1/(√2) · 1/(Φ⁻¹(r))² · d/dr[Φ⁻¹(r)]
    # d/dr[Φ⁻¹(r)] = 1/φ(Φ⁻¹(r))
    sqrt_2 = torch.sqrt(torch.tensor(2.0))
    dsigma_dr = -1 / (sqrt_2 * phi_inv_r**2 * phi_pdf)
    
    # Apply chain rule: dσ/dt = (dσ/dr) * (dr/dt)
    dsigma_dt = dsigma_dr * dr_dt
    
    return dsigma_dt

def compute_sigma(t, r_max, r_min):
    """
    Compute σ(t) for comparison.
    
    Args:
        t: Time vector, shape (n,) or scalar
        r_max: Maximum percentile probability
        r_min: Minimum percentile probability
    
    Returns:
        sigma: Noise level σ(t), same shape as t
    """
    if isinstance(t, (int, float)):
        t = torch.tensor([t], dtype=torch.float32)
    elif not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    
    # Compute r(t)
    r_t = (1 - t) * (r_max - r_min) + r_min
    
    # Compute Φ⁻¹(r(t))
    phi_inv_r = torch.tensor([norm.ppf(r_val.item()) for r_val in r_t], dtype=torch.float32)
    
    # Compute σ(t) = 1 / (√2 · Φ⁻¹(r(t)))
    sqrt_2 = torch.sqrt(torch.tensor(2.0))
    sigma = 1 / (sqrt_2 * phi_inv_r)
    
    return sigma
