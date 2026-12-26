"""Single-process stateful sequential & online GAN trainer for HyperGAN."""
from __future__ import annotations

import contextlib
import math
from typing import Any

import torch

from hypergan.objective_program import (
    _FWAD_STEP_LOCK,
    _bound_scores,
    _generator_backward,
    _generator_tail,
    _grad_l2_norm,
    _sum_tensors,
    batch_diversity_ratio,
    critic_conditioning_kwargs,
    make_scored_critic,
)
from hypergan.particlegan_runtime import invoke_critic_penalty
from hypergan.recipes import detach, move_tensors
from hypergan.training import (
    ReferenceTrainer,
    noise_levels,
    schedule_learning_rates,
    update_ema,
)

from .prior_runtime import StreamStateMixin


class StreamTrainer(StreamStateMixin, ReferenceTrainer):
    """Stateful sequential trainer supporting ``B >= 1`` lockstep episode slots.

    - Tier 1: wraps any HyperGAN/ParticleGAN recipe (e.g. ``unified_v22``,
      ``unified_v21``, ``unified_v20``, ``bcap_adam``) with detached per-slot
      functional episode memory ``mem_state[B, ...]``, selective
      ``episode_reset[B]`` handling, and optional pre-update ``online_predict``
      metrics.
    - Tier 2: activates a ``PriorManipulator`` (``VectorFeatureConditionalPrior``,
      ``VectorGAILConditionalPrior``, or ``VectorCausalContractionPrior``) via
      ``ManipulatedPrior`` while keeping ``self.prior`` / ``self.ema_prior`` as
      clean base storage priors for ``artifacts.save_bundle``, ``preview_worker``,
      and ``federated``.
    """

    def _initialize(self, config: dict[str, Any]) -> None:
        super()._initialize(config)
        self._init_stream_state(
            config,
            slot_batch_size=int(config["training"]["batch_size"]),
            rank=0,
        )

    def _draw(self, batch, latent_draw):
        batch, ids, context = super()._draw(batch, latent_draw)
        self._last_draw_context = context
        return batch, ids, context

    def _update(
        self,
        batch=None,
        latent_draw=None,
        *,
        generator_batch=None,
        generator_latent_draw=None,
    ):
        batch = self.batch() if batch is None else move_tensors(batch, self.device)
        batch_size = int(self.config["training"]["batch_size"])
        if len(batch["real"]) != batch_size:
            raise ValueError("Data batch length must match training.batch_size")

        prepared_batch, episode_reset, pending_meta = self._prepare_stream_batch(
            batch, batch_size=batch_size
        )

        stream_context = None
        if self.prior_manipulator is not None:
            stream_context = self._resolve_stream_context(
                prepared_batch, batch_size=batch_size
            )

        online_metrics: dict[str, float] = {}
        if self._online_predict:
            online_metrics = self._run_online_predict(
                prepared_batch,
                stream_context,
                episode_reset,
                batch_size=batch_size,
            )

        if self.prior_manipulator is not None:
            return self._update_with_manipulator(
                prepared_batch,
                latent_draw=latent_draw,
                generator_latent_draw=generator_latent_draw,
                stream_context=stream_context,
                episode_reset=episode_reset,
                pending_meta=pending_meta,
                online_metrics=online_metrics,
                batch_size=batch_size,
            )

        # Tier 1: delegate D/G/EMA optimization directly to HyperGAN's native program.
        prepared_gen_batch = None
        if generator_batch is not None:
            gen_raw = move_tensors(generator_batch, self.device)
            prepared_gen_batch, _, _ = self._prepare_stream_batch(
                gen_raw, batch_size=batch_size
            )
        elif self.config["training"]["phase_draws"] == "independent":
            # Keep sequential episode consumption 1-batch-per-step on the same prepared slot state.
            prepared_gen_batch = prepared_batch

        self._last_draw_context = None
        try:
            row, returned_batch = super()._update(
                prepared_batch,
                latent_draw,
                generator_batch=prepared_gen_batch,
                generator_latent_draw=generator_latent_draw,
            )
            next_mem_state = self._extract_next_mem_state(
                self._last_draw_context, prepared_batch
            )
        finally:
            self._last_draw_context = None

        self._commit_stream_step_state(pending_meta, next_mem_state)
        row.update(self._stream_metrics_dict(episode_reset))
        row.update(online_metrics)
        return row, returned_batch

    def _update_with_manipulator(
        self,
        batch: dict[str, Any],
        *,
        latent_draw: Any,
        generator_latent_draw: Any,
        stream_context: torch.Tensor | None,
        episode_reset: torch.Tensor,
        pending_meta: tuple[Any, torch.Tensor, int],
        online_metrics: dict[str, float],
        batch_size: int,
    ):
        with _FWAD_STEP_LOCK:
            return self._update_with_manipulator_unlocked(
                batch,
                latent_draw=latent_draw,
                generator_latent_draw=generator_latent_draw,
                stream_context=stream_context,
                episode_reset=episode_reset,
                pending_meta=pending_meta,
                online_metrics=online_metrics,
                batch_size=batch_size,
            )

    def _draw_manipulated(self, batch: dict[str, Any], latent_draw: Any, *, batch_size: int):
        if latent_draw is None:
            z, ids = self.manipulated_prior.sample(batch_size, generator=self.streams["prior"])
        else:
            z, ids = move_tensors(latent_draw, self.device)
        context = self.graph.generate(z, batch, prior=self.prior)
        if self.manipulated_prior.postprocesses_generated:
            context["generated"] = self.manipulated_prior.postprocess_generated(
                context["generated"]
            )
        if not self._valid_generated_shape(context["generated"], batch["real"]):
            raise ValueError(
                f"Generator output must match real data shape {tuple(batch['real'].shape)}"
            )
        return z, ids, context

    def _update_with_manipulator_unlocked(
        self,
        batch: dict[str, Any],
        *,
        latent_draw: Any,
        generator_latent_draw: Any,
        stream_context: torch.Tensor | None,
        episode_reset: torch.Tensor,
        pending_meta: tuple[Any, torch.Tensor, int],
        online_metrics: dict[str, float],
        batch_size: int,
    ):
        program = self.program
        if program.schedule != "d-then-g-v1":
            raise ValueError(f"Unsupported native schedule {program.schedule}")
        settings = self.config["training"]
        step = self.step + 1
        scale = schedule_learning_rates(self, step - 1)
        input_std, output_std = noise_levels(self, step - 1)
        noise_stream = self.streams["noise"]
        noise = ((output_std, noise_stream), (input_std, noise_stream))

        thermal_coordinator = getattr(self, "thermal_coordinator", None)
        if thermal_coordinator is not None:
            thermal_coordinator.synchronize()

        target = self._resolve_stream_target(batch)
        terms = program.adversarial_terms

        def phase_cm(name: str):
            phase_fn = getattr(self.prior_manipulator, "phase", None)
            return phase_fn(name) if callable(phase_fn) else contextlib.nullcontext()

        with self.prior_manipulator.training_target(
            target,
            context=stream_context,
            episode_reset=episode_reset,
            auto_commit=False,
        ):
            # ----- Critic (D) phase: draw from observed-context prior -----
            with phase_cm("critic"), torch.no_grad():
                _, _, context_d = self._draw_manipulated(
                    batch, latent_draw, batch_size=batch_size
                )

            def penalty(term, real_sample, fake_sample):
                critic = make_scored_critic(
                    term, context_d, self.graph, noise=(input_std, noise_stream)
                )
                cond_kwargs = critic_conditioning_kwargs(term, context_d, self.graph)
                return invoke_critic_penalty(
                    term.penalty_fn, critic, real_sample, fake_sample, **cond_kwargs
                )

            for optimizer in self.critic_optimizers.values():
                optimizer.zero_grad(set_to_none=True)

            per_term_records = []
            if len(terms) == 1:
                term = terms[0]
                real, fake, real_score, fake_score = _bound_scores(
                    term,
                    context_d,
                    self.graph,
                    "critic",
                    term.critic_phase,
                    first="real",
                    noise=noise,
                )
                d_adversarial = term.gan.d_loss(real_score, fake_score)
                if term.penalty:
                    d_penalty = penalty(term, real, fake)
                else:
                    d_penalty = (
                        fake.new_zeros(())
                        if isinstance(fake, torch.Tensor)
                        else torch.zeros((), device=self.device)
                    )
                d_adversarial_weighted = term.critic_weight * d_adversarial
                d_loss = d_adversarial_weighted + d_penalty
                per_term_records.append(
                    (term.id, d_adversarial_weighted, d_penalty, d_loss, real_score, fake_score)
                )
                d_real_score, d_fake_score, d_real_samples, d_fake_samples = (
                    real_score,
                    fake_score,
                    real,
                    fake,
                )
            else:
                unweighted = []
                weighted = []
                penalties = []
                d_real_score = d_fake_score = d_real_samples = d_fake_samples = None
                for index, term in enumerate(terms):
                    real, fake, real_score, fake_score = _bound_scores(
                        term,
                        context_d,
                        self.graph,
                        "critic",
                        term.critic_phase,
                        first="real",
                        noise=noise,
                    )
                    loss = term.gan.d_loss(real_score, fake_score)
                    weighted_t = term.critic_weight * loss
                    unweighted.append(loss)
                    weighted.append(weighted_t)
                    if term.penalty_fn is not None:
                        pen_t = penalty(term, real, fake)
                        penalties.append(pen_t)
                    else:
                        pen_t = (
                            fake.new_zeros(())
                            if isinstance(fake, torch.Tensor)
                            else torch.zeros((), device=self.device)
                        )
                    tot_t = weighted_t + pen_t
                    per_term_records.append(
                        (term.id, weighted_t, pen_t, tot_t, real_score, fake_score)
                    )
                    if index == 0:
                        d_real_score, d_fake_score, d_real_samples, d_fake_samples = (
                            real_score,
                            fake_score,
                            real,
                            fake,
                        )
                d_adversarial = _sum_tensors(unweighted)
                d_adversarial_weighted = _sum_tensors(weighted)
                d_penalty = (
                    _sum_tensors(penalties)
                    if penalties
                    else torch.zeros((), device=self.device)
                )
                d_loss = d_adversarial_weighted + d_penalty

            d_loss.backward()
            if len(terms) == 1:
                critic_checked = list(terms[0].module.parameters())
            else:
                critic_checked = []
                seen_params: set[int] = set()
                for term in terms:
                    for parameter in term.module.parameters():
                        if id(parameter) not in seen_params:
                            seen_params.add(id(parameter))
                            critic_checked.append(parameter)

            self._refuse_nonfinite(
                d_loss,
                "Nonfinite discriminator loss; run stopped",
                [("Nonfinite discriminator gradient; run stopped", critic_checked)],
            )

            with torch.no_grad():
                zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
                one_scalar = torch.ones((), dtype=torch.float32, device=self.device)
                half_scalar = torch.full((), 0.5, dtype=torch.float32, device=self.device)
                c_grads = [p.grad.detach() for p in critic_checked if p.grad is not None]
                critic_grad_norm_t = _grad_l2_norm(c_grads, zero_scalar)
                rs = d_real_score.detach()
                fs = d_fake_score.detach()
                critic_real_mean_t = rs.double().mean().reshape(())
                critic_fake_mean_t = fs.double().mean().reshape(())
                critic_accuracy_t = (rs > fs).float().mean().reshape(())
                per_term_tensors = []
                for idx, (_, w_t, p_t, tot_t, r_sc_t, f_sc_t) in enumerate(per_term_records):
                    if idx == 0 and r_sc_t is d_real_score and f_sc_t is d_fake_score:
                        r_mean_t, f_mean_t = critic_real_mean_t, critic_fake_mean_t
                    else:
                        r_mean_t = r_sc_t.detach().double().mean().reshape(())
                        f_mean_t = f_sc_t.detach().double().mean().reshape(())
                    per_term_tensors.extend((
                        w_t.detach().reshape(()),
                        p_t.detach().reshape(()),
                        tot_t.detach().reshape(()),
                        r_mean_t,
                        f_mean_t,
                    ))

            explicit_guard = getattr(self.opt_d, "d_guard_ratio", None)
            for optimizer in self.critic_optimizers.values():
                optimizer.step()

            with torch.no_grad():
                if explicit_guard is None and getattr(self.opt_d, "guard", None) is not None:
                    post_c_grads = [p.grad.detach() for p in critic_checked if p.grad is not None]
                    post_critic_grad_norm_t = _grad_l2_norm(post_c_grads, zero_scalar)
                else:
                    post_critic_grad_norm_t = zero_scalar

            # ----- Generator (G) phase: draw from target-conditioned posterior -----
            saved_flags = []
            saved_bn_tracking = []
            seen_modules: set[int] = set()
            for term in terms:
                if id(term.module) in seen_modules:
                    continue
                seen_modules.add(id(term.module))
                flags = [p.requires_grad for p in term.module.parameters()]
                term.module.requires_grad_(False)
                saved_flags.append((term.module, flags))
                for sub in term.module.modules():
                    if (
                        isinstance(sub, torch.nn.modules.batchnorm._BatchNorm)
                        and sub.training
                        and sub.track_running_stats
                    ):
                        sub.track_running_stats = False
                        saved_bn_tracking.append(sub)

            thermal_scope = (
                thermal_coordinator.step_scope()
                if thermal_coordinator is not None
                else contextlib.nullcontext()
            )
            try:
                with thermal_scope:
                    self.opt_g.zero_grad(set_to_none=True)
                    if self._manipulator_opt is not None:
                        self._scale_manipulator_optimizer_lr(scale)
                        self._manipulator_opt.zero_grad(set_to_none=True)
                    with phase_cm("generator"):
                        z_g, ids_g, context_g = self._draw_manipulated(
                            batch, generator_latent_draw, batch_size=batch_size
                        )
                        if len(terms) == 1:
                            term = terms[0]
                            _, fake_g, real_score_g, fake_score_g = _bound_scores(
                                term,
                                context_g,
                                self.graph,
                                "generator",
                                term.generator_phase,
                                first="fake",
                                noise=noise,
                            )
                            g_adversarial = term.gan.g_loss(fake_score_g, real_score_g)
                            prior_loss, objective_losses = _generator_tail(
                                self, program, context_g, ids_g, fake_g
                            )
                            g_adversarial_weighted = term.generator_weight * g_adversarial
                            primary_fake_g = fake_g
                            primary_fake_score_g = fake_score_g
                        else:
                            active_g_terms = [t for t in terms if t.generator_weight != 0.0]
                            eval_terms = active_g_terms if active_g_terms else (terms[0],)
                            unweighted_g = []
                            weighted_g = []
                            primary_fake_g = None
                            primary_fake_score_g = None
                            for idx, term in enumerate(eval_terms):
                                _, fake_g, real_score_g, fake_score_g = _bound_scores(
                                    term,
                                    context_g,
                                    self.graph,
                                    "generator",
                                    term.generator_phase,
                                    first="fake",
                                    noise=noise,
                                )
                                loss_g = term.gan.g_loss(fake_score_g, real_score_g)
                                unweighted_g.append(loss_g)
                                weighted_g.append(term.generator_weight * loss_g)
                                if idx == 0:
                                    primary_fake_g = fake_g
                                    primary_fake_score_g = fake_score_g
                            g_adversarial = _sum_tensors(unweighted_g)
                            prior_loss, objective_losses = _generator_tail(
                                self, program, context_g, ids_g, primary_fake_g
                            )
                            g_adversarial_weighted = _sum_tensors(weighted_g)

                        raw_rows = self._prior_rows_for_regularize(ids_g, z_g)
                        manip_loss = self.manipulated_prior.regularize(
                            raw_rows,
                            sampled_codes=z_g,
                            indices=ids_g,
                            generated=primary_fake_g,
                            logits=primary_fake_score_g,
                        ).reshape(())

                    g_loss = (
                        g_adversarial_weighted
                        + prior_loss
                        + manip_loss
                        + sum(objective_losses)
                    )
                    set_rows = getattr(self.opt_g, "set_sampled_rows", None)
                    if (
                        set_rows is not None
                        and ids_g is not None
                        and program.prior_parameters
                        and hasattr(self.prior, "z")
                    ):
                        set_rows(self.prior.z, ids_g)

                    aux_for_backward = list(objective_losses)
                    if self.manipulated_prior.has_regularizer and manip_loss.requires_grad:
                        aux_for_backward.append(manip_loss)
                    _generator_backward(
                        self,
                        g_loss,
                        g_adversarial_weighted,
                        prior_loss,
                        None,
                        aux_for_backward,
                    )
                    gen_checked = [
                        *program.generator_parameters,
                        *self._manipulator_trainable_params(),
                    ]
                    prior_checked = list(program.prior_checked) if program.prior_checked else []
                    self._refuse_nonfinite(
                        g_loss,
                        "Nonfinite generator loss; run stopped",
                        [
                            ("Nonfinite generator/auxiliary gradient; run stopped", gen_checked),
                            ("Nonfinite prior gradient; run stopped", prior_checked),
                        ],
                    )
                    with torch.no_grad():
                        g_grads = [p.grad.detach() for p in gen_checked if p.grad is not None]
                        gen_grad_norm_t = _grad_l2_norm(g_grads, zero_scalar)
                        p_grads = [p.grad.detach() for p in prior_checked if p.grad is not None]
                        prior_grad_norm_t = _grad_l2_norm(p_grads, zero_scalar)
                    self.opt_g.step()
                    if self._manipulator_opt is not None:
                        self._manipulator_opt.step()
            finally:
                clear_rows = getattr(self.opt_g, "clear_sampled_rows", None)
                if callable(clear_rows):
                    clear_rows()
                rec_d = getattr(self.opt_d, "record", None)
                if rec_d is not None and hasattr(rec_d, "_g_probe_cache"):
                    rec_d._g_probe_cache = None
                for sub in saved_bn_tracking:
                    sub.track_running_stats = True
                for module, flags in saved_flags:
                    for parameter, flag in zip(module.parameters(), flags):
                        parameter.requires_grad_(flag)

            # Commit observations only after D and G updates succeeded cleanly.
            pending_ctx, pending_feat = self.prior_manipulator.extract_pending_observations()
            self._commit_prior_observations(
                pending_ctx,
                pending_feat,
                episode_reset=episode_reset,
                fake_d=getattr(self.prior_manipulator, "_pending_fake_d", None),
            )

        update_ema(self.ema_graph, self.graph, settings["ema"])
        update_ema(self.ema_prior, self.prior, settings["ema"])
        next_mem_state = self._extract_next_mem_state(context_g, batch)
        self._commit_stream_step_state(pending_meta, next_mem_state)
        self.step = step

        with torch.no_grad():
            if hasattr(self.prior, "z") and isinstance(self.prior.z, torch.Tensor):
                particle_rms_t = torch.sqrt(torch.mean(self.prior.z.detach() ** 2)).reshape(())
            else:
                particle_rms_t = zero_scalar
            if d_fake_samples is not None and d_real_samples is not None:
                diversity_ratio_t = batch_diversity_ratio(d_fake_samples, d_real_samples)
            else:
                diversity_ratio_t = one_scalar

        n_objectives = len(objective_losses)
        values = self._metric_transfer([
            d_loss,
            d_adversarial,
            d_adversarial_weighted,
            g_adversarial_weighted,
            g_loss,
            g_adversarial,
            prior_loss,
            d_penalty,
            critic_real_mean_t,
            critic_fake_mean_t,
            critic_accuracy_t,
            critic_grad_norm_t,
            post_critic_grad_norm_t,
            gen_grad_norm_t,
            prior_grad_norm_t,
            particle_rms_t,
            diversity_ratio_t,
            manip_loss,
            *objective_losses,
            *per_term_tensors,
        ])

        row = dict(
            zip(
                (
                    "d_loss",
                    "d_adversarial",
                    "d_adversarial_weighted",
                    "g_adversarial_weighted",
                    "g_loss",
                    "g_adversarial",
                    "prior_loss",
                    "gradient_penalty",
                ),
                values[:8],
            )
        )
        (
            raw_real_mean,
            raw_fake_mean,
            raw_acc,
            raw_gn_critic,
            raw_post_gn_critic,
            raw_gn_gen,
            raw_gn_prior,
            raw_particle_rms,
            raw_diversity_ratio,
            raw_manip_loss,
        ) = values[8:18]

        critic_real_mean = float(raw_real_mean) if math.isfinite(raw_real_mean) else 0.0
        critic_fake_mean = float(raw_fake_mean) if math.isfinite(raw_fake_mean) else 0.0
        critic_margin = critic_real_mean - critic_fake_mean
        if not math.isfinite(critic_margin):
            critic_margin = 0.0
        critic_accuracy = float(raw_acc) if math.isfinite(raw_acc) else 0.5
        critic_grad_norm = float(raw_gn_critic) if math.isfinite(raw_gn_critic) else 0.0
        gen_grad_norm = float(raw_gn_gen) if math.isfinite(raw_gn_gen) else 0.0
        prior_grad_norm = float(raw_gn_prior) if math.isfinite(raw_gn_prior) else 0.0
        particle_rms = float(raw_particle_rms) if math.isfinite(raw_particle_rms) else 0.0
        diversity_ratio = float(raw_diversity_ratio) if math.isfinite(raw_diversity_ratio) else 1.0
        manip_loss_val = float(raw_manip_loss) if math.isfinite(raw_manip_loss) else 0.0

        if explicit_guard is not None:
            d_guard_ratio = float(explicit_guard or 1.0)
        elif getattr(self.opt_d, "guard", None) is not None and critic_grad_norm > 0.0:
            d_guard_ratio = (
                float(raw_post_gn_critic) / critic_grad_norm
                if math.isfinite(raw_post_gn_critic)
                else 1.0
            )
        else:
            d_guard_ratio = 1.0

        row.update(
            event="train",
            step=step,
            objectives=values[18 : 18 + n_objectives],
            lr_scale=scale,
            critic_real_mean=critic_real_mean,
            critic_fake_mean=critic_fake_mean,
            critic_margin=critic_margin,
            critic_accuracy=critic_accuracy,
            grad_norm_critic=critic_grad_norm,
            grad_norm_generator=gen_grad_norm,
            grad_norm_prior=prior_grad_norm,
            d_guard_ratio=d_guard_ratio,
            particle_rms=particle_rms,
            diversity_ratio=diversity_ratio,
        )
        row["critic/real_mean"] = critic_real_mean
        row["critic/fake_mean"] = critic_fake_mean
        row["critic/margin"] = critic_margin
        row["critic/accuracy"] = critic_accuracy
        row["critic/thermal_scale"] = (
            thermal_coordinator.effective_scale() if thermal_coordinator is not None else 1.0
        )
        row["grad_norm/critic"] = critic_grad_norm
        row["grad_norm/generator"] = gen_grad_norm
        row["grad_norm/prior"] = prior_grad_norm
        row["optimizer/d_guard_ratio"] = d_guard_ratio
        row["prior/particle_rms"] = particle_rms
        row["diversity/ratio"] = diversity_ratio

        per_term_values = values[18 + n_objectives :]
        for idx, (tid, _, _, _, _, _) in enumerate(per_term_records):
            offset = idx * 5
            d_adv_w_v, d_pen_v, d_tot_v, r_mean_v, f_mean_v = per_term_values[offset : offset + 5]
            r_m = float(r_mean_v) if math.isfinite(r_mean_v) else 0.0
            f_m = float(f_mean_v) if math.isfinite(f_mean_v) else 0.0
            margin_v = r_m - f_m
            if not math.isfinite(margin_v):
                margin_v = 0.0
            eff_th, raw_th = (
                thermal_coordinator.term_scales(terms[idx])
                if thermal_coordinator is not None
                else (1.0, 1.0)
            )
            row[f"loss/critics/{tid}/d_adversarial"] = float(d_adv_w_v)
            row[f"loss/critics/{tid}/gradient_penalty"] = float(d_pen_v)
            row[f"loss/critics/{tid}/d_total"] = float(d_tot_v)
            row[f"critic/{tid}/real_mean"] = r_m
            row[f"critic/{tid}/fake_mean"] = f_m
            row[f"critic/{tid}/margin"] = margin_v
            row[f"critic/{tid}/thermal_scale"] = eff_th
            row[f"critic/{tid}/raw_thermal_scale"] = raw_th

        row.update(self._stream_metrics_dict(episode_reset, manip_loss_val=manip_loss_val))
        row.update(online_metrics)
        return row, detach(batch)
