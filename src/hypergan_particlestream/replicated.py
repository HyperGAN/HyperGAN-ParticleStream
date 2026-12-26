"""Synchronized multi-GPU / multi-node stateful stream trainer for HyperGAN."""
from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.distributed as dist

from hypergan.distributed_training import ReplicatedTrainer
from hypergan.objective_program import (
    _bound_scores,
    _generator_backward,
    _sum_tensors,
    critic_conditioning_kwargs,
    make_scored_critic,
)
from hypergan.particlegan_runtime import invoke_critic_penalty
from hypergan.recipes import detach
from hypergan.training import noise_levels, schedule_learning_rates

from .memory_state import state_batch_size
from .prior_runtime import (
    StreamStateMixin,
    is_causal_contraction_manipulator,
    manipulator_replica_digest_state,
)


def _all_gather_tensor(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """Gather ``[B_local, ...]`` tensors across ranks in rank order, safely handling 0-width dims."""
    detached = tensor.detach().contiguous()
    if detached.numel() == 0:
        out_shape = (int(detached.shape[0]) * world_size, *detached.shape[1:])
        return torch.empty(out_shape, dtype=detached.dtype, device=detached.device)
    shards = [torch.empty_like(detached) for _ in range(world_size)]
    dist.all_gather(shards, detached)
    return torch.cat(shards, dim=0)


class ReplicatedStreamTrainer(StreamStateMixin, ReplicatedTrainer):
    """Synchronized multi-rank stream trainer with rank-local episode slots.

    - Each rank owns ``B_local = global_batch_size // world_size`` concurrent
      episode slots with strictly rank-local detached ``mem_state[B_local, ...]``.
    - Gradients on all shared trainable parameters (``G``, ``D``, ``prior``,
      trainable memory weights) are reduced across ranks via HyperGAN's
      ``ReplicatedTrainer`` gradient all-reduce pipeline.
    - When a Tier 2 ``PriorManipulator`` is active and
      ``all_gather_prior_stats=True``, pending ``(contexts, features)`` are
      ``all_gather``ed across ranks in deterministic rank order before calling
      ``commit_observations(...)`` on every rank so manipulator statistics stay
      bit-identical across all ranks (verified by ``_replica_digest``).
    """

    def _initialize(self, config: dict[str, Any]) -> None:
        super()._initialize(config)
        self._init_stream_state(
            config,
            slot_batch_size=self.local_batch_size,
            rank=self.rank,
        )
        if self.prior_manipulator is not None and self.accumulation_steps > 1:
            raise ValueError(
                "ReplicatedStreamTrainer with a PriorManipulator currently requires accumulation_steps=1"
            )

    def _replica_digest(self) -> str:
        base = super()._replica_digest()
        if self.prior_manipulator is not None:
            manip_state = manipulator_replica_digest_state(
                self.prior_manipulator,
                include_stats=self._all_gather_prior_stats,
            )
            if manip_state is not None:
                return self._digest((base, manip_state))
        return base

    def _all_reduce_contraction_rff(self, manipulator: Any) -> None:
        """Average per-bank RFF associative matrices ``S`` across ranks while keeping per-slot tails rank-local."""
        if not is_causal_contraction_manipulator(manipulator):
            return
        if not manipulator._online_rff_states:
            return
        synced: list[torch.Tensor] = []
        for mem, st in zip(manipulator.rff_bank, manipulator._online_rff_states):
            s_mat, tail, tlen = mem.unpack_state(st)
            s_avg = s_mat.detach().contiguous().clone()
            dist.all_reduce(s_avg, op=dist.ReduceOp.SUM)
            s_avg.div_(self.world_size)
            synced.append(mem.pack_state(s_avg, tail, tlen))
        manipulator._online_rff_states = synced

    def _all_reduce_metric_dict(self, metrics: dict[str, float]) -> dict[str, float]:
        if not metrics:
            return {}
        keys = sorted(metrics)
        vals = torch.tensor(
            [float(metrics[k]) for k in keys], dtype=torch.float64, device=self.device
        )
        dist.all_reduce(vals, op=dist.ReduceOp.SUM)
        vals /= self.world_size
        reduced = vals.tolist()
        out = {k: float(v) for k, v in zip(keys, reduced)}
        # Total episodes across all ranks is a sum, not a mean.
        if "stream/total_episodes" in out:
            out["stream/total_episodes"] = float(out["stream/total_episodes"] * self.world_size)
        return out

    def _update(self, batch, latent_draw):
        if self.prior_manipulator is not None:
            return self._update_with_manipulator(batch, latent_draw)

        # Tier 1: prepare rank-local batch & memory state, then run ReplicatedTrainer._update.
        with self._folded("stream input preparation"):
            batch, latent_draw = self._inputs(batch, latent_draw)
            self._phase("stream local batch validation", lambda: self._validate_batch(batch))
            prepared_batch, episode_reset, pending_meta = self._phase(
                "stream memory preparation",
                lambda: self._prepare_stream_batch(batch, batch_size=self.local_batch_size),
            )

        online_metrics: dict[str, float] = {}
        if self._online_predict:
            local_online = self._run_online_predict(
                prepared_batch,
                None,
                episode_reset,
                batch_size=self.local_batch_size,
            )
            online_metrics = self._all_reduce_metric_dict(local_online)

        captured_contexts: list[dict[str, Any]] = []
        orig_generate = self.graph.generate

        def _capturing_generate(z, b, *, prior=None):
            call_b = b
            if (
                self._memory_component_name is not None
                and isinstance(b, dict)
                and self._mem_state_key not in b
                and isinstance(b.get("real"), torch.Tensor)
                and int(b["real"].shape[0]) == self.local_batch_size
            ):
                call_b = dict(b)
                call_b[self._mem_state_key] = prepared_batch[self._mem_state_key]
                call_b[self._episode_reset_key] = prepared_batch[self._episode_reset_key]
            ctx = orig_generate(z, call_b, prior=prior)
            if isinstance(call_b, dict) and isinstance(call_b.get("real"), torch.Tensor):
                if int(call_b["real"].shape[0]) == self.local_batch_size:
                    captured_contexts.append(ctx)
            return ctx

        self.graph.generate = _capturing_generate
        try:
            row, returned_batch = super()._update(prepared_batch, latent_draw)
        finally:
            self.graph.generate = orig_generate

        last_ctx = captured_contexts[-1] if captured_contexts else None
        next_mem_state = self._extract_next_mem_state(last_ctx, prepared_batch)
        if (
            self._memory_component_name is not None
            and state_batch_size(next_mem_state) != self.local_batch_size
        ):
            next_mem_state = self._extract_next_mem_state(None, prepared_batch)

        self._commit_stream_step_state(pending_meta, next_mem_state)
        stream_metrics = self._all_reduce_metric_dict(
            self._stream_metrics_dict(episode_reset)
        )
        row.update(stream_metrics)
        row.update(online_metrics)
        return row, returned_batch

    def _draw_manipulated_local(self, local_batch: dict[str, Any], l_draw: Any):
        self._validate_batch(local_batch)
        if l_draw is None:
            z, ids = self.manipulated_prior.sample(
                self.local_batch_size, generator=self.streams["prior"]
            )
        else:
            z, ids = l_draw
        if (
            not isinstance(z, torch.Tensor)
            or z.device != self.device
            or z.ndim < 1
            or len(z) != self.local_batch_size
            or not torch.isfinite(z).all()
        ):
            raise ValueError(
                "Latent draw must contain finite local-batch values on the rank device"
            )
        if ids is not None and (
            not isinstance(ids, torch.Tensor)
            or ids.dtype != torch.int64
            or ids.ndim != 1
            or len(ids) != self.local_batch_size
        ):
            raise ValueError("Prior IDs must be an int64 vector of local_batch_size")
        context = self.graph.generate(z, local_batch, prior=self.prior)
        if self.manipulated_prior.postprocesses_generated:
            context["generated"] = self.manipulated_prior.postprocess_generated(
                context["generated"]
            )
        raw_fake, real = context["generated"], local_batch["real"]
        if not self._valid_generated_shape(raw_fake, real) or not torch.isfinite(raw_fake).all():
            raise ValueError("Generator output must be finite and match local real data shape")
        return z, ids, context, raw_fake, real

    def _update_with_manipulator(self, batch, latent_draw):
        cfg, step = self.config, self.step + 1
        scale = schedule_learning_rates(self, step - 1)
        input_std, output_std = noise_levels(self, step - 1)
        noise_stream = self.streams["noise"]
        noise = ((output_std, noise_stream), (input_std, noise_stream))

        with self._folded("stream input preparation"):
            batch, latent_draw = self._inputs(batch, latent_draw)
            self._phase("stream local batch validation", lambda: self._validate_batch(batch))
            prepared_batch, episode_reset, pending_meta = self._phase(
                "stream memory preparation",
                lambda: self._prepare_stream_batch(batch, batch_size=self.local_batch_size),
            )
            stream_context = self._phase(
                "stream context resolution",
                lambda: self._resolve_stream_context(
                    prepared_batch, batch_size=self.local_batch_size
                ),
            )
            target = self._phase(
                "stream target resolution",
                lambda: self._resolve_stream_target(prepared_batch),
            )
            self._agree(
                "real data shape",
                (tuple(prepared_batch["real"].shape), str(prepared_batch["real"].dtype)),
            )

        online_metrics: dict[str, float] = {}
        if self._online_predict:
            local_online = self._run_online_predict(
                prepared_batch,
                stream_context,
                episode_reset,
                batch_size=self.local_batch_size,
            )
            online_metrics = self._all_reduce_metric_dict(local_online)

        def phase_cm(name: str):
            phase_fn = getattr(self.prior_manipulator, "phase", None)
            return phase_fn(name) if callable(phase_fn) else contextlib.nullcontext()

        terms = self.program.adversarial_terms
        thermal_coordinator = getattr(self, "thermal_coordinator", None)
        if thermal_coordinator is not None:
            thermal_coordinator.synchronize()

        with self.prior_manipulator.training_target(
            target,
            context=stream_context,
            episode_reset=episode_reset,
            auto_commit=False,
        ):
            # ----- Critic (D) phase: draw from observed-context prior -----
            def draw_d():
                with phase_cm("critic"), torch.no_grad():
                    return self._draw_manipulated_local(prepared_batch, latent_draw)

            with self._folded("batch and generator forward"):
                _, ids_d, context_d, _, real = self._phase("batch and generator forward", draw_d)
                self._agree("prior kind", ids_d is None)

            if (
                hasattr(self.opt_d, "controller")
                and self.opt_d.controller is not None
                and getattr(self.opt_d, "record", None) is not None
            ):
                controller, record = self.opt_d.controller, self.opt_d.record
                for key in getattr(controller, "_TENSORS", ()):
                    val = getattr(controller, key, None)
                    if isinstance(val, torch.Tensor) and val.device != self.device:
                        setattr(controller, key, val.to(self.device))
                gathered = [torch.empty_like(real) for _ in range(self.world_size)]
                dist.all_gather(gathered, real.contiguous())
                controller.begin_critic_step(torch.cat(gathered, dim=0), record)

            def penalty_fn(term, real_sample, fake_sample):
                critic_fn = make_scored_critic(
                    term, context_d, self.graph, noise=(input_std, noise_stream)
                )
                cond_kwargs = critic_conditioning_kwargs(term, context_d, self.graph)
                return invoke_critic_penalty(
                    term.penalty_fn, critic_fn, real_sample, fake_sample, **cond_kwargs
                )

            for optimizer in self.critic_optimizers.values():
                optimizer.zero_grad(set_to_none=True)

            coupled_d = bool(
                getattr(self.aggregation_strategy, "reduces_gradients", False)
                and any(
                    self._uses_coupled_critic_loss(
                        term, self._term_real_sample(term.critic_phase, context_d)
                    )
                    for term in terms
                )
            )
            if coupled_d:
                def discriminator_scores_only():
                    return [
                        _bound_scores(
                            term,
                            context_d,
                            self.graph,
                            "critic",
                            term.critic_phase,
                            first="real",
                            noise=noise,
                        )
                        for term in terms
                    ]

                with self._folded("discriminator scores"):
                    d_scored = self._phase("discriminator scores", discriminator_scores_only)
                d_global_pairs = [
                    self._gather_coupled_pair(term, f_sc, r_sc, fake_sample=f_s, real_sample=r_s)
                    if self._uses_coupled_critic_loss(term, r_s)
                    else None
                    for term, (r_s, f_s, r_sc, f_sc) in zip(terms, d_scored)
                ]

                def discriminator_coupled_loss():
                    unweighted = []
                    weighted = []
                    penalties = []
                    per_term_tensors = []
                    first_fake = first_real = first_r_sc = first_f_sc = None
                    for index, (term, (r_s, f_s, r_sc, f_sc), g_pair) in enumerate(
                        zip(terms, d_scored, d_global_pairs)
                    ):
                        if g_pair is not None:
                            gf_sc, gr_sc = g_pair
                            loss = self._scale_coupled_backward(term.gan.d_loss(gr_sc, gf_sc))
                        else:
                            r_sc_l, f_sc_l = self._logits(r_sc, f_sc)
                            loss = term.gan.d_loss(r_sc_l, f_sc_l)
                        weighted_t = term.critic_weight * loss
                        unweighted.append(loss)
                        weighted.append(weighted_t)
                        pen_t = (
                            penalty_fn(term, r_s, f_s)
                            if term.penalty_fn is not None
                            else f_s.new_zeros(())
                        )
                        if term.penalty_fn is not None:
                            penalties.append(pen_t)
                        tot_t = weighted_t + pen_t
                        r_mean_t, f_mean_t, _ = self._critic_score_scalars(r_sc, f_sc)
                        per_term_tensors.extend((
                            weighted_t.detach().reshape(()),
                            pen_t.detach().reshape(()),
                            tot_t.detach().reshape(()),
                            r_mean_t,
                            f_mean_t,
                        ))
                        if index == 0:
                            first_real, first_fake, first_r_sc, first_f_sc = r_s, f_s, r_sc, f_sc
                    d_adv = _sum_tensors(unweighted)
                    d_adv_weighted = _sum_tensors(weighted)
                    d_pen = _sum_tensors(penalties) if penalties else real.new_zeros(())
                    d_tot = d_adv_weighted + d_pen
                    score_stats = self._critic_score_scalars(first_r_sc, first_f_sc)
                    diversity_stats = self._sample_diversity_stats(first_fake, first_real)
                    return (
                        d_adv,
                        d_adv_weighted,
                        d_pen,
                        d_tot,
                        score_stats,
                        diversity_stats,
                        per_term_tensors,
                    )

                with self._folded("discriminator backward"):
                    (
                        d_adversarial,
                        d_adversarial_weighted,
                        d_penalty,
                        d_loss,
                        d_score_stats,
                        d_diversity_stats,
                        per_term_tensors,
                    ) = self._phase("discriminator forward and penalty", discriminator_coupled_loss)
                    critic_real_mean_t, critic_fake_mean_t, critic_acc_t = d_score_stats
                    self._phase("discriminator loss", lambda: self._finite_loss(d_loss))
                    self._phase("discriminator backward", d_loss.backward)
            else:
                def discriminator_forward():
                    unweighted = []
                    weighted = []
                    penalties = []
                    per_term_tensors = []
                    first_fake = first_real = first_r_sc = first_f_sc = None
                    for index, term in enumerate(terms):
                        r_s, f_s, r_sc, f_sc = _bound_scores(
                            term,
                            context_d,
                            self.graph,
                            "critic",
                            term.critic_phase,
                            first="real",
                            noise=noise,
                        )
                        r_sc, f_sc = self._logits(r_sc, f_sc)
                        loss = term.gan.d_loss(r_sc, f_sc)
                        weighted_t = term.critic_weight * loss
                        unweighted.append(loss)
                        weighted.append(weighted_t)
                        pen_t = (
                            penalty_fn(term, r_s, f_s)
                            if term.penalty_fn is not None
                            else f_s.new_zeros(())
                        )
                        if term.penalty_fn is not None:
                            penalties.append(pen_t)
                        tot_t = weighted_t + pen_t
                        r_mean_t, f_mean_t, _ = self._critic_score_scalars(r_sc, f_sc)
                        per_term_tensors.extend((
                            weighted_t.detach().reshape(()),
                            pen_t.detach().reshape(()),
                            tot_t.detach().reshape(()),
                            r_mean_t,
                            f_mean_t,
                        ))
                        if index == 0:
                            first_real, first_fake, first_r_sc, first_f_sc = r_s, f_s, r_sc, f_sc
                    d_adv = _sum_tensors(unweighted)
                    d_adv_weighted = _sum_tensors(weighted)
                    d_pen = _sum_tensors(penalties) if penalties else real.new_zeros(())
                    d_tot = d_adv_weighted + d_pen
                    score_stats = self._critic_score_scalars(first_r_sc, first_f_sc)
                    diversity_stats = self._sample_diversity_stats(first_fake, first_real)
                    return (
                        d_adv,
                        d_adv_weighted,
                        d_pen,
                        d_tot,
                        score_stats,
                        diversity_stats,
                        per_term_tensors,
                    )

                with self._folded("discriminator backward"):
                    (
                        d_adversarial,
                        d_adversarial_weighted,
                        d_penalty,
                        d_loss,
                        d_score_stats,
                        d_diversity_stats,
                        per_term_tensors,
                    ) = self._phase("discriminator forward and penalty", discriminator_forward)
                    critic_real_mean_t, critic_fake_mean_t, critic_acc_t = d_score_stats
                    self._phase("discriminator loss", lambda: self._finite_loss(d_loss))
                    self._phase("discriminator backward", d_loss.backward)

            critic_grad_norm_t, d_guard_ratio_t = self._step_critics(terms)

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
                with thermal_scope, phase_cm("generator"):
                    with self._folded("generator batch and forward"):
                        z_g, gen_ids, context_g, gen_fake, _ = self._phase(
                            "generator batch and forward",
                            lambda: self._draw_manipulated_local(prepared_batch, None),
                        )
                    gen_selected = (
                        None
                        if (gen_ids is None or not hasattr(self.prior, "z"))
                        else self.collectives.unique_indices(gen_ids, num_rows=len(self.prior.z))
                    )
                    self.opt_g.zero_grad(set_to_none=True)
                    if self._manipulator_opt is not None:
                        self._scale_manipulator_optimizer_lr(scale)
                        self._manipulator_opt.zero_grad(set_to_none=True)
                    eval_g_terms = [t for t in terms if t.generator_weight != 0.0] or [terms[0]]

                    def remaining_losses(primary_fake, primary_fake_score):
                        if gen_selected is None or not hasattr(self.prior, "z") or not self.prior.z.requires_grad:
                            prior_loss_t = gen_fake.new_zeros(())
                        else:
                            rows = (
                                self.prior.z
                                if cfg["prior_regularizer"]["rows"] == "full"
                                else self.prior.z[gen_selected]
                            )
                            prior_loss_t = self.recipe.prior_regularization(
                                rows, regularizer=self.spread, prior=self.prior
                            )
                        objective_losses_t = []
                        for term_spec, objective in zip(cfg["objectives"], self.objectives):
                            inputs = {
                                arg: self.graph.resolve(path, context_g)
                                for arg, path in term_spec["inputs"].items()
                            }
                            for arg in term_spec["detach"]:
                                inputs[arg] = detach(inputs[arg])
                            value = objective(**inputs)
                            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                                raise ValueError("Each objective must return one scalar tensor")
                            objective_losses_t.append(term_spec["weight"] * value)
                        raw_rows = self._prior_rows_for_regularize(gen_selected, z_g)
                        manip_loss_t = self.manipulated_prior.regularize(
                            raw_rows,
                            sampled_codes=z_g,
                            indices=gen_ids,
                            generated=primary_fake,
                            logits=primary_fake_score,
                        ).reshape(())
                        return prior_loss_t, manip_loss_t, objective_losses_t

                    coupled_g = bool(
                        getattr(self.aggregation_strategy, "reduces_gradients", False)
                        and any(
                            self._uses_coupled_generator_loss(
                                term, self._term_real_sample(term.generator_phase, context_g)
                            )
                            for term in eval_g_terms
                        )
                    )
                    if coupled_g:
                        def generator_scores_only():
                            return [
                                _bound_scores(
                                    term,
                                    context_g,
                                    self.graph,
                                    "generator",
                                    term.generator_phase,
                                    first="fake",
                                    noise=noise,
                                )
                                for term in eval_g_terms
                            ]

                        with self._folded("generator critic scores"):
                            g_scored = self._phase("generator critic scores", generator_scores_only)
                        g_global_pairs = [
                            self._gather_coupled_pair(
                                term, f_sc, r_sc, fake_sample=f_s, real_sample=r_s
                            )
                            if self._uses_coupled_generator_loss(term, r_s)
                            else None
                            for term, (r_s, f_s, r_sc, f_sc) in zip(eval_g_terms, g_scored)
                        ]
                        self._sync_coupled_generator_latents(eval_g_terms)

                        def generator_coupled_adversarial():
                            unweighted = []
                            weighted = []
                            for term, (_, _, r_sc, f_sc), g_pair in zip(
                                eval_g_terms, g_scored, g_global_pairs
                            ):
                                if g_pair is not None:
                                    gf_sc, gr_sc = g_pair
                                    loss = self._scale_coupled_backward(
                                        term.gan.g_loss(gf_sc, gr_sc)
                                    )
                                else:
                                    r_sc_l, f_sc_l = self._logits(r_sc, f_sc)
                                    loss = term.gan.g_loss(f_sc_l, r_sc_l)
                                unweighted.append(loss)
                                weighted.append(term.generator_weight * loss)
                            return _sum_tensors(unweighted), _sum_tensors(weighted)

                        primary_fake_g = g_scored[0][1]
                        primary_fake_score_g = g_scored[0][3]
                        with self._folded("generator backward"):
                            g_adversarial, g_adversarial_weighted = self._phase(
                                "generator critic forward", generator_coupled_adversarial
                            )
                            prior_loss, manip_loss, objective_losses = self._phase(
                                "generator regularizers and objectives",
                                lambda: remaining_losses(primary_fake_g, primary_fake_score_g),
                            )
                            g_loss = (
                                g_adversarial_weighted
                                + prior_loss
                                + manip_loss
                                + sum(objective_losses)
                            )
                            set_rows = getattr(self.opt_g, "set_sampled_rows", None)
                            if (
                                set_rows is not None
                                and gen_selected is not None
                                and self.program.prior_parameters
                                and hasattr(self.prior, "z")
                            ):
                                set_rows(self.prior.z, gen_selected)
                            self._phase("generator loss", lambda: self._finite_loss(g_loss))
                            aux_for_backward = list(objective_losses)
                            if self.manipulated_prior.has_regularizer and manip_loss.requires_grad:
                                aux_for_backward.append(manip_loss)
                            self._phase(
                                "generator backward",
                                lambda: _generator_backward(
                                    self,
                                    g_loss,
                                    g_adversarial_weighted,
                                    prior_loss,
                                    None,
                                    aux_for_backward,
                                ),
                            )
                    else:
                        def generator_adversarial_forward():
                            unweighted = []
                            weighted = []
                            primary_f = primary_f_sc = None
                            for idx, term in enumerate(eval_g_terms):
                                _, f_s, r_sc, f_sc = _bound_scores(
                                    term,
                                    context_g,
                                    self.graph,
                                    "generator",
                                    term.generator_phase,
                                    first="fake",
                                    noise=noise,
                                )
                                r_sc, f_sc = self._logits(r_sc, f_sc)
                                loss = term.gan.g_loss(f_sc, r_sc)
                                unweighted.append(loss)
                                weighted.append(term.generator_weight * loss)
                                if idx == 0:
                                    primary_f, primary_f_sc = f_s, f_sc
                            return _sum_tensors(unweighted), _sum_tensors(weighted), primary_f, primary_f_sc

                        with self._folded("generator backward"):
                            (
                                g_adversarial,
                                g_adversarial_weighted,
                                primary_fake_g,
                                primary_fake_score_g,
                            ) = self._phase("generator critic forward", generator_adversarial_forward)
                            prior_loss, manip_loss, objective_losses = self._phase(
                                "generator regularizers and objectives",
                                lambda: remaining_losses(primary_fake_g, primary_fake_score_g),
                            )
                            g_loss = (
                                g_adversarial_weighted
                                + prior_loss
                                + manip_loss
                                + sum(objective_losses)
                            )
                            set_rows = getattr(self.opt_g, "set_sampled_rows", None)
                            if (
                                set_rows is not None
                                and gen_selected is not None
                                and self.program.prior_parameters
                                and hasattr(self.prior, "z")
                            ):
                                set_rows(self.prior.z, gen_selected)
                            self._phase("generator loss", lambda: self._finite_loss(g_loss))
                            aux_for_backward = list(objective_losses)
                            if self.manipulated_prior.has_regularizer and manip_loss.requires_grad:
                                aux_for_backward.append(manip_loss)
                            self._phase(
                                "generator backward",
                                lambda: _generator_backward(
                                    self,
                                    g_loss,
                                    g_adversarial_weighted,
                                    prior_loss,
                                    None,
                                    aux_for_backward,
                                ),
                            )

                    self._reduce_protected(self.opt_g)
                    self._reduce_gradients(self.opt_g, "generator/prior/auxiliary")
                    if self._manipulator_opt is not None:
                        self._reduce_gradients(self._manipulator_opt, "manipulator")
                    gen_grad_norm_t = self._grad_norm_scalar([
                        *self.program.generator_parameters,
                        *self._manipulator_trainable_params(),
                    ])
                    prior_grad_norm_t = (
                        self._grad_norm_scalar(self.program.prior_checked)
                        if self.program.prior_checked
                        else torch.zeros((), dtype=torch.float64, device=self.device)
                    )
                    self._sync_unified_v11_g_probe()
                    self._optimizer_step(self.opt_g, "generator")
                    if self._manipulator_opt is not None:
                        self._optimizer_step(self._manipulator_opt, "manipulator")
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

            # Commit pending observations (all-gather or cross-rank RFF mean for bit-exact parity).
            local_ctx, local_feat = self.prior_manipulator.extract_pending_observations()
            if is_causal_contraction_manipulator(self.prior_manipulator):
                self._commit_prior_observations(
                    local_ctx,
                    local_feat,
                    episode_reset=episode_reset,
                    fake_d=getattr(self.prior_manipulator, "_pending_fake_d", None),
                )
                if self._all_gather_prior_stats:
                    self._all_reduce_contraction_rff(self.prior_manipulator)
                    if self._sync_delta_manipulator is not None:
                        self._all_reduce_contraction_rff(self._sync_delta_manipulator)
            elif self._all_gather_prior_stats:
                global_ctx = _all_gather_tensor(local_ctx, self.world_size)
                global_feat = _all_gather_tensor(local_feat, self.world_size)
                self._commit_prior_observations(global_ctx, global_feat)
            else:
                self._commit_prior_observations(local_ctx, local_feat)

        fake_var_t, real_var_t, global_fake_batch, global_real_batch = (
            self._global_diversity_var_scalars(d_diversity_stats[0], d_diversity_stats[1])
        )
        particle_rms_t = self._particle_rms_scalar()
        n_objectives = len(objective_losses)
        transferred = self._metric_transfer([
            d_loss,
            g_loss,
            g_adversarial,
            prior_loss,
            d_penalty,
            d_adversarial,
            d_adversarial_weighted,
            g_adversarial_weighted,
            *objective_losses,
            critic_real_mean_t,
            critic_fake_mean_t,
            critic_acc_t,
            critic_grad_norm_t,
            gen_grad_norm_t,
            prior_grad_norm_t,
            particle_rms_t,
            fake_var_t,
            real_var_t,
            d_guard_ratio_t,
            manip_loss,
            *per_term_tensors,
        ])
        values = self._complete(step, transferred)
        next_mem_state = self._extract_next_mem_state(context_g, prepared_batch)
        self._commit_stream_step_state(pending_meta, next_mem_state)
        self.step = step
        self.checkpoint_ready = True
        self._handshake_complete = True

        row = dict(
            zip(
                (
                    "d_loss",
                    "g_loss",
                    "g_adversarial",
                    "prior_loss",
                    "gradient_penalty",
                    "d_adversarial",
                    "d_adversarial_weighted",
                    "g_adversarial_weighted",
                ),
                values[:8],
            )
        )
        row.update(
            event="train",
            step=step,
            objectives=values[8 : 8 + n_objectives],
            lr_scale=scale,
            global_batch_size=self.global_batch_size,
            local_batch_size=self.local_batch_size,
            world_size=self.world_size,
        )
        telemetry_start = 8 + n_objectives
        self._populate_telemetry(
            row,
            values[telemetry_start : telemetry_start + 10],
            global_fake_batch,
            global_real_batch,
        )
        manip_loss_val = float(values[telemetry_start + 10])
        self._populate_per_critic_metrics(
            row, terms, values[telemetry_start + 11 :], thermal_coordinator=thermal_coordinator
        )
        stream_metrics = self._all_reduce_metric_dict(
            self._stream_metrics_dict(episode_reset, manip_loss_val=manip_loss_val)
        )
        # Keep exact all-reduced manipulator loss value.
        stream_metrics["stream/prior_manipulation"] = manip_loss_val
        row.update(stream_metrics)
        row.update(online_metrics)
        return row, detach(prepared_batch)
