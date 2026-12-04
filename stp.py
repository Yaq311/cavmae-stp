"""Joint STP-8 with final two-view probability averaging."""

import math

import cma
import numpy as np
import torch


ROUNDS = 8
TOKENS_PER_MODALITY = 3
FORWARDS_PER_BATCH = 2 * ROUNDS + 2


def initial_prompt(model, seed, count=None):
    """Draw the same VPT initialization as the historical STP-8 runner."""
    width = model.pos_embed_a.shape[-1]
    prompts = []
    for index, embedding in enumerate((model.patch_embed_a, model.patch_embed_v)):
        size = embedding.patch_size
        area = size ** 2 if isinstance(size, int) else math.prod(size)
        bound = math.sqrt(6.0 / (3 * area + width))
        generator = torch.Generator(device="cpu").manual_seed(seed + index)
        shape = (TOKENS_PER_MODALITY * width,)
        if count is not None:
            shape = (count, *shape)
        prompt = torch.empty(shape).uniform_(
            -bound, bound, generator=generator
        )
        prompts.append(prompt)
    return torch.cat(prompts, dim=-1).numpy().astype(np.float64)


def weak_view(audio, video):
    """Delay the audio fbank by two frames and flip the video horizontally."""
    audio = torch.cat((audio[:, :1].expand(-1, 2, -1), audio[:, :-2]), dim=1)
    return audio, video.flip(-1)


def forward_prompt(model, audio, video, state):
    """Run CAV-MAE with one shared prompt or one prompt per sample."""
    prompt = torch.as_tensor(state, dtype=torch.float32, device=audio.device)
    shape = (*prompt.shape[:-1], 2, TOKENS_PER_MODALITY, -1)
    prompt_audio, prompt_video = prompt.reshape(shape).unbind(dim=-3)
    return model.forward_foa(
        audio, video,
        prompt_audio=prompt_audio, prompt_video=prompt_video,
        shift_vector=None, fusion_order="video_audio",
        prompt_type="tokens", feature_mode="vpt",
    )


def predict(model, audio, video, state):
    output = forward_prompt(model, audio, video, state)
    return output["logits"].float().log_softmax(dim=-1)


def fuse_predictions(original, augmented):
    fused = (original + augmented) / 2
    if not torch.isfinite(fused).all():
        raise FloatingPointError("Nonfinite fused prediction")
    return fused.clamp_min(torch.finfo(fused.dtype).tiny).log()


class STP:
    """Keep the winning raw prompt and RNG state across batches of one corruption."""

    def __init__(self, model, prompt_seed=2026, search_seed=2020):
        self.model = model.eval().requires_grad_(False)
        self.transform = cma.BoundTransform([-3.0, 3.0])
        self.raw = self.transform.inverse(initial_prompt(model, prompt_seed))
        self.rng = np.random.RandomState(search_seed)

    def _decode(self, raw):
        # repair can modify its input, so preserve the raw search coordinates.
        return np.asarray(self.transform.repair(raw.copy()), dtype=np.float64)

    def _draw_direction(self):
        return self.rng.randn(self.raw.size)

    @torch.no_grad()
    def __call__(self, audio, video):
        if len(audio) == 0 or len(audio) != len(video):
            raise ValueError("Expected matching, nonempty audio and video batches")

        calls = 0

        def evaluate(audio_view, video_view, state):
            nonlocal calls
            calls += 1
            return predict(self.model, audio_view, video_view, state)

        def score(raw):
            state = self._decode(raw)
            if not np.isfinite(state).all():
                raise FloatingPointError("Nonfinite prompt")
            logp = evaluate(audio, video, state)
            probabilities = logp.exp()
            loss = -(probabilities * logp).sum(-1).mean().item()
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite prediction entropy")
            return loss, state, probabilities

        best_loss, best_state, best_probabilities = score(self.raw)
        for _ in range(ROUNDS):
            center = self.raw
            direction = self._draw_direction()
            for candidate in (center + direction, center - direction):
                loss, state, probabilities = score(candidate)
                if loss < best_loss:
                    self.raw = candidate
                    best_loss, best_state, best_probabilities = loss, state, probabilities

        augmented_audio, augmented_video = weak_view(audio, video)
        augmented_probabilities = evaluate(augmented_audio, augmented_video, best_state).exp()
        if calls != FORWARDS_PER_BATCH:
            raise RuntimeError(f"Expected {FORWARDS_PER_BATCH} forwards, got {calls}")
        fused_logp = fuse_predictions(best_probabilities, augmented_probabilities)
        return fused_logp, best_probabilities, calls


class SharedIncrementSTP(STP):
    """Apply one raw-coordinate increment to all three tokens in each modality."""

    def __init__(self, model, prompt_seed=2026, search_seed=2020):
        super().__init__(model, prompt_seed, search_seed)
        self.initial_raw = self.raw.reshape(2, TOKENS_PER_MODALITY, -1)
        self.raw = np.zeros(2 * self.initial_raw.shape[-1], dtype=np.float64)

    def _decode(self, raw):
        full_prompt = self.initial_raw + raw.reshape(2, 1, -1)
        return super()._decode(full_prompt.ravel())


class GlobalSharedIncrementSTP(STP):
    """Search one common offset for all audio and video prompt tokens."""

    def __init__(self, model, prompt_seed=2026, search_seed=2020):
        super().__init__(model, prompt_seed, search_seed)
        self.initial_tokens = super()._decode(self.raw).reshape(2 * TOKENS_PER_MODALITY, -1)
        # Bound the offset once, so boundary repair preserves equality of the increments.
        lower = (-3.0 - self.initial_tokens).max(axis=0)
        upper = (3.0 - self.initial_tokens).min(axis=0)
        self.transform = cma.BoundTransform([lower, upper])
        self.raw = np.zeros(self.initial_tokens.shape[-1], dtype=np.float64)

    def _decode(self, raw):
        return (self.initial_tokens + super()._decode(raw)).ravel()

    def _draw_direction(self):
        reference = self.rng.randn(self.initial_tokens.size).reshape(self.initial_tokens.shape)
        direction = reference.mean(axis=0)
        # Match the norm of the full Gaussian draw after repeating the direction across tokens.
        expanded_norm = math.sqrt(len(reference)) * np.linalg.norm(direction)
        return direction * (np.linalg.norm(reference) / expanded_norm)
