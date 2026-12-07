"""3×3 Joint STP-8 with cached modality encodings."""

import math

import numpy as np
import torch

from stp import ROUNDS, STP, TOKENS_PER_MODALITY, fuse_predictions, weak_view


# The center wins ties, followed by the two original STP directions.
CANDIDATES = ("++", "--", "+-", "-+", "+0", "-0", "0+", "0-")
ENCODINGS_PER_MODALITY = 2 + 2 * ROUNDS
FUSIONS_PER_BATCH = 2 + ROUNDS * len(CANDIDATES)


class GridSTP(STP):
    """Search independent audio and video directions at each round."""

    use_weak_view = True

    @property
    def encodings_per_modality(self):
        return ENCODINGS_PER_MODALITY - (not self.use_weak_view)

    def _draw_direction(self):
        return self.rng.randn(self.raw.size)

    def _continuation(self, selected, losses, previous_raw):
        return None

    @torch.no_grad()
    def __call__(self, audio, video):
        if len(audio) == 0 or len(audio) != len(video):
            raise ValueError("Expected matching, nonempty audio and video batches")

        encoding_pairs = fusions = 0

        def encode(patches, raw):
            nonlocal encoding_pairs
            state = self._decode(raw)
            if not np.isfinite(state).all():
                raise FloatingPointError("Nonfinite prompt")
            prompts = torch.as_tensor(state, dtype=torch.float32, device=audio.device)
            audio_prompt, video_prompt = prompts.reshape(2, TOKENS_PER_MODALITY, -1)
            encoding_pairs += 1
            return (
                self.model.encode_foa_modality("audio", patches[0], audio_prompt),
                self.model.encode_foa_modality("video", patches[1], video_prompt),
            )

        def score(encodings):
            nonlocal fusions
            logits, _, _ = self.model.fuse_foa_encodings(*encodings)
            fusions += 1
            logp = logits.float().log_softmax(dim=-1)
            probabilities = logp.exp()
            return probabilities, -(probabilities * logp).sum(-1).mean()

        patches = self.model.embed_foa_inputs(audio, video)
        width = self.raw.size // 2
        incumbent = encode(patches, self.raw)
        best_probabilities, initial_loss = score(incumbent)
        best_loss = initial_loss.item()
        pending = None
        for index in range(ROUNDS):
            direction = self._draw_direction()
            using_history = pending is not None
            if using_history:
                modality, displacement = pending
                direction[modality] = displacement
                pending = None
            raw_options = {"0": self.raw, "+": self.raw + direction, "-": self.raw - direction}
            encodings = {
                "0": incumbent,
                "+": encode(patches, raw_options["+"]),
                "-": encode(patches, raw_options["-"]),
            }
            outputs = [score((encodings[a][0], encodings[v][1])) for a, v in CANDIDATES]
            losses = [best_loss, *torch.stack([loss for _, loss in outputs]).tolist()]
            if not all(math.isfinite(loss) for loss in losses):
                raise FloatingPointError("Nonfinite prediction entropy")
            winner = min(range(len(losses)), key=losses.__getitem__)
            if winner:
                a, v = CANDIDATES[winner - 1]
                self.raw = np.concatenate((raw_options[a][:width], raw_options[v][width:]))
                incumbent = encodings[a][0], encodings[v][1]
                best_loss = losses[winner]
                best_probabilities = outputs[winner - 1][0]
                if not using_history and index + 1 < ROUNDS:
                    pending = self._continuation(a + v, losses, raw_options["0"])

        if self.use_weak_view:
            augmented = self.model.embed_foa_inputs(*weak_view(audio, video))
            augmented_probabilities, _ = score(encode(augmented, self.raw))
            logp = fuse_predictions(best_probabilities, augmented_probabilities)
        else:
            logp = best_probabilities.clamp_min(torch.finfo(best_probabilities.dtype).tiny).log()
        expected_fusions = FUSIONS_PER_BATCH - (not self.use_weak_view)
        if (encoding_pairs, fusions) != (self.encodings_per_modality, expected_fusions):
            raise RuntimeError(f"Unexpected grid budget: {encoding_pairs} encoding pairs, {fusions} fusions")
        return logp, best_probabilities, fusions


class GridSharedIncrementSTP(GridSTP):
    """Share one raw-coordinate increment across each modality's three tokens."""

    def _draw_direction(self):
        token_width = self.raw.size // (2 * TOKENS_PER_MODALITY)
        directions = self.rng.standard_normal((2, token_width))
        shared = np.repeat(directions[:, None, :], TOKENS_PER_MODALITY, axis=1)
        return shared.ravel()


class GridAxisHistorySTP(GridSharedIncrementSTP):
    """Reuse the accepted displacement of one modality for one search round."""

    use_weak_view = False

    def _continuation(self, selected, losses, previous_raw):
        if "0" not in selected:
            return None

        reversed_signs = selected.translate(str.maketrans("+-", "-+"))
        initial = losses[0]
        accepted = losses[1 + CANDIDATES.index(selected)]
        reverse = losses[1 + CANDIDATES.index(reversed_signs)]
        curvature = accepted + reverse - 2 * initial
        slope = (accepted - reverse) / 2 + curvature
        epsilon = 1e-6
        if slope >= -epsilon or (curvature > epsilon and -slope / curvature < 0.25):
            return None

        width = self.raw.size // 2
        start = 0 if selected[0] != "0" else width
        first_token = slice(start, start + width // TOKENS_PER_MODALITY)
        displacement = self.raw[first_token] - previous_raw[first_token]
        if np.any(displacement):
            return slice(start, start + width), np.tile(displacement, TOKENS_PER_MODALITY)
        return None
