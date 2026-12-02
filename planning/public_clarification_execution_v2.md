# Public clarification execution revision

On 2026-12-02 at 16:00 UTC the first registered run was stopped after sustained GPU saturation. It did not save a prediction file. The terminal showed only completion counts and the 8/8 synthetic equivalence check. The first registration is preserved with SHA-256 `65b9601bbc34abc070273910911c92e70a87e8c7d6de2aa8f067644e75ea0bc4`.

The second registration uses the same sources, IDs, prompts, samples, and decision rules described in the protocol. During answer equivalence inference, the new implementation selects the last unpadded hidden state, then projects onto the two frozen `Yes` and `No` vocabulary rows. The original implementation projected every hidden state to the entire vocabulary before indexing two logits. This change reduces memory use and can introduce small floating-point differences. Inference progress logs contain counts. Model outputs and analysis remain sealed in the saved artifacts until the run has finished.
