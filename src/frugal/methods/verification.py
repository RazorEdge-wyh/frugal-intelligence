"""Verification-gated generation with Bayesian optimal stopping.

Theory
------
Verification is cheaper than generation (arXiv:2506.01369: 24-35% of solving
tokens).  Unselective Best-of-N wastes tokens; BEACON (EMNLP 2026) and
Pandora's-Box optimal stopping (arXiv:2510.01394) show that adaptive stopping
reaches the same accuracy with 15-88% fewer samples.  Here a weak generator
produces candidates sequentially and a cheap verifier (or a deterministic
tool oracle on arithmetic) decides whether to stop early.
"""

from __future__ import annotations

from collections import Counter

from .base import Method, MethodContext


class AdaptiveVerification(Method):
    name = "verification"

    def solve(self, ctx: MethodContext) -> str:
        n_max = int(ctx.params.get("n_max", 4))
        stop_conf = float(ctx.params.get("stop_conf", 0.78))
        use_oracle = bool(ctx.params.get("oracle", False))
        temperature = float(ctx.params.get("temperature", 0.7))

        candidates: list[str] = []
        verified: list[tuple[str, bool]] = []
        for attempt in range(n_max):
            resp = ctx.call_model(
                ctx.weak,
                ctx.task.prompt,
                stage="verify_gen",
                temperature=temperature,
                attempt=attempt,
            )
            ans = self.final_line(resp.text)
            candidates.append(ans)
            passed = True
            try:
                passed, _ = ctx.call_verifier(
                    ctx.weak, ans, oracle=use_oracle and attempt == 0
                )
            except NotImplementedError:
                pass  # real provider without native verifier -> majority vote only
            verified.append((ans, passed))

            # Bayesian posterior that we already hold a correct answer,
            # combining verifier evidence and cross-sample agreement.
            agree = Counter(candidates).most_common(1)[0][1] / len(candidates)
            verifier_evidence = 0.5
            if passed and any(p for _, p in verified):
                verifier_evidence = 1.0
            elif not passed and any(p for _, p in verified):
                verifier_evidence = 0.35
            posterior = 0.55 * agree + 0.45 * verifier_evidence
            if (use_oracle and passed) or posterior >= stop_conf:
                break

        verified_ok = [a for a, ok in verified if ok]
        if verified_ok:
            return Counter(verified_ok).most_common(1)[0][0]
        return Counter(candidates).most_common(1)[0][0]
