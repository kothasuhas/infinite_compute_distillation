"""The distillation loop's fixed cell harness: installation, compute accounting, evaluation.

Everything under loop/ is protected. The loop's cells tool refuses to submit a commit
whose protected files differ from the harness commit, and every cell records the
digest of the protected files it actually ran (PROTECTED, protected_digest).
"""
