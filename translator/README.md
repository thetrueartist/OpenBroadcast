# The pinned translator build

`sasslift-win64.zip` is NvidiaTranslator's self-contained Windows executable, built by that
project's CI (a private repository) at the commit in `PIN.json`, from hash-locked build inputs.
OpenBroadcast's installer carries it unchanged as `compat/sasslift/`. `PIN.json` records the
artifact's SHA-256, the build record inside it (commit, source digest) and the result of the
translator's validation gates at that commit; `tests/test_translator_pin.py` checks them.

The translator's source is not in this repository. A new pin is made only with
`scripts/pin_translator.py`, by a maintainer with access to the translator's repository, for a commit
whose gates passed. See [docs/translator.md](../docs/translator.md).
