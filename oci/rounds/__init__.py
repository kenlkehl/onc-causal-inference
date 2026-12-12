"""The prior rounds: held-out mechanisms authored after each round's library freeze.

``python -m oci.rounds`` (:mod:`oci.rounds.cli`) runs a round: freeze the prior library,
take held-out specs from a challenger (novelty-checked and sealed on submission), split
them into val and test with sealed entropy, generate tabular cohorts and heldout_bench
program draws, score val visibly and test and the shared reserve through the sealed
evaluator, unseal, and fold the round's specs into the burned set. Modules:
:mod:`~oci.rounds.config` (paths, program file), :mod:`~oci.rounds.state` (ledger,
sealed layout), :mod:`~oci.rounds.heldout` (submit, close, generate),
:mod:`~oci.rounds.tabular` (tabular cohorts, reader, raw-X methods),
:mod:`~oci.rounds.methods` (registration), :mod:`~oci.rounds.evaluation` (run kinds,
sealing), :mod:`~oci.rounds.prereg` (pre-registration), :mod:`~oci.rounds.provenance`
(tuning provenance of the baseline settings), :mod:`~oci.rounds.profile` (library
profiles for the prior designer), and :mod:`~oci.rounds.report` (endpoints and feedback).
The protocol is ``docs/design_notes/prior_rounds_protocol.md``.
"""
