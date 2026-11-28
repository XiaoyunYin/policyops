"""Run the C3 CLI with the application profiles from the installed checkout."""

from importlib import import_module

from policyops.orchestration.profile import InvestigationProfile, InvestigationProfileV2


def main() -> int:
    # The separately locked evaluator is available in the evals environment.
    evaluator = import_module("policyops_evals.scenarios.n19_release_cli")
    profiles = (InvestigationProfileV2.TOOL_CONTRACT_V2, InvestigationProfile.TOOL_CONTRACT_V1R1)
    return int(evaluator.main({profile.value: profile for profile in profiles}))


if __name__ == "__main__":
    raise SystemExit(main())
