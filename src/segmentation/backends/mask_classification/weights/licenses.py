"""Licenses of the weights of this folder that ``license_kit.License`` does not define."""

from license_kit import (
    LicenseDefinition,
    LicenseTerms,
    ObligationCondition,
    ObligationTrigger,
    Permission,
    WorkScope,
)

DINOV3_LICENSE: LicenseDefinition = LicenseDefinition(
    title="DINOv3 License",
    short_title="DINOv3 License",
    identifier="LicenseRef-DINOv3",
    url="https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md",
    terms=LicenseTerms(
        commercial_use=Permission.CONDITIONAL,
        non_research_use=Permission.CONDITIONAL,
        ai_training=Permission.ALLOWED,
        modification=Permission.ALLOWED,
        redistribution=Permission.ALLOWED,
        modified_redistribution=Permission.ALLOWED,
        network_service=Permission.ALLOWED,
        attribution=ObligationCondition(trigger=ObligationTrigger.ANY_USE, scope=WorkScope.ANY_FORM),
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=None,
        share_alike=ObligationCondition(trigger=ObligationTrigger.REDISTRIBUTION, scope=WorkScope.MODIFIED_WORK),
    ),
)
"""
License of Meta for DINOv3 and its derivatives, such as the EoMT checkpoints fine-tuned from it.

It permits commercial use except for the end uses it lists, among them military, weapons, nuclear and espionage, and
under trade controls, hence ``CONDITIONAL``. Publications must acknowledge the use of DINOv3, and distributed
derivatives stay under this license.
"""
