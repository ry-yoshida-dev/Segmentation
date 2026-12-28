"""Licenses of the weights of this folder that ``license_kit.License`` does not define."""

from license_kit import (
    LicenseDefinition,
    LicenseTerms,
    ObligationCondition,
    ObligationTrigger,
    Permission,
    WorkScope,
)

SEGFORMER_LICENSE: LicenseDefinition = LicenseDefinition(
    title="NVIDIA Source Code License for SegFormer",
    short_title="NVIDIA SegFormer license",
    identifier="LicenseRef-NVIDIA-SegFormer",
    url="https://github.com/NVlabs/SegFormer/blob/master/LICENSE",
    terms=LicenseTerms(
        commercial_use=Permission.PROHIBITED,
        non_research_use=Permission.PROHIBITED,
        ai_training=Permission.ALLOWED,
        modification=Permission.ALLOWED,
        redistribution=Permission.ALLOWED,
        modified_redistribution=Permission.ALLOWED,
        network_service=Permission.ALLOWED,
        attribution=ObligationCondition(trigger=ObligationTrigger.REDISTRIBUTION, scope=WorkScope.ANY_FORM),
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=ObligationCondition(trigger=ObligationTrigger.REDISTRIBUTION, scope=WorkScope.MODIFIED_WORK),
        share_alike=None,
    ),
)
"""
License of NVIDIA for SegFormer: use "non-commercially", which it defines as for research or evaluation purposes only.

The work is redistributed under this license, and derivative works on terms that keep its use limitation.
"""
