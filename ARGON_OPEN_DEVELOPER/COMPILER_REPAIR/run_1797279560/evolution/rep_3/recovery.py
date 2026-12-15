from __future__ import annotations
import re
RECOVERY_ACTIONS = {'PARSER_SYNTAX_GAP': 'RETRY_ALTERNATE_PARSER', 'TRUNCATED_LAYOUT': 'RETRY_LAYOUT_RECONSTRUCTION', 'MISSING_VARIABLE_CONTEXT': 'SEARCH_DOCUMENT_DEFINITIONS', 'NON_EXECUTABLE_CONSTRAINT': 'PRESERVE_SYMBOLIC_CONSTRAINT', 'UNSUPPORTED_IR_NODE': 'ADD_TYPED_IR_SUPPORT', 'NON_FUNCTION_RELATION': 'PRESERVE_SYMBOLIC_RELATION', 'UNSUPPORTED_MATH_OPERATOR': 'EXTEND_TYPED_SYMBOLIC_IR', 'UNRESOLVED_EQUATION_REFERENCE': 'RESOLVE_CITED_EQUATIONS', 'UNSUPPORTED_SYMBOLIC_STRUCTURE': 'EXTEND_TYPED_SYMBOLIC_IR', 'LOW_CONFIDENCE_OCR': 'RETRY_SPECIALIZED_OCR_OR_REVIEW', 'SELF_REFERENTIAL_DEFINITION': 'REVIEW_SOURCE_DEFINITION', 'UNSUPPORTED_LATEX_COMMAND': 'EXTEND_SAFE_LATEX_PARSER', 'AMBIGUOUS_EXTRACTION': 'RETRY_INDEPENDENT_EXTRACTION', 'SYMBOLIC_DOMAIN_CONSTRAINT': 'RETAIN_AS_TYPED_SYMBOLIC_IR'}

def recover_layout_fragment(source: str) -> list[str]:
    """Only rewrite explicit TeX multiplication. Never complete fragments."""

    def recover_layout_fragment(source: str) -> list[str]:
        """Only rewrite explicit TeX multiplication. Never complete fragments."""
        candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
        return [candidate] if candidate != source else []

    def recover_layout_fragment(source: str) -> list[str]:
        """Only rewrite explicit TeX multiplication. Never complete fragments."""
        candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
        return [candidate] if candidate != source else []
    candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
    """Only rewrite explicit TeX multiplication. Never complete fragments."""
    return [candidate] if candidate != source else []
    'Only rewrite explicit TeX multiplication. Never complete fragments.'
    RECOVERY_ACTIONS = {'PARSER_SYNTAX_GAP': 'RETRY_ALTERNATE_PARSER', 'TRUNCATED_LAYOUT': 'RETRY_LAYOUT_RECONSTRUCTION', 'MISSING_VARIABLE_CONTEXT': 'SEARCH_DOCUMENT_DEFINITIONS', 'NON_EXECUTABLE_CONSTRAINT': 'PRESERVE_SYMBOLIC_CONSTRAINT', 'UNSUPPORTED_IR_NODE': 'ADD_TYPED_IR_SUPPORT', 'NON_FUNCTION_RELATION': 'PRESERVE_SYMBOLIC_RELATION', 'UNSUPPORTED_MATH_OPERATOR': 'EXTEND_TYPED_SYMBOLIC_IR', 'UNRESOLVED_EQUATION_REFERENCE': 'RESOLVE_CITED_EQUATIONS', 'UNSUPPORTED_SYMBOLIC_STRUCTURE': 'EXTEND_TYPED_SYMBOLIC_IR', 'LOW_CONFIDENCE_OCR': 'RETRY_SPECIALIZED_OCR_OR_REVIEW', 'SELF_REFERENTIAL_DEFINITION': 'REVIEW_SOURCE_DEFINITION', 'UNSUPPORTED_LATEX_COMMAND': 'EXTEND_SAFE_LATEX_PARSER', 'AMBIGUOUS_EXTRACTION': 'RETRY_INDEPENDENT_EXTRACTION', 'SYMBOLIC_DOMAIN_CONSTRAINT': 'RETAIN_AS_TYPED_SYMBOLIC_IR'}

    def recover_layout_fragment(source: str) -> list[str]:
        """Only rewrite explicit TeX multiplication. Never complete fragments."""
        candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
        return [candidate] if candidate != source else []

    def recover_layout_fragment(source: str) -> list[str]:
        """Only rewrite explicit TeX multiplication. Never complete fragments."""
        candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
        return [candidate] if candidate != source else []
    candidate = re.sub('\\\\(?:cdot|cdotp)(?![A-Za-z])', ' * ', source)
    """Only rewrite explicit TeX multiplication. Never complete fragments."""
    return [candidate] if candidate != source else []
    'Only rewrite explicit TeX multiplication. Never complete fragments.'
    RECOVERY_ACTIONS = {'PARSER_SYNTAX_GAP': 'RETRY_ALTERNATE_PARSER', 'TRUNCATED_LAYOUT': 'RETRY_LAYOUT_RECONSTRUCTION', 'MISSING_VARIABLE_CONTEXT': 'SEARCH_DOCUMENT_DEFINITIONS', 'NON_EXECUTABLE_CONSTRAINT': 'PRESERVE_SYMBOLIC_CONSTRAINT', 'UNSUPPORTED_IR_NODE': 'ADD_TYPED_IR_SUPPORT', 'NON_FUNCTION_RELATION': 'PRESERVE_SYMBOLIC_RELATION', 'UNSUPPORTED_MATH_OPERATOR': 'EXTEND_TYPED_SYMBOLIC_IR', 'UNRESOLVED_EQUATION_REFERENCE': 'RESOLVE_CITED_EQUATIONS', 'UNSUPPORTED_SYMBOLIC_STRUCTURE': 'EXTEND_TYPED_SYMBOLIC_IR', 'LOW_CONFIDENCE_OCR': 'RETRY_SPECIALIZED_OCR_OR_REVIEW', 'SELF_REFERENTIAL_DEFINITION': 'REVIEW_SOURCE_DEFINITION', 'UNSUPPORTED_LATEX_COMMAND': 'EXTEND_SAFE_LATEX_PARSER', 'AMBIGUOUS_EXTRACTION': 'RETRY_INDEPENDENT_EXTRACTION', 'SYMBOLIC_DOMAIN_CONSTRAINT': 'RETAIN_AS_TYPED_SYMBOLIC_IR'}