"""StructuredDictionary (part of Triordinal): CTG addresses as the identities of tokens, the
structure kept by Triordinal DTree.

Pre-release. ``address``: the CTG address layer. ``StructuredDictionary``: tokens with CTG ids
(their birth addresses, kept when the structure moves them), their pillar cells, inherited lookup,
and the structure kept by Triordinal DTree.
"""

from triordinal.structured_dictionary.address import (
    ROOT,
    Address,
    address_of,
    block_index,
    cell,
    child_of,
    children_exponents,
    decode,
    depth,
    exponent_of,
    first_exponent,
    is_active,
    next_exponent,
    parent_of,
    roots,
    value,
)
from triordinal.structured_dictionary.dictionary import StructuredDictionary

__all__ = ["StructuredDictionary", "ROOT", "Address", "address_of", "block_index", "cell", "child_of",
           "children_exponents", "decode", "depth", "exponent_of", "first_exponent", "is_active",
           "next_exponent", "parent_of", "roots", "value"]
__version__ = "0.2.0"
