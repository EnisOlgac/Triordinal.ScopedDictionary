"""StructuredDictionary (part of Triordinal): CTG addresses as the identities of tokens, the
structure kept by Triordinal DTree.

Pre-release. This version contains the address layer only (``address``); the dictionary on
DTree follows. Design: tokens are nodes with a CTG address (their birth address, kept when DTree
moves them); their pillar cells hold what belongs to them.
"""

from triordinal.structured_dictionary.address import (
    ROOT,
    Address,
    address_of,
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

__all__ = ["ROOT", "Address", "address_of", "cell", "child_of", "children_exponents", "decode",
           "depth", "exponent_of", "first_exponent", "is_active", "next_exponent", "parent_of",
           "roots", "value"]
__version__ = "0.1.0"
