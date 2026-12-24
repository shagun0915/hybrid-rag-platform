"""
Hide contact details in excerpts shown to anonymous visitors.

The demo is public and unauthenticated, and uploaded documents can
contain a resume. Excerpts are returned so a citation can be checked
against its source; email addresses and phone numbers add nothing to
that, so they are masked in what the API sends back.
"""

import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Common phone layouts only (10 contiguous digits, 5+5, or 3+3+4), with an
# optional country code. A looser "any run of digits" rule would mask
# research figures.
_PHONE = re.compile(
    r"(?<![\w.])(?:\+\d{1,3}[\s-]?)?"
    r"(?:\d{10}|\d{5}[\s-]\d{5}|\(?\d{3}\)?[\s-]?\d{3}[\s-]\d{4})"
    r"(?!\w|\.\d)"
)


def redact_contacts(text: str) -> str:
    text = _EMAIL.sub("[email hidden]", text)
    return _PHONE.sub("[phone hidden]", text)
