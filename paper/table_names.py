"""Display name, loss and operating-point flag of every compared method, shared by the table scripts.
Loss: CE = cross-entropy, LA = logit-adjusted loss, -- = the method's own training objective.
Op.: class bias fitted on validation (operating point)."""

HEAD = "EfficientNet-B0, MLP head"
NAMES = {
    "EfficientNet-B0, CE": ("EfficientNet-B0", "CE", False),
    "EfficientNet-B0, LA": ("EfficientNet-B0", "LA", False),
    "B0 + MLP head, CE": (HEAD, "CE", False),
    "B0 + MLP head, LA": (HEAD, "LA", False),
    "B0 + MLP head, LA + op.": (HEAD, "LA", True),
    "B4 + MLP head, LA, 380 px": ("EfficientNet-B4, MLP head, 380\\,px", "LA", False),
    "B4 + MLP head, LA, 380\\,px": ("EfficientNet-B4, MLP head, 380\\,px", "LA", False),
    "RIDE": ("RIDE", "--", False),
    "BCL": ("BCL", "--", False),
    "ECL": ("ECL", "--", False),
    "Explicd": ("Explicd", "--", False),
    "MetaBlock, CE": ("MetaBlock", "CE", False),
    "MetaBlock, LA": ("MetaBlock", "LA", False),
    "MetaBlock, official recipe": ("MetaBlock, official recipe", "--", False),
    "Concatenation, LA": ("Concatenation", "LA", False),
    "Concatenation, LA + op.": ("Concatenation", "LA", True),
    "LOPAgents": ("\\textbf{LOPAgents (ours)}", "--", True),
}


def cols(name):
    """three table cells: method, loss, op. tick"""
    d, loss, op = NAMES[name.strip()]
    tick = "\\checkmark" if op else ""   # outside the f-string: Python < 3.12
    return f"{d} & {loss} & {tick}"
