from tax import round_tax


def invoice_total(subtotal: float, rate: float) -> int:
    """Return subtotal plus tax, with tax rounded to the nearest rupee."""
    tax = round_tax(subtotal * rate)
    return int(subtotal) + tax
