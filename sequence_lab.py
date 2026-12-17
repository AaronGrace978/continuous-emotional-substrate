"""Compare small, equally spaced series using exact arithmetic and a held-out point."""

from fractions import Fraction
import re


def parse_series(text: str):
    if not isinstance(text, str) or len(text) > 1024:
        raise ValueError("Enter a short list of numbers.")
    values = text.replace(",", " ").split()
    if not 5 <= len(values) <= 64:
        raise ValueError("Enter 5 to 64 equally spaced observations per series.")
    if any(not re.fullmatch(r"[+-]?(?:[0-9]{1,12}(?:\.[0-9]{1,9})?|\.[0-9]{1,9})", x)
           for x in values):
        raise ValueError("Use numbers with up to 12 whole and 9 decimal digits.")
    return [Fraction(x) for x in values]


def coefficients(train):
    """Coefficients of the interpolating polynomial through the first three points."""
    start = train[0]
    delta = train[1] - start
    second = train[2] - 2 * train[1] + start
    a = second / 2
    return a, delta - a, start


def fit(train):
    """Bounded search. Stop at the first rule matching every training point."""
    a, b, start = coefficients(train)

    def polynomial(n):
        return a * n * n + b * n + start

    if all(polynomial(i) == y for i, y in enumerate(train)):
        family = "quadratic" if a else "linear" if b else "constant"
        # With decimal inputs and division by two, 10 places always suffice.
        terms = []
        for k, variable in [(a, "n²"), (b, "n"), (start, "")]:
            if not k:
                continue
            sign = (" − " if k < 0 else " + ") if terms else ("−" if k < 0 else "")
            terms.append(sign + ("" if abs(k) == 1 and variable else decimal(abs(k))) + variable)
        return family, "".join(terms) or "0", polynomial
    if start:
        ratio = train[1] / start
        if all(x * ratio == y for x, y in zip(train, train[1:])):
            return "geometric", f"{decimal(start)} × ({ratio})ⁿ", lambda n: start * ratio ** n
    return None


def decimal(value):
    """Format a terminating decimal exactly. Show other rationals as fractions."""
    scaled = value * 10**10
    if scaled.denominator != 1:
        return str(value)
    whole, part = divmod(abs(scaled.numerator), 10**10)
    return ("−" if value < 0 else "") + f"{whole}.{part:010d}".rstrip("0").rstrip(".")


def experiment(text):
    series = parse_series(text)
    rule = fit(series[:-1])
    if rule is None:
        return {"passed": False, "family": None}
    family, formula, predict = rule
    expected = predict(len(series) - 1)
    passed = expected == series[-1]
    forecast = [decimal(predict(len(series) + i)) for i in range(3)] if passed else []
    return dict(family=family, formula=formula, passed=passed, expected=decimal(expected),
                actual=decimal(series[-1]), next=forecast[0] if passed else None, forecast=forecast)


def compare(first, second):
    trials = [experiment(first), experiment(second)]
    shared = None
    if all(t["passed"] for t in trials) and trials[0]["family"] == trials[1]["family"]:
        shared = trials[0]["family"]
    return {"trials": trials, "shared": shared}
